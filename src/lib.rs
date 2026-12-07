mod audio;
mod gpu_interop;
mod param_util;
mod readback;
mod render;
mod swizzle;
mod types;
mod u15_conversion;
mod window_handle;

pub use types::{
    BitDepth, InnerGlobal, Local, LocalInit, ParamIdx, SavedParamValue, TweakShaderGlobal,
};

use std::path::PathBuf;
use std::sync::OnceLock;

use after_effects as ae;
use ae::{Command, Error, InData, OutData, Parameters};
use after_effects_sys as ae_sys;
use ::parking_lot::Mutex;
use serde::{Deserialize, Serialize};

const SERDE_ID: u16 = 3;
pub const INPUT_LAYER_CHECKOUT_ID: ParamIdx = ParamIdx::Dynamic(400);
pub static PLUGIN_ID: OnceLock<i32> = OnceLock::new();

#[derive(Default)]
pub struct LocalMutex(Mutex<Local>);

impl LocalMutex {
    pub fn lock(&self) -> ::parking_lot::MutexGuard<'_, Local> {
        self.0.lock()
    }
}

ae::define_effect!(TweakShaderGlobal, LocalMutex, ParamIdx);

#[derive(Serialize, Deserialize)]
struct PersistedLocal {
    src: Option<String>,
    src_path: Option<PathBuf>,
    saved_params: Vec<((String, u8), SavedParamValue)>,
}

fn safe_set_error_msg(out_data: &mut OutData, msg: &str) {
    // AE's OutData::set_return_msg asserts msg.len() < 256.
    const MAX_LEN: usize = 250;
    let truncated = if msg.len() > MAX_LEN {
        let mut end = MAX_LEN;
        while end > 0 && !msg.is_char_boundary(end) {
            end -= 1;
        }
        &msg[..end]
    } else {
        msg
    };
    out_data.set_error_msg(truncated);
}

impl AdobePluginGlobal for TweakShaderGlobal {
    fn params_setup(
        &self,
        params: &mut Parameters<ParamIdx>,
        _in_data: InData,
        _out_data: OutData,
    ) -> Result<(), Error> {
        param_util::params_setup(params)
    }

    fn handle_command(
        &mut self,
        command: Command,
        in_data: InData,
        mut out_data: OutData,
        _params: &mut Parameters<ParamIdx>,
    ) -> Result<(), Error> {
        match command {
            Command::About => {
                out_data.set_return_msg(
                    "TweakShader - SF Edit v2.0.0 - Modern WebGPU & Audio Shader Plugin",
                );
            }
            Command::GlobalSetup => {
                types::init_logging();

                if let Ok(utility) = ae::aegp::suites::Utility::new() {
                    if let Ok(id) = utility.register_with_aegp("TweakShaderSFEdit") {
                        let _ = PLUGIN_ID.set(id);
                    }
                }

                // out_flags and out_flags2 are initialized from PIPL_OUTFLAGS / PIPL_OUTFLAGS2 in define_effect!.
                self.init();
            }
            Command::GpuDeviceSetup { mut extra } => {
                gpu_interop::handle_gpu_device_setup(self, in_data, out_data, &mut extra)?;
            }
            Command::GpuDeviceSetdown { mut extra } => {
                gpu_interop::handle_gpu_device_setdown(&mut extra)?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn sync_log_level_from_params(params: &Parameters<ParamIdx>) {
    if params.raw_params().is_empty() {
        return;
    }
    if let Ok(choice) = params
        .get(ParamIdx::LogLevel)
        .and_then(|p| p.as_popup().map(|pop| pop.value()))
    {
        types::set_log_verbosity(types::LogVerbosity::from_ae_choice(choice));
    }
}

impl AdobePluginInstance for LocalMutex {
    fn flatten(&self) -> Result<(u16, Vec<u8>), Error> {
        let local = self.lock();
        let persisted = PersistedLocal {
            src: local.src.clone(),
            src_path: local.src_path.clone(),
            saved_params: local
                .saved_params
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        };
        let bytes = bincode::serde::encode_to_vec(&persisted, bincode::config::standard())
            .map_err(|_| Error::Struct)?;
        Ok((SERDE_ID, bytes))
    }

    fn unflatten(version: u16, serialized: &[u8]) -> Result<Self, Error> {
        let mut local = Local::default();
        if version == SERDE_ID {
            if let Ok((persisted, _)) = bincode::serde::decode_from_slice::<PersistedLocal, _>(
                serialized,
                bincode::config::standard(),
            ) {
                local.src = persisted.src;
                local.src_path = persisted.src_path;
                local.saved_params = persisted
                    .saved_params
                    .into_iter()
                    .collect();
                if let Some(path) = local.src_path.as_ref() {
                    local.last_file_mtime =
                        std::fs::metadata(path).and_then(|m| m.modified()).ok();
                }
            }
        }
        Ok(Self(Mutex::new(local)))
    }

    fn render(
        &self,
        _plugin: &mut PluginState,
        _in_layer: &ae::Layer,
        _out_layer: &mut ae::Layer,
    ) -> Result<(), ae::Error> {
        // SmartFX plugin renders through SmartRender / SmartRenderGpu.
        Ok(())
    }

    fn do_dialog(&mut self, _plugin: &mut PluginState) -> Result<(), ae::Error> {
        Ok(())
    }

    fn handle_command(
        &mut self,
        plugin: &mut PluginState,
        command: Command,
    ) -> Result<(), Error> {
        let mut local = self.lock();

        match command {
            Command::About => {
                plugin.out_data.set_return_msg(
                    "TweakShader - SF Edit v2.0.0 - Modern WebGPU & Audio Shader Plugin",
                );
            }
            Command::SequenceSetup | Command::SequenceResetup => {
                if let Some(global) = plugin.global.as_init() {
                    let global = std::sync::Arc::clone(global);
                    if local.src.is_some() && local.local_init.is_none() {
                        local.init_or_update(&global, BitDepth::U8);
                    }
                }
                local.visible_cache.clear();
                local.last_ui_shader_id = None;
                local.queue_param_visibility_reset();
            }
            Command::UserChangedParam { param_index } => {
                let param_id = ParamIdx::from(param_index as u16);
                if param_id == ParamIdx::LogLevel {
                    sync_log_level_from_params(plugin.params);
                    return Ok(());
                }

                let Some(global) = plugin.global.as_init() else {
                    return Ok(());
                };
                let global = std::sync::Arc::clone(global);

                match param_id {
                    ParamIdx::LoadButton => {
                        param_util::snapshot_current_params(plugin, &mut local);
                        if let Some(err) = local.launch_shader_selection_dialog(&global, BitDepth::U8)
                        {
                            safe_set_error_msg(&mut plugin.out_data, &err);
                        }
                        local.queue_param_visibility_reset();
                        param_util::update_param_ui(plugin, &mut local, true)?;
                        plugin.out_data.set_force_rerender();
                    }
                    ParamIdx::ReloadButton => {
                        param_util::snapshot_current_params(plugin, &mut local);
                        if let Some(err) = local.reload_last_path(&global, BitDepth::U8) {
                            safe_set_error_msg(&mut plugin.out_data, &err);
                        }
                        global.audio_analyzer.invalidate_cache();
                        local.queue_param_visibility_reset();
                        param_util::update_param_ui(plugin, &mut local, true)?;
                        plugin.out_data.set_force_rerender();
                    }
                    ParamIdx::UnloadButton => {
                        param_util::snapshot_current_params(plugin, &mut local);
                        local.unload_scene();
                        log::info!("Unloaded shader scene");
                        global.audio_analyzer.invalidate_cache();
                        param_util::update_param_ui(plugin, &mut local, true)?;
                        plugin.out_data.set_force_rerender();
                    }
                    ParamIdx::IsImageFilter
                    | ParamIdx::UseLayerTime
                    | ParamIdx::AutoReload
                    | ParamIdx::AutoBindAudio => {
                        local.queue_param_visibility_reset();
                        param_util::update_param_ui(plugin, &mut local, true)?;
                        plugin.out_data.set_force_rerender();
                    }
                    _ => {
                        param_util::snapshot_current_params(plugin, &mut local);
                        if local
                            .local_init
                            .as_ref()
                            .is_some_and(|l| !l.compiled.document.input_visibility.is_empty())
                        {
                            param_util::update_param_ui(plugin, &mut local, false)?;
                        }
                    }
                }
            }
            Command::UpdateParamsUi => {
                sync_log_level_from_params(plugin.params);
                let auto_reload = plugin
                    .params
                    .get(ParamIdx::AutoReload)
                    .ok()
                    .and_then(|p| p.as_checkbox().ok().map(|cb| cb.value()))
                    .unwrap_or(true);

                if auto_reload {
                    if let Some(global) = plugin.global.as_init() {
                        let global = std::sync::Arc::clone(global);
                        param_util::snapshot_current_params(plugin, &mut local);
                        let (reloaded, err) = local.check_auto_reload(&global, BitDepth::U8);
                        if reloaded {
                            global.audio_analyzer.invalidate_cache();
                            local.queue_param_visibility_reset();
                            plugin.out_data.set_force_rerender();
                            if let Some(msg) = err {
                                safe_set_error_msg(&mut plugin.out_data, &msg);
                            }
                        }
                    }
                }

                param_util::update_param_ui(plugin, &mut local, false)?;
            }
            Command::SmartPreRender { mut extra } => {
                let bit_depth = BitDepth::from(extra.bit_depth());
                if let Some(global) = plugin.global.as_init() {
                    let global = std::sync::Arc::clone(global);

                    let auto_reload = plugin
                        .params
                        .get(ParamIdx::AutoReload)
                        .ok()
                        .and_then(|p| p.as_checkbox().ok().map(|cb| cb.value()))
                        .unwrap_or(true);

                    if auto_reload {
                        param_util::snapshot_current_params(plugin, &mut local);
                        let (reloaded, err) = local.check_auto_reload(&global, bit_depth);
                        if reloaded {
                            global.audio_analyzer.invalidate_cache();
                            local.queue_param_visibility_reset();
                            if let Some(msg) = err {
                                log::warn!("Auto-reload compile error: {msg}");
                            }
                        }
                    }

                    if local.src.is_some()
                        && local
                            .local_init
                            .as_ref()
                            .is_none_or(|init| init.fmt != bit_depth.to_texture_format())
                    {
                        local.init_or_update(&global, bit_depth);
                    }

                    if local.local_init.is_some()
                        && extra.what_gpu() == ae::GpuFramework::Cuda
                        && global.supports_vulkan_external_mem
                        && extra.bit_depth() == 32
                    {
                        extra.set_gpu_render_possible(true);
                    }
                }

                let mut req = extra.output_request();
                req.field = ae_sys::PF_Field_FRAME as i32;
                req.preserve_rgb_of_zero_alpha = 1;
                req.channel_mask = ae_sys::PF_ChannelMask_ARGB as i32;

                let in_data = plugin.in_data;
                let cb = extra.callbacks();

                let is_image_filter = plugin
                    .params
                    .get(ParamIdx::IsImageFilter)
                    .ok()
                    .and_then(|p| p.as_checkbox().ok().map(|c| c.value()))
                    .unwrap_or(true);

                let auto_bind_audio = plugin
                    .params
                    .get(ParamIdx::AutoBindAudio)
                    .ok()
                    .and_then(|p| p.as_checkbox().ok().map(|c| c.value()))
                    .unwrap_or(true);

                let audio_gain = plugin
                    .params
                    .get(ParamIdx::AudioGain)
                    .ok()
                    .and_then(|p| p.as_float_slider().ok().map(|f| f.value() as f32))
                    .unwrap_or(1.0);

                let audio_smoothing = plugin
                    .params
                    .get(ParamIdx::AudioSmoothing)
                    .ok()
                    .and_then(|p| p.as_float_slider().ok().map(|f| f.value() as f32))
                    .unwrap_or(0.5);

                let (shader_id, src_hash) = if let Some(local_init) = local.local_init.as_ref() {
                    let h = local
                        .src
                        .as_deref()
                        .map(tweak_shader_core::hash_str)
                        .unwrap_or(0);
                    (local_init.compiled.id, h)
                } else {
                    (0, 0)
                };

                let cache_key: [u64; 5] = [
                    shader_id,
                    src_hash,
                    ((audio_gain.to_bits() as u64) << 32) | (audio_smoothing.to_bits() as u64),
                    auto_bind_audio as u64,
                    is_image_filter as u64,
                ];
                let _ = cb.guid_mix_in_ptr(&cache_key);

                log::debug!(
                    "SmartPreRender: shader_id={shader_id}, bpc={}, gpu={:?}",
                    extra.bit_depth(),
                    extra.what_gpu(),
                );

                // Two-step full-frame primary checkout (avoids ROI clipping in zoomed comp views).
                if let Ok(width_test) = cb.checkout_layer(
                    0,
                    INPUT_LAYER_CHECKOUT_ID.idx() - 1,
                    &req,
                    in_data.current_time(),
                    in_data.time_step(),
                    in_data.time_scale(),
                ) {
                    req.rect = width_test.max_result_rect;
                    let res = cb.checkout_layer(
                        0,
                        INPUT_LAYER_CHECKOUT_ID.idx(),
                        &req,
                        in_data.current_time(),
                        in_data.time_step(),
                        in_data.time_scale(),
                    )?;

                    let mut result_rect: ae::Rect = res.result_rect.into();
                    let mut max_rect: ae::Rect = res.max_result_rect.into();

                    if let Some(local_init) = local.local_init.as_ref() {
                        let mut first_image = true;
                        for (i, (name, input)) in
                            local_init.compiled.document.inputs.iter().enumerate()
                        {
                            if !input.is_user_image_input() {
                                continue;
                            }
                            if first_image && is_image_filter {
                                first_image = false;
                                continue;
                            }
                            if !param_util::is_input_visible(
                                plugin.params,
                                &local_init.compiled.document,
                                name,
                            ) {
                                continue;
                            }
                            let p_idx = param_util::as_param_index(i, input);
                            if let Ok(extra_res) = cb.checkout_layer(
                                p_idx.idx(),
                                p_idx.idx(),
                                &req,
                                in_data.current_time(),
                                in_data.time_step(),
                                in_data.time_scale(),
                            ) {
                                let er: ae::Rect = extra_res.result_rect.into();
                                if er.right > er.left && er.bottom > er.top {
                                    result_rect.left = result_rect.left.min(er.left);
                                    result_rect.top = result_rect.top.min(er.top);
                                    result_rect.right = result_rect.right.max(er.right);
                                    result_rect.bottom = result_rect.bottom.max(er.bottom);
                                }
                                let em: ae::Rect = extra_res.max_result_rect.into();
                                if em.right > em.left && em.bottom > em.top {
                                    max_rect.left = max_rect.left.min(em.left);
                                    max_rect.top = max_rect.top.min(em.top);
                                    max_rect.right = max_rect.right.max(em.right);
                                    max_rect.bottom = max_rect.bottom.max(em.bottom);
                                }
                            }
                        }
                    }

                    extra.set_result_rect(result_rect);
                    extra.set_max_result_rect(max_rect);
                    extra.set_returns_extra_pixels(true);
                }
            }
            Command::SmartRender { extra } => {
                if let Err(err) = render::render(plugin, &mut local, &extra) {
                    log::error!("SmartRender failed: {err:?}");
                    return Err(err);
                }
            }
            Command::SmartRenderGpu { extra } => {
                if let Err(err) = gpu_interop::render_gpu(plugin, &mut local, &extra) {
                    log::error!("SmartRenderGpu failed: {err:?}");
                    return Err(err);
                }
            }
            _ => {}
        }

        Ok(())
    }
}
