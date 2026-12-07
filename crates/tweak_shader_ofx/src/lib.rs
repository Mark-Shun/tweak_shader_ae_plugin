#![allow(non_upper_case_globals)]

mod logging;
mod ofx_sys;
mod params;
mod render;

use std::cell::UnsafeCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use parking_lot::Mutex;
use tweak_shader_core::CompiledShader;
use tweak_shader_core::wgpu::TextureFormat;

use ofx_sys::*;
use params::{
    P_AUTO_RELOAD, P_IS_IMAGE_FILTER, P_LOG_LEVEL, P_RELOAD_SHADER, P_SHADER_FILE, P_UNLOAD_SHADER,
    P_USE_TIMELINE_TIME,
};

const AUTO_RELOAD_MIN_INTERVAL: Duration = Duration::from_millis(300);
const kOfxImageEffectPropFrameRate: &CStr = c"OfxImageEffectPropFrameRate";

static HOST_PTR: AtomicPtr<OfxHost> = AtomicPtr::new(std::ptr::null_mut());
static SUITES: OnceLock<OfxSuites> = OnceLock::new();

struct SyncOfxPlugin(UnsafeCell<OfxPlugin>);
unsafe impl Sync for SyncOfxPlugin {}

static OFX_PLUGIN: SyncOfxPlugin = SyncOfxPlugin(UnsafeCell::new(OfxPlugin {
    plugin_api: kOfxImageEffectPluginApi,
    api_version: 1,
    plugin_identifier: kOfxPluginIdentifier,
    plugin_version_major: 2,
    plugin_version_minor: 0,
    set_host: Some(set_host_info),
    main_entry: Some(plugin_main),
}));

#[unsafe(no_mangle)]
pub extern "C" fn OfxGetNumberOfPlugins() -> c_int {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn OfxGetPlugin(nth: c_int) -> *mut OfxPlugin {
    if nth == 0 {
        OFX_PLUGIN.0.get()
    } else {
        std::ptr::null_mut()
    }
}

unsafe extern "C" fn set_host_info(host: *mut OfxHost) {
    HOST_PTR.store(host, Ordering::Release);
}

#[derive(Default)]
struct ShaderSlot {
    src: Option<String>,
    src_path: Option<PathBuf>,
    last_mtime: Option<SystemTime>,
    last_check: Option<Instant>,
    compiled: Option<Arc<CompiledShader>>,
}

struct OfxInstance {
    state: Mutex<ShaderSlot>,
}

impl OfxInstance {
    fn new() -> Self {
        Self {
            state: Mutex::new(ShaderSlot::default()),
        }
    }

    fn load_path(&self, path: &str, fmt: TextureFormat) -> Result<(), String> {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            let mut slot = self.state.lock();
            *slot = ShaderSlot::default();
            return Ok(());
        }
        let pb = PathBuf::from(trimmed);
        let src = std::fs::read_to_string(&pb)
            .map_err(|e| format!("Failed reading '{}': {e}", pb.display()))?;
        let mtime = std::fs::metadata(&pb).and_then(|m| m.modified()).ok();

        let global = render::get_gpu_global()?;
        let compiled = global
            .pipeline_cache
            .get_or_compile(&src, fmt, None, &global.device)
            .map_err(|e| format!("Compile error in '{}': {e}", pb.display()))?;

        log::info!(
            "Loaded OFX shader '{}' (id={}, fmt={:?}, inputs={})",
            pb.display(),
            compiled.id,
            compiled.format,
            compiled.document.inputs.len(),
        );

        let mut slot = self.state.lock();
        slot.src = Some(src);
        slot.src_path = Some(pb);
        slot.last_mtime = mtime;
        slot.last_check = Some(Instant::now());
        slot.compiled = Some(compiled);
        Ok(())
    }

    fn check_auto_reload(&self, fmt: TextureFormat) -> bool {
        let mut slot = self.state.lock();
        let Some(path) = slot.src_path.clone() else {
            return false;
        };
        if let Some(prev) = slot.last_check {
            if prev.elapsed() < AUTO_RELOAD_MIN_INTERVAL {
                return false;
            }
        }
        slot.last_check = Some(Instant::now());

        let Ok(mtime) = std::fs::metadata(&path).and_then(|m| m.modified()) else {
            return false;
        };
        if slot.last_mtime == Some(mtime) {
            return false;
        }
        slot.last_mtime = Some(mtime);

        let Ok(new_src) = std::fs::read_to_string(&path) else {
            return false;
        };
        if slot.src.as_deref() == Some(new_src.as_str()) {
            return false;
        }

        let Ok(global) = render::get_gpu_global() else {
            return false;
        };
        match global
            .pipeline_cache
            .get_or_compile(&new_src, fmt, None, &global.device)
        {
            Ok(compiled) => {
                log::info!("Auto-reloaded OFX shader '{}'", path.display());
                slot.src = Some(new_src);
                slot.compiled = Some(compiled);
                true
            }
            Err(e) => {
                log::warn!("Auto-reload compile error: {e}");
                false
            }
        }
    }
}

fn get_suites() -> Option<&'static OfxSuites> {
    if let Some(s) = SUITES.get() {
        return Some(s);
    }
    let host = HOST_PTR.load(Ordering::Acquire);
    if host.is_null() {
        return None;
    }
    let fetched = unsafe { OfxSuites::fetch(host)? };
    let _ = SUITES.set(fetched);
    SUITES.get()
}

fn get_instance_mut(suites: &OfxSuites, effect: OfxImageEffectHandle) -> Option<&'static mut OfxInstance> {
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();
    let st = unsafe { (suites.effect.get_property_set)(effect, &mut props) };
    if st != kOfxStatOK || props.is_null() {
        return None;
    }
    let ptr = suites.prop_get_pointer(props, kOfxPropInstanceData, 0)? as *mut OfxInstance;
    unsafe { ptr.as_mut() }
}

unsafe extern "C" fn plugin_main(
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus {
    if action.is_null() {
        return kOfxStatErrFatal;
    }
    let action_str = unsafe { CStr::from_ptr(action) }.to_str().unwrap_or("");
    let effect = handle as OfxImageEffectHandle;

    match action_str {
        kOfxActionLoad => {
            logging::init_logging();
            if get_suites().is_none() {
                return kOfxStatErrMissingHostFeature;
            }
            kOfxStatOK
        }
        kOfxActionUnload => kOfxStatOK,
        kOfxActionDescribe => {
            let Some(suites) = get_suites() else {
                return kOfxStatErrMissingHostFeature;
            };
            describe(suites, effect)
        }
        kOfxImageEffectActionDescribeInContext => {
            let Some(suites) = get_suites() else {
                return kOfxStatErrMissingHostFeature;
            };
            describe_in_context(suites, effect, in_args)
        }
        kOfxActionCreateInstance => {
            let Some(suites) = get_suites() else {
                return kOfxStatErrMissingHostFeature;
            };
            create_instance(suites, effect)
        }
        kOfxActionDestroyInstance => {
            let Some(suites) = get_suites() else {
                return kOfxStatOK;
            };
            destroy_instance(suites, effect)
        }
        kOfxActionInstanceChanged => {
            let Some(suites) = get_suites() else {
                return kOfxStatOK;
            };
            instance_changed(suites, effect, in_args)
        }
        kOfxImageEffectActionGetClipPreferences => {
            let Some(suites) = get_suites() else {
                return kOfxStatReplyDefault;
            };
            suites.prop_set_int(out_args, kOfxImageEffectFrameVarying, 0, 1);
            kOfxStatOK
        }
        kOfxImageEffectActionIsIdentity => kOfxStatReplyDefault,
        kOfxImageEffectActionRender => {
            let Some(suites) = get_suites() else {
                return kOfxStatFailed;
            };
            render_action(suites, effect, in_args)
        }
        _ => kOfxStatReplyDefault,
    }
}

fn describe(suites: &OfxSuites, effect: OfxImageEffectHandle) -> OfxStatus {
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_property_set)(effect, &mut props) != kOfxStatOK {
            return kOfxStatFailed;
        }
    }
    suites.prop_set_str(props, kOfxPropLabel, 0, "TweakShader - SF Edit");
    suites.prop_set_str(props, kOfxImageEffectPluginPropGrouping, 0, "Shaders");

    suites.prop_set_cstr(
        props,
        kOfxImageEffectPropSupportedContexts,
        0,
        kOfxImageEffectContextFilter,
    );
    suites.prop_set_cstr(
        props,
        kOfxImageEffectPropSupportedContexts,
        1,
        kOfxImageEffectContextGeneral,
    );

    suites.prop_set_cstr(
        props,
        kOfxImageEffectPropSupportedPixelDepths,
        0,
        kOfxBitDepthFloat,
    );
    suites.prop_set_cstr(
        props,
        kOfxImageEffectPropSupportedPixelDepths,
        1,
        kOfxBitDepthShort,
    );
    suites.prop_set_cstr(
        props,
        kOfxImageEffectPropSupportedPixelDepths,
        2,
        kOfxBitDepthByte,
    );

    suites.prop_set_int(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    suites.prop_set_int(props, kOfxImageEffectPropSupportsMultiResolution, 0, 1);
    suites.prop_set_cstr(
        props,
        kOfxImageEffectPropRenderThreadSafety,
        0,
        kOfxImageEffectRenderFullySafe,
    );

    kOfxStatOK
}

fn describe_in_context(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
) -> OfxStatus {
    let context = suites
        .prop_get_str(in_args, kOfxImageEffectPropContext, 0)
        .unwrap_or_default();
    let is_general = context == "OfxImageEffectContextGeneral";

    // Output clip
    let mut clip_props: OfxPropertySetHandle = std::ptr::null_mut();
    unsafe {
        let _ = (suites.effect.clip_define)(
            effect,
            kOfxImageEffectOutputClipName.as_ptr(),
            &mut clip_props,
        );
    }
    suites.prop_set_cstr(
        clip_props,
        kOfxImageEffectPropSupportedComponents,
        0,
        kOfxImageComponentRGBA,
    );

    // Primary Source clip
    clip_props = std::ptr::null_mut();
    unsafe {
        let _ = (suites.effect.clip_define)(
            effect,
            kOfxImageEffectSimpleSourceClipName.as_ptr(),
            &mut clip_props,
        );
    }
    suites.prop_set_cstr(
        clip_props,
        kOfxImageEffectPropSupportedComponents,
        0,
        kOfxImageComponentRGBA,
    );
    if is_general {
        suites.prop_set_int(clip_props, kOfxImageClipPropOptional, 0, 1);
    }

    // 4 Optional aux input clips (depth_map, custom_pattern, Shadertoy channels)
    for (idx, clip_name) in params::AUX_CLIP_NAMES.iter().enumerate() {
        clip_props = std::ptr::null_mut();
        unsafe {
            let _ = (suites.effect.clip_define)(effect, clip_name.as_ptr(), &mut clip_props);
        }
        suites.prop_set_cstr(
            clip_props,
            kOfxImageEffectPropSupportedComponents,
            0,
            kOfxImageComponentRGBA,
        );
        suites.prop_set_int(clip_props, kOfxImageClipPropOptional, 0, 1);
        suites.prop_set_str(
            clip_props,
            kOfxPropLabel,
            0,
            params::AUX_CLIP_DEFAULT_LABELS[idx],
        );
    }

    let mut param_set: OfxParamSetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_param_set)(effect, &mut param_set) != kOfxStatOK {
            return kOfxStatFailed;
        }
    }
    params::define_params(suites, param_set);

    kOfxStatOK
}

fn create_instance(suites: &OfxSuites, effect: OfxImageEffectHandle) -> OfxStatus {
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_property_set)(effect, &mut props) != kOfxStatOK {
            return kOfxStatFailed;
        }
    }

    let inst = Box::new(OfxInstance::new());
    let inst_ptr = Box::into_raw(inst);
    suites.prop_set_pointer(props, kOfxPropInstanceData, 0, inst_ptr as *mut c_void);

    // Sync saved project state if opening an existing Resolve project
    let mut param_set: OfxParamSetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_param_set)(effect, &mut param_set) == kOfxStatOK {
            if let Some((h, _)) = suites.get_param_handle(param_set, P_LOG_LEVEL) {
                if let Some(choice) = suites.param_get_int(h, 0.0) {
                    logging::set_log_verbosity(logging::LogVerbosity::from_ofx_choice(choice));
                }
            }
            if let Some((h, _)) = suites.get_param_handle(param_set, P_SHADER_FILE) {
                if let Some(path) = suites.param_get_string(h, 0.0) {
                    if !path.trim().is_empty() {
                        let inst_ref = &*inst_ptr;
                        let _ = inst_ref.load_path(&path, TextureFormat::Rgba32Float);
                    }
                }
            }
            let compiled = (&*inst_ptr).state.lock().compiled.clone();
            params::sync_shader_ui(suites, effect, param_set, compiled.as_ref(), false, 0.0);
        }
    }

    kOfxStatOK
}

fn destroy_instance(suites: &OfxSuites, effect: OfxImageEffectHandle) -> OfxStatus {
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_property_set)(effect, &mut props) != kOfxStatOK {
            return kOfxStatOK;
        }
    }
    if let Some(ptr) = suites.prop_get_pointer(props, kOfxPropInstanceData, 0) {
        if !ptr.is_null() {
            suites.prop_set_pointer(props, kOfxPropInstanceData, 0, std::ptr::null_mut());
            unsafe {
                drop(Box::from_raw(ptr as *mut OfxInstance));
            }
        }
    }
    kOfxStatOK
}

fn instance_changed(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
) -> OfxStatus {
    let Some(inst) = get_instance_mut(suites, effect) else {
        return kOfxStatOK;
    };
    let mut param_set: OfxParamSetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_param_set)(effect, &mut param_set) != kOfxStatOK {
            return kOfxStatOK;
        }
    }

    let time = suites.prop_get_double(in_args, kOfxPropTime, 0).unwrap_or(0.0);
    let changed_type = suites.prop_get_str(in_args, kOfxPropType, 0).unwrap_or_default();
    let changed_name = suites.prop_get_str(in_args, kOfxPropName, 0).unwrap_or_default();
    if changed_type != kOfxTypeParameter {
        return kOfxStatReplyDefault;
    }

    if changed_name == P_LOG_LEVEL.to_str().unwrap() {
        if let Some((h, _)) = suites.get_param_handle(param_set, P_LOG_LEVEL) {
            if let Some(choice) = suites.param_get_int(h, time) {
                logging::set_log_verbosity(logging::LogVerbosity::from_ofx_choice(choice));
            }
        }
        return kOfxStatOK;
    }

    if changed_name == P_SHADER_FILE.to_str().unwrap() {
        if let Some((h, _)) = suites.get_param_handle(param_set, P_SHADER_FILE) {
            if let Some(path) = suites.param_get_string(h, time) {
                if let Err(err) = inst.load_path(&path, TextureFormat::Rgba32Float) {
                    log::error!("OFX shader load error: {err}");
                }
                let compiled = inst.state.lock().compiled.clone();
                params::sync_shader_ui(suites, effect, param_set, compiled.as_ref(), true, time);
            }
        }
        return kOfxStatOK;
    }

    if changed_name == P_RELOAD_SHADER.to_str().unwrap() {
        if let Some((h, _)) = suites.get_param_handle(param_set, P_SHADER_FILE) {
            if let Some(path) = suites.param_get_string(h, time) {
                if let Err(err) = inst.load_path(&path, TextureFormat::Rgba32Float) {
                    log::error!("OFX shader reload error: {err}");
                }
                if let Ok(global) = render::get_gpu_global() {
                    global.audio_files.invalidate();
                }
                let compiled = inst.state.lock().compiled.clone();
                params::sync_shader_ui(suites, effect, param_set, compiled.as_ref(), false, time);
            }
        }
        return kOfxStatOK;
    }

    if changed_name == P_UNLOAD_SHADER.to_str().unwrap() {
        *inst.state.lock() = ShaderSlot::default();
        if let Some((h, _)) = suites.get_param_handle(param_set, P_SHADER_FILE) {
            suites.param_set_str(h, "");
        }
        params::sync_shader_ui(suites, effect, param_set, None, false, time);
        return kOfxStatOK;
    }

    if changed_name == P_IS_IMAGE_FILTER.to_str().unwrap()
        || changed_name == P_USE_TIMELINE_TIME.to_str().unwrap()
        || changed_name.starts_with("dyn_choice_")
        || changed_name.starts_with("dyn_bool_")
    {
        let compiled = inst.state.lock().compiled.clone();
        params::sync_shader_ui(suites, effect, param_set, compiled.as_ref(), false, time);
        return kOfxStatOK;
    }

    kOfxStatReplyDefault
}

fn render_action(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    in_args: OfxPropertySetHandle,
) -> OfxStatus {
    let time = suites.prop_get_double(in_args, kOfxPropTime, 0).unwrap_or(0.0);
    let Some(inst) = get_instance_mut(suites, effect) else {
        return render::passthrough_source(suites, effect, time)
            .map(|()| kOfxStatOK)
            .unwrap_or(kOfxStatFailed);
    };

    let mut param_set: OfxParamSetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.get_param_set)(effect, &mut param_set) != kOfxStatOK {
            return kOfxStatFailed;
        }
    }

    let auto_reload = suites
        .get_param_handle(param_set, P_AUTO_RELOAD)
        .and_then(|(h, _)| suites.param_get_bool(h, time))
        .unwrap_or(true);

    let fmt = {
        let lock = inst.state.lock();
        lock.compiled
            .as_ref()
            .map(|c| c.format)
            .unwrap_or(TextureFormat::Rgba32Float)
    };

    // Defensive sync in case a render-thread clone did not receive InstanceChanged
    if let Some((h, _)) = suites.get_param_handle(param_set, P_SHADER_FILE) {
        if let Some(path_str) = suites.param_get_string(h, time) {
            let trimmed = path_str.trim();
            if !trimmed.is_empty() {
                let needs_load = {
                    let lock = inst.state.lock();
                    lock.compiled.is_none()
                        || lock.src_path.as_deref() != Some(std::path::Path::new(trimmed))
                };
                if needs_load {
                    if let Err(err) = inst.load_path(trimmed, fmt) {
                        log::error!("OFX render-clone shader sync failed: {err}");
                    }
                }
            }
        }
    }

    if auto_reload {
        let _ = inst.check_auto_reload(fmt);
    }

    let (mut compiled, src_opt) = {
        let lock = inst.state.lock();
        (lock.compiled.clone(), lock.src.clone())
    };

    let Some(ref mut compiled_shader) = compiled else {
        return render::passthrough_source(suites, effect, time)
            .map(|()| kOfxStatOK)
            .unwrap_or(kOfxStatFailed);
    };

    let src_text = src_opt.as_deref().unwrap_or("");
    let frame_rate = read_clip_frame_rate(suites, effect).unwrap_or(24.0);

    match render::render_frame(
        suites,
        effect,
        param_set,
        compiled_shader,
        src_text,
        time,
        frame_rate,
    ) {
        Ok(()) => {
            if let Some(updated) = compiled {
                inst.state.lock().compiled = Some(updated);
            }
            kOfxStatOK
        }
        Err(err) => {
            log::error!("OFX render error: {err}");
            let _ = render::passthrough_source(suites, effect, time);
            kOfxStatOK
        }
    }
}

fn read_clip_frame_rate(suites: &OfxSuites, effect: OfxImageEffectHandle) -> Option<f64> {
    let mut clip: OfxImageClipHandle = std::ptr::null_mut();
    let mut props: OfxPropertySetHandle = std::ptr::null_mut();
    unsafe {
        if (suites.effect.clip_get_handle)(
            effect,
            kOfxImageEffectOutputClipName.as_ptr(),
            &mut clip,
            &mut props,
        ) == kOfxStatOK
        {
            if let Some(fps) = suites.prop_get_double(props, kOfxImageEffectPropFrameRate, 0) {
                if fps > 0.0 {
                    return Some(fps);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use render::{OfxImageView, OfxPixelFormat, readback_to_ofx_yflipped, upload_ofx_image_yflipped};

    #[test]
    fn ofx_plugin_descriptor_exports_match_spec() {
        assert_eq!(OfxGetNumberOfPlugins(), 1);
        let p0 = OfxGetPlugin(0);
        assert!(!p0.is_null());
        assert!(OfxGetPlugin(1).is_null());

        let plugin = unsafe { &*p0 };
        let api = unsafe { CStr::from_ptr(plugin.plugin_api) }.to_str().unwrap();
        let id = unsafe { CStr::from_ptr(plugin.plugin_identifier) }
            .to_str()
            .unwrap();
        assert_eq!(api, "OfxImageEffectPluginAPI");
        assert_eq!(plugin.api_version, 1);
        assert_eq!(id, "com.sfedit.TweakShaderSFEdit");
        assert!(plugin.set_host.is_some());
        assert!(plugin.main_entry.is_some());
    }

    #[test]
    fn ofx_yflip_roundtrip_positive_and_negative_stride() {
        let w = 4u32;
        let h = 3u32;
        let mut src_rgba8 = vec![0u8; (w * h * 4) as usize];
        // Bottom row (y=0 in OFX) = red, top row (y=2 in OFX) = blue
        for x in 0..w as usize {
            src_rgba8[x * 4] = 250; // bottom row R
            src_rgba8[x * 4 + 3] = 255;
            let top = (2 * w as usize + x) * 4;
            src_rgba8[top + 2] = 200; // top row B
            src_rgba8[top + 3] = 255;
        }

        let view = OfxImageView::from_raw_test(
            src_rgba8.as_mut_ptr(),
            w,
            h,
            (w * 4) as isize,
            OfxPixelFormat::Byte,
        );
        let mut gpu_top_down = Vec::new();
        unsafe { upload_ofx_image_yflipped(&view, TextureFormat::Rgba8Unorm, &mut gpu_top_down) };

        // Top row in Vulkan (row 0) must now be blue!
        assert_eq!(gpu_top_down[2], 200);
        assert_eq!(gpu_top_down[(2 * w as usize) * 4], 250);

        let mut dst_rgba8 = vec![0u8; (w * h * 4) as usize];
        let out_view = OfxImageView::from_raw_test(
            dst_rgba8.as_mut_ptr(),
            w,
            h,
            (w * 4) as isize,
            OfxPixelFormat::Byte,
        );
        unsafe { readback_to_ofx_yflipped(&gpu_top_down, (w * 4) as usize, &out_view) };
        assert_eq!(dst_rgba8, src_rgba8);

        // Negative rowBytes (flipped buffer starting at last row)
        let last_row_ptr = unsafe { src_rgba8.as_mut_ptr().add((2 * w * 4) as usize) };
        let neg_view = OfxImageView::from_raw_test(
            last_row_ptr,
            w,
            h,
            -((w * 4) as isize),
            OfxPixelFormat::Float,
        );
        let mut f32_buf = vec![0.25f32; (w * h * 4) as usize];
        let f32_ptr = unsafe { f32_buf.as_mut_ptr().add((2 * w * 4) as usize) as *mut u8 };
        let neg_f32 = OfxImageView::from_raw_test(
            f32_ptr,
            w,
            h,
            -((w * 16) as isize),
            OfxPixelFormat::Float,
        );
        let _ = neg_view;
        let mut gpu_f32 = Vec::new();
        unsafe { upload_ofx_image_yflipped(&neg_f32, TextureFormat::Rgba32Float, &mut gpu_f32) };
        assert_eq!(gpu_f32.len(), (w * h * 16) as usize);
    }

    #[test]
    fn ofx_f16_conversion_roundtrip() {
        let vals = [0.0f32, 0.25, 0.5, 1.0, 2.5];
        for &v in &vals {
            let h = render::f32_to_f16_bits(v);
            let back = render::f16_bits_to_f32(h);
            assert!((v - back).abs() < 1e-3, "f16 mismatch {v} -> {back}");
        }
    }

    #[test]
    fn ofx_headless_vulkan_renders_to_float_clip() {
        let Ok(global) = render::get_gpu_global() else {
            return;
        };
        let depth_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../depth wrap effect/depth_matrix_wrap_tweak_shader.glsl");
        let src = if depth_path.exists() {
            std::fs::read_to_string(&depth_path).expect("read depth wrap shader")
        } else {
            include_str!("../../../example_shaders/audio_reactive_spectrum.glsl").to_owned()
        };

        let compiled = global
            .pipeline_cache
            .get_or_compile(&src, TextureFormat::Rgba32Float, None, &global.device)
            .expect("compile Rgba32Float");

        let w = 64u32;
        let h = 64u32;
        let mut ri = tweak_shader_core::RenderInstance::from_compiled(
            compiled,
            &global.device,
            &global.queue,
        );
        ri.update_resolution([w as f32, h as f32]);
        ri.update_time(1.0);

        let tex = global.device.create_texture(&tweak_shader_core::wgpu::TextureDescriptor {
            label: None,
            size: tweak_shader_core::wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: tweak_shader_core::wgpu::TextureDimension::D2,
            format: TextureFormat::Rgba32Float,
            usage: tweak_shader_core::wgpu::TextureUsages::RENDER_ATTACHMENT
                | tweak_shader_core::wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        let unaligned_row = w * 16;
        let aligned_row = (unaligned_row + 255) & !255;
        let staging = global.device.create_buffer(&tweak_shader_core::wgpu::BufferDescriptor {
            label: None,
            size: (aligned_row * h) as u64,
            usage: tweak_shader_core::wgpu::BufferUsages::MAP_READ
                | tweak_shader_core::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = global
            .device
            .create_command_encoder(&Default::default());
        ri.encode_render(&global.queue, &global.device, &mut enc, view, w, h);
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            tweak_shader_core::wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: tweak_shader_core::wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(aligned_row),
                    rows_per_image: None,
                },
            },
            tweak_shader_core::wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        global.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(tweak_shader_core::wgpu::MapMode::Read, |r| r.unwrap());
        let _ = global.device.poll(tweak_shader_core::wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let mapped = slice.get_mapped_range().expect("map");
        let mut ofx_out = vec![0u8; (w * h * 16) as usize];
        let out_view = OfxImageView::from_raw_test(
            ofx_out.as_mut_ptr(),
            w,
            h,
            (w * 16) as isize,
            OfxPixelFormat::Float,
        );
        unsafe { readback_to_ofx_yflipped(&mapped, aligned_row as usize, &out_view) };
        drop(mapped);
        staging.unmap();
        let floats: &[f32] = bytemuck::cast_slice(&ofx_out);
        assert!(floats.iter().any(|&v| v > 0.0), "OFX RGBA32F output was all zero");
    }
}
