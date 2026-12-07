use crate::audio::{AUDIO_TEXTURE_HEIGHT, AUDIO_TEXTURE_WIDTH, AudioAnalyzer, AudioFrame};
use crate::readback::ReadbackFormat;
use crate::swizzle;
use crate::{INPUT_LAYER_CHECKOUT_ID, Local, ParamIdx, PluginState, param_util};
use after_effects as ae;
use after_effects::{Error, Param, ParamDef, SmartRenderCallbacks, SmartRenderExtra};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tweak_shader_core::{InputType, RenderInstance, TextureDesc, wgpu};

struct CheckedOutLayer {
    cb: SmartRenderCallbacks,
    checkout_id: u32,
    layer: ae::Layer,
}

impl Drop for CheckedOutLayer {
    fn drop(&mut self) {
        let _ = self.cb.checkin_layer_pixels(self.checkout_id);
    }
}

pub struct FrameParams {
    pub time_secs: f32,
    pub time_delta_secs: f32,
    pub frame_rate: f32,
    pub frame_index: u32,
    pub date: [f32; 4],
    pub audio_gain: f32,
    pub audio_smoothing: f32,
    pub auto_bind_audio: bool,
    pub audio_param_idx: i32,
    pub image_layers: Vec<(String, ParamIdx)>,
    pub null_images: Vec<String>,
}

pub fn render(
    state: &mut PluginState,
    instance: &mut Local,
    extra: &SmartRenderExtra,
) -> Result<(), Error> {
    let Some(global) = state.global.as_init() else {
        return Err(Error::Generic);
    };
    let global = Arc::clone(global);

    let bit_depth = extra.bit_depth();
    let readback_fmt = match bit_depth {
        8 => ReadbackFormat::U8,
        16 => ReadbackFormat::U16,
        32 => ReadbackFormat::F32,
        _ => ReadbackFormat::U8,
    };

    let compiled = {
        let Some(local_init) = instance.local_init.as_ref() else {
            return passthrough_layer(extra, bit_depth);
        };
        if local_init.fmt != readback_fmt.shader_texture_format() {
            // Ensure compiled for the active bit depth
            instance.init_or_update(&global, bit_depth.into());
            let Some(local_init) = instance.local_init.as_ref() else {
                return passthrough_layer(extra, bit_depth);
            };
            Arc::clone(&local_init.compiled)
        } else {
            Arc::clone(&local_init.compiled)
        }
    };

    let frame_params = collect_frame_params(&compiled, state)?;
    let audio_frame = evaluate_audio(&global.audio_analyzer, &state.in_data, &frame_params);

    let cb = extra.callbacks();
    let checked_out_layers: Vec<(String, CheckedOutLayer)> = frame_params
        .image_layers
        .iter()
        .filter_map(|(name, index)| {
            let id = index.idx() as u32;
            let layer = cb.checkout_layer_pixels(id).ok()??;
            Some((
                name.clone(),
                CheckedOutLayer {
                    cb,
                    checkout_id: id,
                    layer,
                },
            ))
        })
        .collect();

    let _primary_input_guard = if checked_out_layers.is_empty() {
        let in_id = INPUT_LAYER_CHECKOUT_ID.idx() as u32;
        cb.checkout_layer_pixels(in_id)
            .ok()
            .flatten()
            .map(|layer| CheckedOutLayer {
                cb,
                checkout_id: in_id,
                layer,
            })
    } else {
        None
    };

    let Some(mut out_layer) = cb.checkout_output()? else {
        return Ok(());
    };

    let width = out_layer.width() as u32;
    let height = out_layer.height() as u32;
    let out_stride = out_layer.buffer_stride();
    if width == 0 || height == 0 {
        return Ok(());
    }

    crate::types::log_render_path_once(
        compiled.id,
        bit_depth,
        false,
        width,
        height,
        audio_frame.is_some(),
    );
    log::debug!(
        "CPU SmartRender: t={:.3}s {}x{} {}bpc shader_id={}",
        frame_params.time_secs,
        width,
        height,
        bit_depth,
        compiled.id,
    );

    let limits = global.device.limits();
    let buffer_size = out_stride as u64 * height as u64;
    if buffer_size > limits.max_buffer_size {
        state.out_data.set_error_msg(&format!(
            "Buffer size {buffer_size} exceeds GPU max {}",
            limits.max_buffer_size
        ));
        return Ok(());
    }
    if width > limits.max_texture_dimension_2d || height > limits.max_texture_dimension_2d {
        state.out_data.set_error_msg(&format!(
            "Texture {width}x{height} exceeds GPU max {}",
            limits.max_texture_dimension_2d
        ));
        return Ok(());
    }

    let u16_pipelines = if readback_fmt == ReadbackFormat::U16 {
        Some(Arc::clone(&global.u16_pipelines))
    } else {
        None
    };

    let pool = global.worker_pools.get_or_create(
        &compiled,
        &global.device,
        &global.queue,
        u16_pipelines,
    );

    let render_res: Result<(), String> = pool.with_worker(&global.device, &global.queue, |worker| {
        sync_worker_uniforms(&mut worker.instance, state, &frame_params, audio_frame.as_deref())
            .map_err(|e| format!("Failed syncing parameters: {e:?}"))?;

        worker.readback.ensure_allocated(
            &global.device,
            width,
            height,
            readback_fmt,
            compiled.is_compute(),
        );

        let mut encoder = global
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("TweakShaderSFEdit Frame Encoder"),
            });

        // Upload audio texture(s)
        if let Some(ref audio) = audio_frame {
            upload_audio_textures(
                &mut worker.instance,
                audio,
                frame_params.auto_bind_audio,
                &global.device,
                &global.queue,
            );
        }

        // Upload checked-out layer textures (with CPU swizzle for 8/32-bpc, or GPU compute for 16-bpc)
        if readback_fmt == ReadbackFormat::U16 {
            if let Some(conv) = worker.u16_conv.as_mut() {
                for (name, checked) in &checked_out_layers {
                    conv.upload_and_encode_input(
                        &global.device,
                        &global.queue,
                        &mut encoder,
                        name,
                        checked.layer.width() as u32,
                        checked.layer.height() as u32,
                        checked.layer.buffer_stride() as u32,
                        checked.layer.buffer(),
                    );
                }
                for (name, _) in &checked_out_layers {
                    if let Some(tex) = conv.get_fp16_input(name) {
                        worker.instance.load_shared_texture(tex, name);
                    }
                }
            }
        } else {
            let shader_fmt = readback_fmt.shader_texture_format();
            let bpp = readback_fmt.readback_bpp() as usize;
            for (name, checked) in &checked_out_layers {
                let lw = checked.layer.width();
                let lh = checked.layer.height();
                if lw == 0 || lh == 0 {
                    continue;
                }
                let src_stride = checked.layer.buffer_stride();
                let dst_stride = lw * bpp;
                let needed = dst_stride * lh;
                if worker.readback.upload_scratch.len() < needed {
                    worker.readback.upload_scratch.resize(needed, 0);
                }
                let scratch = &mut worker.readback.upload_scratch[..needed];
                match readback_fmt {
                    ReadbackFormat::U8 => {
                        swizzle::argb8_to_rgba8(
                            checked.layer.buffer(),
                            src_stride,
                            scratch,
                            dst_stride,
                            lw,
                            lh,
                        );
                    }
                    ReadbackFormat::F32 => {
                        swizzle::argb32f_to_rgba32f(
                            checked.layer.buffer(),
                            src_stride,
                            scratch,
                            dst_stride,
                            lw,
                            lh,
                        );
                    }
                    ReadbackFormat::U16 => unreachable!(),
                }
                worker.instance.load_texture(
                    name,
                    TextureDesc {
                        width: lw as u32,
                        height: lh as u32,
                        stride: Some(dst_stride as u32),
                        data: scratch,
                        format: shader_fmt,
                    },
                    &global.device,
                    &global.queue,
                );
            }
        }

        worker.instance.update_resolution([width as f32, height as f32]);
        worker.instance.encode_render(
            &global.queue,
            &global.device,
            &mut encoder,
            worker.readback.render_view().clone(),
            width,
            height,
        );

        if readback_fmt == ReadbackFormat::U16 {
            if let (Some(conv), Some((fp_view, u15_view))) =
                (&worker.u16_conv, worker.readback.u16_views())
            {
                conv.encode_output(&global.device, &mut encoder, fp_view, u15_view, width, height);
            }
        }

        worker.readback.encode_copy_to_staging(&mut encoder);
        global.queue.submit([encoder.finish()]);

        worker
            .readback
            .readback_to_ae_slice(&global.device, out_layer.buffer_mut(), out_stride)
    });

    if let Err(err) = render_res {
        log::error!("TweakShaderSFEdit render failed: {err}");
        let mut end = err.len().min(250);
        while end > 0 && !err.is_char_boundary(end) {
            end -= 1;
        }
        state.out_data.set_error_msg(&err[..end]);
    }

    Ok(())
}

fn passthrough_layer(extra: &SmartRenderExtra, bit_depth: i16) -> Result<(), Error> {
    let cb = extra.callbacks();
    let in_id = INPUT_LAYER_CHECKOUT_ID.idx() as u32;
    let Ok(Some(in_layer)) = cb.checkout_layer_pixels(in_id) else {
        return Ok(());
    };
    let checked = CheckedOutLayer {
        cb,
        checkout_id: in_id,
        layer: in_layer,
    };
    let Some(mut out_layer) = cb.checkout_output()? else {
        return Ok(());
    };

    let bpp = match bit_depth {
        16 => 8usize,
        32 => 16usize,
        _ => 4usize,
    };
    let copy_w = (out_layer.width().min(checked.layer.width())).max(0) as usize;
    let copy_h = (out_layer.height().min(checked.layer.height())).max(0) as usize;
    let in_stride = checked.layer.buffer_stride();
    let out_stride = out_layer.buffer_stride();

    if copy_w > 0 && copy_h > 0 {
        crate::swizzle::copy_rows(
            checked.layer.buffer(),
            in_stride,
            out_layer.buffer_mut(),
            out_stride,
            copy_w * bpp,
            copy_h,
        );
    }
    Ok(())
}

pub fn collect_frame_params(
    compiled: &tweak_shader_core::CompiledShader,
    state: &PluginState,
) -> Result<FrameParams, Error> {
    let in_data = state.in_data;
    let current_time = in_data.current_time();
    let time_step = in_data.time_step();
    let time_scale = in_data.time_scale().max(1);
    let current_frame = in_data.current_frame();

    let is_image_filter = checkout_checkbox(state, ParamIdx::IsImageFilter).unwrap_or(true);
    let use_layer_time = checkout_checkbox(state, ParamIdx::UseLayerTime).unwrap_or(true);
    let audio_gain = checkout_float(state, ParamIdx::AudioGain).unwrap_or(1.0);
    let audio_smoothing = checkout_float(state, ParamIdx::AudioSmoothing).unwrap_or(0.5);
    let auto_bind_audio = checkout_checkbox(state, ParamIdx::AutoBindAudio).unwrap_or(true);

    let time_secs = if use_layer_time {
        (current_time as f64 / time_scale as f64) as f32
    } else {
        checkout_float(state, ParamIdx::Time).unwrap_or(0.0)
    };

    let time_delta_secs = (time_step as f64 / time_scale as f64) as f32;
    let frame_rate = if time_step > 0 {
        (time_scale as f64 / time_step as f64) as f32
    } else {
        30.0
    };

    let audio_param_idx = state
        .params
        .map
        .get(&ParamIdx::AudioLayer)
        .map(|info| info.index as i32)
        .unwrap_or_else(|| ParamIdx::AudioLayer.idx());

    let mut image_layers = Vec::new();
    let mut null_images = Vec::new();
    let mut first_image = true;

    for (i, (name, input)) in compiled.document.inputs.iter().enumerate() {
        if !input.is_user_image_input() {
            continue;
        }
        let index = param_util::as_param_index(i, input);
        if first_image && is_image_filter {
            first_image = false;
            image_layers.push((name.clone(), INPUT_LAYER_CHECKOUT_ID));
            continue;
        }
        if !param_util::is_input_visible(state.params, &compiled.document, name) {
            null_images.push(name.clone());
            continue;
        }
        let param = ParamDef::checkout(
            in_data,
            index.idx(),
            current_time,
            time_step,
            time_scale,
            None,
        )?;
        if let Ok(Param::Layer(l)) = param.as_param() {
            if l.value().is_some() {
                image_layers.push((name.clone(), index));
            } else {
                null_images.push(name.clone());
            }
        }
    }

    Ok(FrameParams {
        time_secs,
        time_delta_secs,
        frame_rate,
        frame_index: current_frame.max(0.0) as u32,
        date: current_date_vec4(),
        audio_gain,
        audio_smoothing,
        auto_bind_audio,
        audio_param_idx,
        image_layers,
        null_images,
    })
}

pub fn evaluate_audio(
    analyzer: &AudioAnalyzer,
    in_data: &ae::InData,
    frame_params: &FrameParams,
) -> Option<Arc<AudioFrame>> {
    Some(analyzer.checkout_and_analyze(
        in_data,
        frame_params.audio_param_idx,
        frame_params.audio_gain,
        frame_params.audio_smoothing,
    ))
}

pub fn sync_worker_uniforms(
    ctx: &mut RenderInstance,
    state: &PluginState,
    frame_params: &FrameParams,
    audio: Option<&AudioFrame>,
) -> Result<(), Error> {
    let in_data = state.in_data;
    let current_time = in_data.current_time();
    let time_step = in_data.time_step();
    let time_scale = in_data.time_scale().max(1);

    let ordered_inputs: Vec<(String, ParamIdx)> = ctx
        .compiled()
        .document
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, (_, ty))| ty.is_ae_param_input() && !ty.is_user_image_input())
        .map(|(i, (name, ty))| (name.clone(), param_util::as_param_index(i, ty)))
        .collect();

    for (name, index) in ordered_inputs {
        let mut param = ParamDef::checkout(
            in_data,
            index.idx(),
            current_time,
            time_step,
            time_scale,
            None,
        )?;

        let Some(mut input) = ctx.get_input_mut(&name) else {
            continue;
        };

        match param.as_param_mut()? {
            Param::CheckBox(cb) => {
                if let Some(boolean) = input.as_bool() {
                    boolean.current = if cb.value() {
                        tweak_shader_core::ShaderBool::True
                    } else {
                        tweak_shader_core::ShaderBool::False
                    };
                }
            }
            Param::Color(co) => {
                if let Some(color) = input.as_color() {
                    if let Ok(f32_col) = co.float_value() {
                        color.current = [
                            f32_col.red,
                            f32_col.green,
                            f32_col.blue,
                            f32_col.alpha,
                        ];
                    } else {
                        let val = co.value();
                        color.current = [
                            val.red as f32 / 255.0,
                            val.green as f32 / 255.0,
                            val.blue as f32 / 255.0,
                            val.alpha as f32 / 255.0,
                        ];
                    }
                }
            }
            Param::FloatSlider(fl) => {
                if let Some(float) = input.as_float() {
                    float.current = fl.value() as f32;
                }
            }
            Param::Slider(int) => {
                if let Some(ount) = input.as_int() {
                    ount.value.current = int.value();
                }
            }
            Param::Point(pt) => {
                if let Some(point) = input.as_point() {
                    let (x, y) = pt.value();
                    point.current = [x, y];
                }
            }
            Param::Popup(int) => {
                if let Some(ount) = input.as_int() {
                    let idx = (int.value() - 1).max(0) as usize;
                    if let Some(entry) = ount
                        .labels
                        .as_ref()
                        .and_then(|l| l.get(idx))
                        .map(|(_, v)| v)
                    {
                        ount.value.current = *entry;
                    }
                }
            }
            _ => {}
        }
    }

    for image_name in &frame_params.null_images {
        ctx.remove_texture(image_name);
    }

    // Populate audio bands (explicit #pragma input(audio_band, ...) + optional common name auto-bind)
    if let Some(audio) = audio {
        for (_name, band) in ctx.iter_audio_band_inputs_mut() {
            band.value.current = audio.band_value(band.kind);
        }

        if frame_params.auto_bind_audio && audio.content_hash != 0 {
            for (common_name, val) in [
                ("sub_bass", audio.bands.sub_bass),
                ("bass", audio.bands.bass),
                ("low_mid", audio.bands.low_mid),
                ("mid", audio.bands.mid),
                ("high_mid", audio.bands.high_mid),
                ("treble", audio.bands.treble),
                ("volume", audio.bands.volume),
                ("audio", audio.bands.volume),
                ("audio_level", audio.bands.volume),
            ] {
                if let Some(mut inp) = ctx.get_input_mut(common_name) {
                    if let Some(f) = inp.as_float() {
                        f.current = val;
                    }
                }
            }
        }
    }

    ctx.update_time(frame_params.time_secs);
    ctx.update_delta(frame_params.time_delta_secs);
    ctx.update_frame_rate(frame_params.frame_rate);
    ctx.update_frame_count(frame_params.frame_index);
    ctx.update_datetime(frame_params.date);

    Ok(())
}

pub fn upload_audio_textures(
    ctx: &mut RenderInstance,
    audio: &AudioFrame,
    auto_bind_audio: bool,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    let audio_targets: Vec<String> = ctx
        .compiled()
        .document
        .inputs
        .iter()
        .filter_map(|(name, ty)| {
            if ty.is_audio_texture() {
                Some(name.clone())
            } else if auto_bind_audio
                && audio.content_hash != 0
                && matches!(ty, InputType::Image(_))
                && matches!(
                    name.as_str(),
                    "audio_tex" | "audio_fft" | "iAudio" | "audio_texture"
                )
            {
                Some(name.clone())
            } else {
                None
            }
        })
        .collect();

    for name in audio_targets {
        ctx.load_texture(
            &name,
            TextureDesc {
                width: AUDIO_TEXTURE_WIDTH,
                height: AUDIO_TEXTURE_HEIGHT,
                stride: Some(AUDIO_TEXTURE_WIDTH * 4),
                data: &audio.texture_rgba8,
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
            device,
            queue,
        );
    }
}

fn checkout_checkbox(state: &PluginState, idx: ParamIdx) -> Option<bool> {
    let p = ParamDef::checkout(
        state.in_data,
        idx.idx(),
        state.in_data.current_time(),
        state.in_data.time_step(),
        state.in_data.time_scale().max(1),
        None,
    )
    .ok()?;
    if let Ok(Param::CheckBox(cb)) = p.as_param() {
        Some(cb.value())
    } else {
        None
    }
}

fn checkout_float(state: &PluginState, idx: ParamIdx) -> Option<f32> {
    let p = ParamDef::checkout(
        state.in_data,
        idx.idx(),
        state.in_data.current_time(),
        state.in_data.time_step(),
        state.in_data.time_scale().max(1),
        None,
    )
    .ok()?;
    if let Ok(Param::FloatSlider(fl)) = p.as_param() {
        Some(fl.value() as f32)
    } else {
        None
    }
}

fn current_date_vec4() -> [f32; 4] {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let secs_of_day = (secs % 86_400) as f32;

    // Howard Hinnant civil-from-days algorithm (UTC)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    [year as f32, (m - 1) as f32, d as f32, secs_of_day]
}
