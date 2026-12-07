use std::collections::HashMap;
use std::ffi::CStr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use tweak_shader_audio::file_decoder::AudioFileCache;
use tweak_shader_audio::{
    AUDIO_TEXTURE_HEIGHT, AUDIO_TEXTURE_WIDTH, AudioEngine, AudioFrame, DEFAULT_SAMPLE_RATE,
};
use tweak_shader_core::parsing::Document;
use tweak_shader_core::wgpu::{self, TextureFormat};
use tweak_shader_core::{CompiledShader, PipelineCache, RenderInstance, TextureDesc};

use crate::ofx_sys::*;
use crate::params::{
    self, AUX_CLIP_NAMES, DynSlotKind, MAX_INPUTS, P_AUDIO_FILE, P_AUDIO_GAIN, P_AUDIO_OFFSET,
    P_AUDIO_SMOOTHING, P_AUTO_BIND_AUDIO, P_IS_IMAGE_FILTER, P_MANUAL_TIME, P_USE_TIMELINE_TIME,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OfxPixelFormat {
    Byte,
    Short,
    Float,
}

impl OfxPixelFormat {
    pub fn from_ofx_str(s: &str) -> Self {
        if s == "OfxBitDepthFloat" {
            Self::Float
        } else if s == "OfxBitDepthShort" {
            Self::Short
        } else {
            Self::Byte
        }
    }

    pub fn to_wgpu(self) -> TextureFormat {
        match self {
            Self::Byte => TextureFormat::Rgba8Unorm,
            Self::Short => TextureFormat::Rgba16Float,
            Self::Float => TextureFormat::Rgba32Float,
        }
    }

    pub fn wgpu_bpp(self) -> u32 {
        match self {
            Self::Byte => 4,
            Self::Short => 8,
            Self::Float => 16,
        }
    }
}

pub struct OfxGpuGlobal {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline_cache: PipelineCache,
    pub audio_engine: AudioEngine,
    pub audio_files: AudioFileCache,
    pools: Mutex<HashMap<(u64, TextureFormat), Arc<WorkerPool>>>,
}

struct WorkerState {
    instance: RenderInstance,
    tex: Option<wgpu::Texture>,
    tex_view: Option<wgpu::TextureView>,
    staging: Option<wgpu::Buffer>,
    width: u32,
    height: u32,
    format: TextureFormat,
    aligned_row_bytes: u32,
    is_compute: bool,
    cpu_upload_scratch: Vec<u8>,
}

impl WorkerState {
    fn new(compiled: Arc<CompiledShader>, device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let is_compute = compiled.is_compute();
        let format = compiled.format;
        Self {
            instance: RenderInstance::from_compiled(compiled, device, queue),
            tex: None,
            tex_view: None,
            staging: None,
            width: 0,
            height: 0,
            format,
            aligned_row_bytes: 0,
            is_compute,
            cpu_upload_scratch: Vec::new(),
        }
    }

    fn ensure_target(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let bpp = self.format.block_copy_size(Some(wgpu::TextureAspect::All)).unwrap_or(4);
        let unaligned_row = width * bpp;
        let aligned_row = (unaligned_row + 255) & !255;

        if self.tex.is_none()
            || self.width != width
            || self.height != height
            || self.aligned_row_bytes != aligned_row
        {
            let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
            if self.is_compute {
                usage |= wgpu::TextureUsages::STORAGE_BINDING;
            }
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("TweakShaderOFX Render Target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("TweakShaderOFX Staging Readback"),
                size: (aligned_row as u64) * (height as u64),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.tex = Some(tex);
            self.tex_view = Some(view);
            self.staging = Some(staging);
            self.width = width;
            self.height = height;
            self.aligned_row_bytes = aligned_row;
        }
    }
}

struct WorkerPool {
    compiled: Arc<CompiledShader>,
    idle: Mutex<Vec<WorkerState>>,
}

impl WorkerPool {
    fn acquire(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> WorkerState {
        if let Some(w) = self.idle.lock().pop() {
            return w;
        }
        WorkerState::new(Arc::clone(&self.compiled), device, queue)
    }

    fn release(&self, w: WorkerState) {
        let mut guard = self.idle.lock();
        if guard.len() < 8 {
            guard.push(w);
        }
    }
}

static GPU_GLOBAL: OnceLock<Result<Arc<OfxGpuGlobal>, String>> = OnceLock::new();

pub fn get_gpu_global() -> Result<&'static Arc<OfxGpuGlobal>, String> {
    let res = GPU_GLOBAL.get_or_init(init_gpu_global);
    match res {
        Ok(g) => Ok(g),
        Err(e) => Err(e.clone()),
    }
}

fn init_gpu_global() -> Result<Arc<OfxGpuGlobal>, String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    #[cfg(target_os = "windows")]
    {
        desc.backends = wgpu::Backends::VULKAN;
    }
    #[cfg(target_os = "macos")]
    {
        desc.backends = wgpu::Backends::METAL;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("Failed requesting GPU adapter: {e:?}"))?;

    let info = adapter.get_info();
    log::info!(
        "Initialized OFX WebGPU adapter '{}' on backend {:?}",
        info.name,
        info.backend
    );

    let limits = adapter.limits();
    let mut req_limits = wgpu::Limits::default().using_resolution(limits.clone());
    req_limits.max_immediate_size = limits.max_immediate_size.min(256);
    req_limits.max_storage_textures_per_shader_stage =
        limits.max_storage_textures_per_shader_stage.min(4);
    req_limits.max_buffer_size = limits.max_buffer_size;
    req_limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size;
    req_limits.max_texture_dimension_2d = limits.max_texture_dimension_2d;

    let mut req_features = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    if adapter.features().contains(wgpu::Features::IMMEDIATES) {
        req_features |= wgpu::Features::IMMEDIATES;
    }

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("TweakShader - SF Edit OFX Device"),
        required_features: req_features,
        required_limits: req_limits,
        memory_hints: Default::default(),
        experimental_features: Default::default(),
        trace: Default::default(),
        default_queue: Default::default(),
    }))
    .map_err(|e| format!("Failed creating WebGPU device: {e}"))?;

    Ok(Arc::new(OfxGpuGlobal {
        device,
        queue,
        pipeline_cache: PipelineCache::new(),
        audio_engine: AudioEngine::new(),
        audio_files: AudioFileCache::new(),
        pools: Mutex::new(HashMap::new()),
    }))
}

impl OfxGpuGlobal {
    fn pool_for(&self, compiled: &Arc<CompiledShader>) -> Arc<WorkerPool> {
        let key = (compiled.id, compiled.format);
        let mut pools = self.pools.lock();
        if let Some(existing) = pools.get(&key) {
            return Arc::clone(existing);
        }
        let created = Arc::new(WorkerPool {
            compiled: Arc::clone(compiled),
            idle: Mutex::new(Vec::new()),
        });
        pools.insert(key, Arc::clone(&created));
        created
    }
}

struct ReleasedOfxImage {
    suites: OfxSuites,
    handle: OfxPropertySetHandle,
}

impl Drop for ReleasedOfxImage {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.suites.effect.clip_release_image)(self.handle);
            }
        }
    }
}

pub struct OfxImageView {
    pub data: *mut u8,
    pub width: u32,
    pub height: u32,
    pub row_bytes: isize,
    pub format: OfxPixelFormat,
    _guard: Option<ReleasedOfxImage>,
}

impl OfxImageView {
    #[cfg(test)]
    pub fn from_raw_test(
        data: *mut u8,
        width: u32,
        height: u32,
        row_bytes: isize,
        format: OfxPixelFormat,
    ) -> Self {
        Self {
            data,
            width,
            height,
            row_bytes,
            format,
            _guard: None,
        }
    }
}

static LAST_RENDER_LOG_SIG: AtomicU64 = AtomicU64::new(0);

fn log_render_path_once(
    shader_id: u64,
    width: u32,
    height: u32,
    fmt: OfxPixelFormat,
    row_bytes: isize,
) {
    let sig = shader_id
        ^ ((width as u64) << 16)
        ^ ((height as u64) << 32)
        ^ ((fmt as u64) << 48)
        ^ (row_bytes as u64).rotate_left(7);
    let prev = LAST_RENDER_LOG_SIG.swap(sig, Ordering::Relaxed);
    if prev != sig {
        log::info!(
            "Render path: OFX {width}x{height} {fmt:?} ({:?}, row_bytes={row_bytes}, shader_id={shader_id})",
            fmt.to_wgpu(),
        );
    }
}

pub fn fetch_clip_image(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    clip_name: &CStr,
    time: f64,
) -> Option<OfxImageView> {
    let mut clip: OfxImageClipHandle = std::ptr::null_mut();
    let mut clip_props: OfxPropertySetHandle = std::ptr::null_mut();
    let st = unsafe {
        (suites.effect.clip_get_handle)(effect, clip_name.as_ptr(), &mut clip, &mut clip_props)
    };
    if st != kOfxStatOK || clip.is_null() {
        return None;
    }

    if clip_name != kOfxImageEffectOutputClipName {
        let connected = suites
            .prop_get_int(clip_props, kOfxImageClipPropConnected, 0)
            .unwrap_or(0);
        if connected == 0 {
            return None;
        }
    }

    let mut img_handle: OfxPropertySetHandle = std::ptr::null_mut();
    let img_st = unsafe {
        (suites.effect.clip_get_image)(clip, time, std::ptr::null(), &mut img_handle)
    };
    if img_st != kOfxStatOK || img_handle.is_null() {
        return None;
    }

    let guard = ReleasedOfxImage {
        suites: *suites,
        handle: img_handle,
    };

    let data = suites.prop_get_pointer(img_handle, kOfxImagePropData, 0)? as *mut u8;
    if data.is_null() {
        return None;
    }
    let bounds = suites.prop_get_int4(img_handle, kOfxImagePropBounds)?;
    let width = (bounds[2] - bounds[0]).max(0) as u32;
    let height = (bounds[3] - bounds[1]).max(0) as u32;
    if width == 0 || height == 0 {
        return None;
    }
    let row_bytes = suites.prop_get_int(img_handle, kOfxImagePropRowBytes, 0)? as isize;
    let depth_str = suites
        .prop_get_str(img_handle, kOfxImageEffectPropPixelDepth, 0)
        .or_else(|| suites.prop_get_str(clip_props, kOfxImageEffectPropPixelDepth, 0))
        .unwrap_or_else(|| "OfxBitDepthFloat".to_owned());

    Some(OfxImageView {
        data,
        width,
        height,
        row_bytes,
        format: OfxPixelFormat::from_ofx_str(&depth_str),
        _guard: Some(guard),
    })
}

pub fn passthrough_source(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    time: f64,
) -> Result<(), OfxStatus> {
    let Some(out) = fetch_clip_image(suites, effect, kOfxImageEffectOutputClipName, time) else {
        return Err(kOfxStatFailed);
    };
    let Some(src) = fetch_clip_image(suites, effect, kOfxImageEffectSimpleSourceClipName, time)
    else {
        return Ok(());
    };
    let copy_w = src.width.min(out.width) as usize;
    let copy_h = src.height.min(out.height) as usize;
    if src.format == out.format {
        let row_cp_bytes = copy_w * (out.format.wgpu_bpp() as usize);
        unsafe {
            for y in 0..copy_h {
                let s = src.data.offset((y as isize) * src.row_bytes);
                let d = out.data.offset((y as isize) * out.row_bytes);
                std::ptr::copy_nonoverlapping(s, d, row_cp_bytes);
            }
        }
    }
    Ok(())
}

pub fn render_frame(
    suites: &OfxSuites,
    effect: OfxImageEffectHandle,
    param_set: OfxParamSetHandle,
    compiled: &mut Arc<CompiledShader>,
    shader_src: &str,
    time: f64,
    frame_rate: f64,
) -> Result<(), String> {
    let global = get_gpu_global()?;

    let Some(out_img) = fetch_clip_image(suites, effect, kOfxImageEffectOutputClipName, time)
    else {
        return Err("Failed acquiring OFX Output image".to_owned());
    };

    let width = out_img.width;
    let height = out_img.height;
    let target_fmt = out_img.format.to_wgpu();

    // Ensure shader is compiled for Output clip's pixel format
    if compiled.format != target_fmt {
        *compiled = global
            .pipeline_cache
            .get_or_compile(shader_src, target_fmt, None, &global.device)
            .map_err(|e| format!("Recompile for {target_fmt:?} failed: {e}"))?;
    }
    let compiled_ref = Arc::clone(compiled);
    log_render_path_once(
        compiled_ref.id,
        width,
        height,
        out_img.format,
        out_img.row_bytes,
    );

    let use_timeline = suites
        .get_param_handle(param_set, P_USE_TIMELINE_TIME)
        .and_then(|(h, _)| suites.param_get_bool(h, time))
        .unwrap_or(true);
    let time_secs = if use_timeline {
        let fps = frame_rate.max(1.0);
        time / fps
    } else {
        suites
            .get_param_handle(param_set, P_MANUAL_TIME)
            .and_then(|(h, _)| suites.param_get_double(h, time))
            .unwrap_or(0.0)
    };

    let is_image_filter = suites
        .get_param_handle(param_set, P_IS_IMAGE_FILTER)
        .and_then(|(h, _)| suites.param_get_bool(h, time))
        .unwrap_or(true);

    // Optional audio file decoding at time_secs + offset
    let audio_frame = evaluate_ofx_audio(global, suites, param_set, time, time_secs);

    // Determine image bindings (skipping hidden aux inputs via show_if!)
    let mut clip_layers: Vec<(String, OfxImageView)> = Vec::new();
    let mut null_images: Vec<String> = Vec::new();
    let mut first_image = true;
    let mut aux_idx = 0usize;

    for (name, input) in compiled.document.inputs.iter() {
        if !input.is_user_image_input() {
            continue;
        }
        if first_image && is_image_filter {
            first_image = false;
            if let Some(img) =
                fetch_clip_image(suites, effect, kOfxImageEffectSimpleSourceClipName, time)
            {
                clip_layers.push((name.clone(), img));
            } else {
                null_images.push(name.clone());
            }
            continue;
        }

        let clip_name_opt = AUX_CLIP_NAMES.get(aux_idx).copied();
        aux_idx += 1;

        if !params::is_input_visible(suites, param_set, &compiled.document, name, time) {
            null_images.push(name.clone());
            continue;
        }

        if let Some(clip_name) = clip_name_opt {
            if let Some(img) = fetch_clip_image(suites, effect, clip_name, time) {
                clip_layers.push((name.clone(), img));
            } else {
                null_images.push(name.clone());
            }
        } else {
            null_images.push(name.clone());
        }
    }

    let pool = global.pool_for(&compiled_ref);
    let mut worker = pool.acquire(&global.device, &global.queue);

    // Sync uniforms
    sync_worker_uniforms(
        &mut worker.instance,
        suites,
        param_set,
        &compiled.document,
        time,
        time_secs as f32,
        frame_rate as f32,
        width,
        height,
        audio_frame.as_deref(),
        &null_images,
        &global.device,
        &global.queue,
    );

    // Upload image clip inputs with bottom-up <-> top-down Y-flip
    for (name, img) in &clip_layers {
        let mut scratch = std::mem::take(&mut worker.cpu_upload_scratch);
        unsafe {
            upload_ofx_image_yflipped(
                img,
                target_fmt,
                &mut scratch,
            );
        }
        worker.instance.load_texture(
            name,
            TextureDesc {
                width: img.width,
                height: img.height,
                stride: None,
                data: &scratch,
                format: target_fmt,
            },
            &global.device,
            &global.queue,
        );
        worker.cpu_upload_scratch = scratch;
    }

    worker.ensure_target(&global.device, width, height);
    let view = worker.tex_view.as_ref().unwrap().clone();
    let tex = worker.tex.as_ref().unwrap();
    let staging = worker.staging.as_ref().unwrap();
    let aligned_row = worker.aligned_row_bytes;

    let mut enc = global
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("TweakShaderOFX Render Encoder"),
        });
    worker
        .instance
        .encode_render(&global.queue, &global.device, &mut enc, view, width, height);
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(aligned_row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    global.queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| {
        if let Err(e) = r {
            log::error!("OFX staging map failed: {e:?}");
        }
    });
    let _ = global.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    {
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Failed mapping staging buffer: {e:?}"))?;
        unsafe {
            readback_to_ofx_yflipped(
                &mapped,
                aligned_row as usize,
                &out_img,
            );
        }
    }
    staging.unmap();
    pool.release(worker);

    Ok(())
}

fn evaluate_ofx_audio(
    global: &OfxGpuGlobal,
    suites: &OfxSuites,
    param_set: OfxParamSetHandle,
    time: f64,
    time_secs: f64,
) -> Option<Arc<AudioFrame>> {
    let audio_path_str = suites
        .get_param_handle(param_set, P_AUDIO_FILE)
        .and_then(|(h, _)| suites.param_get_string(h, time))?;
    let trimmed = audio_path_str.trim();
    if trimmed.is_empty() {
        return Some(Arc::new(AudioFrame::silent(DEFAULT_SAMPLE_RATE)));
    }
    let offset = suites
        .get_param_handle(param_set, P_AUDIO_OFFSET)
        .and_then(|(h, _)| suites.param_get_double(h, time))
        .unwrap_or(0.0);
    let gain = suites
        .get_param_handle(param_set, P_AUDIO_GAIN)
        .and_then(|(h, _)| suites.param_get_double(h, time))
        .unwrap_or(1.0) as f32;
    let smoothing = suites
        .get_param_handle(param_set, P_AUDIO_SMOOTHING)
        .and_then(|(h, _)| suites.param_get_double(h, time))
        .unwrap_or(0.5) as f32;

    match global.audio_files.analyze_at_time(
        &global.audio_engine,
        Path::new(trimmed),
        time_secs + offset,
        gain,
        smoothing,
    ) {
        Ok(frame) => Some(Arc::new(frame)),
        Err(e) => {
            log::warn!("OFX audio decode failed: {e}");
            Some(Arc::new(AudioFrame::silent(DEFAULT_SAMPLE_RATE)))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_worker_uniforms(
    ctx: &mut RenderInstance,
    suites: &OfxSuites,
    param_set: OfxParamSetHandle,
    doc: &Document,
    time: f64,
    time_secs: f32,
    frame_rate: f32,
    width: u32,
    height: u32,
    audio: Option<&AudioFrame>,
    null_images: &[String],
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    ctx.update_resolution([width as f32, height as f32]);
    ctx.update_time(time_secs);
    ctx.update_frame_rate(frame_rate.max(1.0));

    let auto_bind_audio = suites
        .get_param_handle(param_set, P_AUTO_BIND_AUDIO)
        .and_then(|(h, _)| suites.param_get_bool(h, time))
        .unwrap_or(true);

    if let Some(af) = audio {
        for (_, band) in ctx.iter_audio_band_inputs_mut() {
            band.value.current = af.band_value(band.kind);
        }
        // Upload 512x2 RGBA8 audio spectrum + waveform texture
        let audio_tex_names: Vec<String> = doc
            .inputs
            .iter()
            .filter_map(|(name, inp)| match inp {
                tweak_shader_core::InputType::AudioTexture(_) => Some(name.clone()),
                _ => None,
            })
            .collect();
        for tex_name in audio_tex_names {
            ctx.load_texture(
                &tex_name,
                TextureDesc {
                    width: AUDIO_TEXTURE_WIDTH,
                    height: AUDIO_TEXTURE_HEIGHT,
                    stride: Some(AUDIO_TEXTURE_WIDTH * 4),
                    data: &af.texture_rgba8,
                    format: TextureFormat::Rgba8Unorm,
                },
                device,
                queue,
            );
        }
        if auto_bind_audio {
            for candidate in ["iChannel0", "iChannel1"] {
                if doc.inputs.get(candidate).is_some_and(|i| i.is_user_image_input()) {
                    // Only fallback-drive if unassigned
                    if null_images.iter().any(|n| n == candidate) {
                        ctx.load_texture(
                            candidate,
                            TextureDesc {
                                width: AUDIO_TEXTURE_WIDTH,
                                height: AUDIO_TEXTURE_HEIGHT,
                                stride: Some(AUDIO_TEXTURE_WIDTH * 4),
                                data: &af.texture_rgba8,
                                format: TextureFormat::Rgba8Unorm,
                            },
                            device,
                            queue,
                        );
                    }
                }
            }
        }
    }

    for (i, (name, input_ty)) in doc.inputs.iter().enumerate().take(MAX_INPUTS) {
        let Some(kind) = DynSlotKind::from_input(input_ty) else {
            continue;
        };
        let Some((param, _)) = suites.get_param_handle(param_set, kind.param_name(i)) else {
            continue;
        };
        let Some(mut mut_in) = ctx.get_input_mut(name) else {
            continue;
        };

        match input_ty {
            tweak_shader_core::InputType::Float(_) => {
                if let (Some(v), Some(f)) = (suites.param_get_double(param, time), mut_in.as_float())
                {
                    f.current = v as f32;
                }
            }
            tweak_shader_core::InputType::Int(_, None) => {
                if let (Some(v), Some(iv)) = (suites.param_get_int(param, time), mut_in.as_int()) {
                    iv.value.current = v;
                }
            }
            tweak_shader_core::InputType::Int(_, Some(labels)) => {
                if let (Some(idx), Some(iv)) = (suites.param_get_int(param, time), mut_in.as_int())
                {
                    if let Some((_, val)) = labels.get(idx.max(0) as usize) {
                        iv.value.current = *val;
                    }
                }
            }
            tweak_shader_core::InputType::Point(_) => {
                if let (Some([x, y]), Some(pt)) =
                    (suites.param_get_double2(param, time), mut_in.as_point())
                {
                    pt.current = [x as f32, y as f32];
                }
            }
            tweak_shader_core::InputType::Bool(_) => {
                if let (Some(b), Some(bl)) = (suites.param_get_bool(param, time), mut_in.as_bool()) {
                    bl.current = if b {
                        tweak_shader_core::ShaderBool::True
                    } else {
                        tweak_shader_core::ShaderBool::False
                    };
                }
            }
            tweak_shader_core::InputType::Color(_) => {
                if let (Some(rgba), Some(c)) =
                    (suites.param_get_rgba(param, time), mut_in.as_color())
                {
                    c.current = [
                        rgba[0] as f32,
                        rgba[1] as f32,
                        rgba[2] as f32,
                        rgba[3] as f32,
                    ];
                }
            }
            _ => {}
        }
    }

    for img_name in null_images {
        if !(auto_bind_audio && audio.is_some() && (img_name == "iChannel0" || img_name == "iChannel1"))
        {
            ctx.remove_texture(img_name);
        }
    }
}

/// Converts OFX image (bottom-up scanlines, `OfxPixelFormat`) into tightly-packed top-down `target_fmt` bytes.
pub unsafe fn upload_ofx_image_yflipped(
    src: &OfxImageView,
    target_fmt: TextureFormat,
    dst: &mut Vec<u8>,
) {
    let w = src.width as usize;
    let h = src.height as usize;
    let dst_bpp = match target_fmt {
        TextureFormat::Rgba8Unorm => 4,
        TextureFormat::Rgba16Float => 8,
        TextureFormat::Rgba32Float => 16,
        _ => 4,
    };
    let dst_row_bytes = w * dst_bpp;
    dst.resize(dst_row_bytes * h, 0);

    for dst_y in 0..h {
        let src_y = h - 1 - dst_y;
        let src_row_ptr = unsafe { src.data.offset((src_y as isize) * src.row_bytes) };
        let dst_row = &mut dst[dst_y * dst_row_bytes..(dst_y + 1) * dst_row_bytes];

        convert_row_to_wgpu(src_row_ptr, src.format, dst_row, target_fmt, w);
    }
}

/// Writes tightly-aligned `wgpu` top-down staging bytes back into OFX output (bottom-up scanlines).
pub unsafe fn readback_to_ofx_yflipped(
    mapped: &[u8],
    mapped_stride: usize,
    dst: &OfxImageView,
) {
    let w = dst.width as usize;
    let h = dst.height as usize;
    let src_fmt = dst.format.to_wgpu();

    for src_y in 0..h {
        let dst_y = h - 1 - src_y;
        let src_row = &mapped[src_y * mapped_stride..src_y * mapped_stride + w * dst.format.wgpu_bpp() as usize];
        let dst_row_ptr = unsafe { dst.data.offset((dst_y as isize) * dst.row_bytes) };
        convert_row_from_wgpu(src_row, src_fmt, dst_row_ptr, dst.format, w);
    }
}

fn convert_row_to_wgpu(
    src_ptr: *const u8,
    src_fmt: OfxPixelFormat,
    dst: &mut [u8],
    dst_fmt: TextureFormat,
    width: usize,
) {
    match (src_fmt, dst_fmt) {
        (OfxPixelFormat::Byte, TextureFormat::Rgba8Unorm) => unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), width * 4);
        },
        (OfxPixelFormat::Float, TextureFormat::Rgba32Float) => unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), width * 16);
        },
        (OfxPixelFormat::Short, TextureFormat::Rgba16Float) => {
            let src_u16 = unsafe { std::slice::from_raw_parts(src_ptr as *const u16, width * 4) };
            let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst);
            for (s, d) in src_u16.iter().zip(dst_u16.iter_mut()) {
                *d = f32_to_f16_bits((*s as f32) / 65535.0);
            }
        }
        (OfxPixelFormat::Byte, TextureFormat::Rgba32Float) => {
            let src_u8 = unsafe { std::slice::from_raw_parts(src_ptr, width * 4) };
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst);
            for (s, d) in src_u8.iter().zip(dst_f32.iter_mut()) {
                *d = (*s as f32) / 255.0;
            }
        }
        (OfxPixelFormat::Byte, TextureFormat::Rgba16Float) => {
            let src_u8 = unsafe { std::slice::from_raw_parts(src_ptr, width * 4) };
            let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst);
            for (s, d) in src_u8.iter().zip(dst_u16.iter_mut()) {
                *d = f32_to_f16_bits((*s as f32) / 255.0);
            }
        }
        (OfxPixelFormat::Short, TextureFormat::Rgba32Float) => {
            let src_u16 = unsafe { std::slice::from_raw_parts(src_ptr as *const u16, width * 4) };
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst);
            for (s, d) in src_u16.iter().zip(dst_f32.iter_mut()) {
                *d = (*s as f32) / 65535.0;
            }
        }
        (OfxPixelFormat::Short, TextureFormat::Rgba8Unorm) => {
            let src_u16 = unsafe { std::slice::from_raw_parts(src_ptr as *const u16, width * 4) };
            for (s, d) in src_u16.iter().zip(dst.iter_mut()) {
                *d = (*s >> 8) as u8;
            }
        }
        (OfxPixelFormat::Float, TextureFormat::Rgba8Unorm) => {
            let src_f32 = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, width * 4) };
            for (s, d) in src_f32.iter().zip(dst.iter_mut()) {
                *d = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        (OfxPixelFormat::Float, TextureFormat::Rgba16Float) => {
            let src_f32 = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, width * 4) };
            let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst);
            for (s, d) in src_f32.iter().zip(dst_u16.iter_mut()) {
                *d = f32_to_f16_bits(*s);
            }
        }
        _ => {}
    }
}

fn convert_row_from_wgpu(
    src: &[u8],
    src_fmt: TextureFormat,
    dst_ptr: *mut u8,
    dst_fmt: OfxPixelFormat,
    width: usize,
) {
    match (src_fmt, dst_fmt) {
        (TextureFormat::Rgba8Unorm, OfxPixelFormat::Byte) => unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, width * 4);
        },
        (TextureFormat::Rgba32Float, OfxPixelFormat::Float) => unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, width * 16);
        },
        (TextureFormat::Rgba16Float, OfxPixelFormat::Short) => {
            let src_u16: &[u16] = bytemuck::cast_slice(src);
            let dst_u16 = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u16, width * 4) };
            for (s, d) in src_u16.iter().zip(dst_u16.iter_mut()) {
                let v = f16_bits_to_f32(*s).clamp(0.0, 1.0);
                *d = (v * 65535.0 + 0.5) as u16;
            }
        }
        _ => {}
    }
}

#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x7f_ffff) as u32;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - exp);
        return sign | (m as u16);
    } else if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}
