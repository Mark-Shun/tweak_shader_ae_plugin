use crate::swizzle;
use crate::u15_conversion::{U16ConversionPipelines, U16ConversionWorker};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use tweak_shader_core::{CompiledShader, RenderInstance, wgpu};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadbackFormat {
    U8,
    U16,
    F32,
}

impl ReadbackFormat {
    pub fn shader_texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::U8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::U16 => wgpu::TextureFormat::Rgba16Float,
            Self::F32 => wgpu::TextureFormat::Rgba32Float,
        }
    }

    pub fn readback_bpp(self) -> u32 {
        match self {
            Self::U8 => 4,
            Self::U16 => 8,
            Self::F32 => 16,
        }
    }
}

#[derive(Debug)]
pub struct ReadbackSlot {
    render_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    u16_out_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    staging_buf: Option<wgpu::Buffer>,
    pub upload_scratch: Vec<u8>,
    width: u32,
    height: u32,
    format: Option<ReadbackFormat>,
    aligned_stride: u32,
    is_compute: bool,
    pub allocation_count: u64,
}

impl Default for ReadbackSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadbackSlot {
    pub fn new() -> Self {
        Self {
            render_tex: None,
            u16_out_tex: None,
            staging_buf: None,
            upload_scratch: Vec::new(),
            width: 0,
            height: 0,
            format: None,
            aligned_stride: 0,
            is_compute: false,
            allocation_count: 0,
        }
    }

    /// Ensures the GPU render target, optional u15 output texture, and 256-byte-aligned staging buffer
    /// match `(width, height, format, is_compute)`. Never reallocates if parameters match.
    pub fn ensure_allocated(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: ReadbackFormat,
        is_compute: bool,
    ) {
        let bpp = format.readback_bpp();
        let aligned_stride = (width * bpp + 255) & !255;

        if self.render_tex.is_some()
            && self.width == width
            && self.height == height
            && self.format == Some(format)
            && self.aligned_stride == aligned_stride
            && self.is_compute == is_compute
        {
            return;
        }

        let shader_fmt = format.shader_texture_format();
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING;
        if is_compute {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }

        let render_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("TweakShaderSFEdit Render Target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: shader_fmt,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let render_view = render_tex.create_view(&Default::default());
        self.render_tex = Some((render_tex, render_view));

        if format == ReadbackFormat::U16 {
            let u16_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("TweakShaderSFEdit U15 Out"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let u16_view = u16_tex.create_view(&Default::default());
            self.u16_out_tex = Some((u16_tex, u16_view));
        } else {
            self.u16_out_tex = None;
        }

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TweakShaderSFEdit Readback Staging"),
            size: aligned_stride as u64 * height as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.staging_buf = Some(staging_buf);

        self.width = width;
        self.height = height;
        self.format = Some(format);
        self.aligned_stride = aligned_stride;
        self.is_compute = is_compute;
        self.allocation_count += 1;
    }

    pub fn render_view(&self) -> &wgpu::TextureView {
        &self.render_tex.as_ref().unwrap().1
    }

    pub fn u16_views(&self) -> Option<(&wgpu::TextureView, &wgpu::TextureView)> {
        let render_view = &self.render_tex.as_ref()?.1;
        let u16_view = &self.u16_out_tex.as_ref()?.1;
        Some((render_view, u16_view))
    }

    pub fn encode_copy_to_staging(&self, encoder: &mut wgpu::CommandEncoder) {
        let src_tex = if let Some((ref u16_tex, _)) = self.u16_out_tex {
            u16_tex
        } else {
            &self.render_tex.as_ref().unwrap().0
        };
        let staging = self.staging_buf.as_ref().unwrap();

        encoder.copy_texture_to_buffer(
            src_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.aligned_stride),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Maps the staging buffer and writes swizzled pixels directly into AE's output buffer
    /// in a single linear pass.
    pub fn readback_to_ae_slice(
        &self,
        device: &wgpu::Device,
        dst: &mut [u8],
        dst_stride: usize,
    ) -> Result<(), String> {
        let staging = self.staging_buf.as_ref().unwrap();
        let format = self.format.unwrap();
        let width = self.width as usize;
        let height = self.height as usize;
        let src_stride = self.aligned_stride as usize;

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| format!("GPU map channel error: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;

        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("GPU mapped range failed: {e}"))?;
            match format {
                ReadbackFormat::U8 => {
                    swizzle::rgba8_to_argb8(&mapped, src_stride, dst, dst_stride, width, height);
                }
                ReadbackFormat::U16 => {
                    swizzle::copy_rows(&mapped, src_stride, dst, dst_stride, width * 8, height);
                }
                ReadbackFormat::F32 => {
                    swizzle::rgba32f_to_argb32f(&mapped, src_stride, dst, dst_stride, width, height);
                }
            }
        }
        staging.unmap();
        Ok(())
    }
}

#[derive(Debug)]
pub struct RenderWorker {
    pub instance: RenderInstance,
    pub readback: ReadbackSlot,
    pub u16_conv: Option<U16ConversionWorker>,
}

impl RenderWorker {
    fn new(
        compiled: Arc<CompiledShader>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        u16_pipelines: Option<Arc<U16ConversionPipelines>>,
    ) -> Self {
        let instance = RenderInstance::from_compiled(compiled, device, queue);
        let u16_conv = u16_pipelines.map(U16ConversionWorker::new);
        Self {
            instance,
            readback: ReadbackSlot::new(),
            u16_conv,
        }
    }
}

#[derive(Debug)]
enum PoolMode {
    Stateful(Mutex<RenderWorker>),
    Stateless(Mutex<Vec<RenderWorker>>),
}

#[derive(Debug)]
pub struct ShaderWorkerPool {
    compiled: Arc<CompiledShader>,
    u16_pipelines: Option<Arc<U16ConversionPipelines>>,
    mode: PoolMode,
}

impl ShaderWorkerPool {
    pub fn new(
        compiled: Arc<CompiledShader>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        u16_pipelines: Option<Arc<U16ConversionPipelines>>,
    ) -> Self {
        let mode = if compiled.is_stateful() {
            PoolMode::Stateful(Mutex::new(RenderWorker::new(
                Arc::clone(&compiled),
                device,
                queue,
                u16_pipelines.clone(),
            )))
        } else {
            PoolMode::Stateless(Mutex::new(Vec::new()))
        };
        Self {
            compiled,
            u16_pipelines,
            mode,
        }
    }

    pub fn with_worker<R>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        f: impl FnOnce(&mut RenderWorker) -> R,
    ) -> R {
        match &self.mode {
            PoolMode::Stateful(mutex) => {
                let mut guard = mutex.lock();
                f(&mut guard)
            }
            PoolMode::Stateless(vec_mutex) => {
                let mut worker = {
                    let mut guard = vec_mutex.lock();
                    guard.pop()
                }
                .unwrap_or_else(|| {
                    RenderWorker::new(
                        Arc::clone(&self.compiled),
                        device,
                        queue,
                        self.u16_pipelines.clone(),
                    )
                });

                let res = f(&mut worker);

                let mut guard = vec_mutex.lock();
                if guard.len() < 8 {
                    guard.push(worker);
                }
                res
            }
        }
    }
}

/// Global registry of per-shader worker pools indexed by `CompiledShader::id`.
#[derive(Debug, Default)]
pub struct WorkerPoolRegistry {
    pools: Mutex<HashMap<u64, Arc<ShaderWorkerPool>>>,
}

impl WorkerPoolRegistry {
    const MAX_POOLS: usize = 32;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_create(
        &self,
        compiled: &Arc<CompiledShader>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        u16_pipelines: Option<Arc<U16ConversionPipelines>>,
    ) -> Arc<ShaderWorkerPool> {
        let mut guard = self.pools.lock();
        if let Some(pool) = guard.get(&compiled.id) {
            return Arc::clone(pool);
        }
        if guard.len() >= Self::MAX_POOLS {
            guard.clear();
        }
        let pool = Arc::new(ShaderWorkerPool::new(
            Arc::clone(compiled),
            device,
            queue,
            u16_pipelines,
        ));
        guard.insert(compiled.id, Arc::clone(&pool));
        pool
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tweak_shader_core::PipelineCache;

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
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
        .ok()?;
        let limits = adapter.limits();
        let mut req_limits = wgpu::Limits::default().using_resolution(limits.clone());
        req_limits.max_immediate_size = limits.max_immediate_size.min(256);
        req_limits.max_buffer_size = limits.max_buffer_size;
        req_limits.max_texture_dimension_2d = limits.max_texture_dimension_2d;
        let mut req_features = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        if adapter.features().contains(wgpu::Features::IMMEDIATES) {
            req_features |= wgpu::Features::IMMEDIATES;
        }
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: req_features,
            required_limits: req_limits,
            memory_hints: Default::default(),
            experimental_features: Default::default(),
            trace: Default::default(),
            default_queue: Default::default(),
        }))
        .ok()
    }

    #[test]
    fn non_256_aligned_resolutions_never_reallocate_across_frames() {
        let Some((device, queue)) = test_device() else {
            return;
        };

        let src = r#"
#pragma utility_block(ShaderInputs)
layout(push_constant) uniform ShaderInputs {
    float time;
    float time_delta;
    float frame_rate;
    uint frame_index;
    vec4 mouse;
    vec4 date;
    vec3 resolution;
    uint pass_index;
};
layout(location = 0) out vec4 out_color;
void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    out_color = vec4(uv.x, uv.y, 0.5, 1.0);
}
"#;
        let cache = PipelineCache::new();
        let u16_pipes = Arc::new(U16ConversionPipelines::new(&device));

        for (fmt, width, height) in [
            (ReadbackFormat::U8, 1080u32, 1920u32),
            (ReadbackFormat::U16, 960u32, 540u32),
            (ReadbackFormat::F32, 640u32, 360u32),
        ] {
            let compiled = cache
                .get_or_compile(src, fmt.shader_texture_format(), None, &device)
                .unwrap();
            let mut inst = RenderInstance::from_compiled(Arc::clone(&compiled), &device, &queue);
            let mut slot = ReadbackSlot::new();
            let u16_worker = if fmt == ReadbackFormat::U16 {
                Some(U16ConversionWorker::new(Arc::clone(&u16_pipes)))
            } else {
                None
            };

            let row_bytes = (width * fmt.readback_bpp()) as usize;
            let mut out_buf = vec![0u8; row_bytes * height as usize];

            for frame in 0..5 {
                slot.ensure_allocated(&device, width, height, fmt, false);
                assert_eq!(
                    slot.allocation_count, 1,
                    "reallocated on frame {frame} for {fmt:?} {width}x{height}"
                );

                inst.update_resolution([width as f32, height as f32]);
                inst.update_time(frame as f32 * 0.016);

                let mut enc = device.create_command_encoder(&Default::default());
                inst.encode_render(
                    &queue,
                    &device,
                    &mut enc,
                    slot.render_view().clone(),
                    width,
                    height,
                );
                if let (Some(conv), Some((fp_view, u15_view))) = (&u16_worker, slot.u16_views()) {
                    conv.encode_output(&device, &mut enc, fp_view, u15_view, width, height);
                }
                slot.encode_copy_to_staging(&mut enc);
                queue.submit([enc.finish()]);

                slot.readback_to_ae_slice(&device, &mut out_buf, row_bytes)
                    .unwrap();
            }

            if fmt == ReadbackFormat::U16 {
                // Verify pixel [0..8] is ARGB u15 with A ~= 32768
                let a = u16::from_ne_bytes([out_buf[0], out_buf[1]]);
                assert_eq!(a, 32768, "expected AE u15 alpha == 32768");
            } else if fmt == ReadbackFormat::U8 {
                assert_eq!(out_buf[0], 255, "expected AE 8-bpc alpha == 255");
            }
        }
    }
}
