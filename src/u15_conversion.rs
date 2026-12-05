use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use tweak_shader_core::wgpu::{self, Device, Queue};

/// Shared immutable compute pipelines for 16-bpc (AE u15) <-> fp16 + ARGB <-> RGBA conversion.
#[derive(Debug)]
pub struct U16ConversionPipelines {
    pub u15_to_fp16_pipeline: wgpu::ComputePipeline,
    pub u15_to_fp16_layout: wgpu::BindGroupLayout,
    pub fp16_to_u15_pipeline: wgpu::ComputePipeline,
    pub fp16_to_u15_layout: wgpu::BindGroupLayout,
}

impl U16ConversionPipelines {
    pub fn new(device: &Device) -> Self {
        let u15_to_fp16_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("u15_to_fp16 layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let fp16_to_u15_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("fp16_to_u15 layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let u15_to_fp16_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("u15_to_fp16 shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "./resources/u15_to_fp16.wgsl"
            ))),
        });
        let fp16_to_u15_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fp16_to_u15 shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "./resources/fp16_to_u15.wgsl"
            ))),
        });

        let u15_to_fp16_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("u15_to_fp16 pl"),
            bind_group_layouts: &[Some(&u15_to_fp16_layout)],
            immediate_size: 0,
        });
        let fp16_to_u15_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fp16_to_u15 pl"),
            bind_group_layouts: &[Some(&fp16_to_u15_layout)],
            immediate_size: 0,
        });

        let u15_to_fp16_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("u15_to_fp16 pipeline"),
                layout: Some(&u15_to_fp16_pl),
                module: &u15_to_fp16_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let fp16_to_u15_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("fp16_to_u15 pipeline"),
                layout: Some(&fp16_to_u15_pl),
                module: &fp16_to_u15_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        Self {
            u15_to_fp16_pipeline,
            u15_to_fp16_layout,
            fp16_to_u15_pipeline,
            fp16_to_u15_layout,
        }
    }
}

#[derive(Debug)]
struct CachedInputTextures {
    raw_u15: wgpu::Texture,
    raw_u15_view: wgpu::TextureView,
    fp16: wgpu::Texture,
    fp16_view: wgpu::TextureView,
}

/// Per-worker pooled textures for single-submit 16-bpc input/output conversion.
#[derive(Debug)]
pub struct U16ConversionWorker {
    pipelines: Arc<U16ConversionPipelines>,
    inputs: HashMap<String, CachedInputTextures>,
}

impl U16ConversionWorker {
    pub fn new(pipelines: Arc<U16ConversionPipelines>) -> Self {
        Self {
            pipelines,
            inputs: HashMap::new(),
        }
    }

    /// Uploads a raw AE 16-bpc ARGB layer and encodes its GPU conversion to `Rgba16Float`
    /// into `encoder` without submitting.
    pub fn upload_and_encode_input(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut wgpu::CommandEncoder,
        name: &str,
        width: u32,
        height: u32,
        stride: u32,
        data: &[u8],
    ) -> &wgpu::Texture {
        let needs_alloc = !self
            .inputs
            .get(name)
            .is_some_and(|e| e.raw_u15.width() == width && e.raw_u15.height() == height);

        if needs_alloc {
            let raw_u15 = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ae_u15_input"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Uint,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let raw_u15_view = raw_u15.create_view(&Default::default());

            let fp16 = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ae_fp16_input"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let fp16_view = fp16.create_view(&Default::default());

            self.inputs.insert(
                name.to_owned(),
                CachedInputTextures {
                    raw_u15,
                    raw_u15_view,
                    fp16,
                    fp16_view,
                },
            );
        }

        let entry = self.inputs.get(name).unwrap();
        queue.write_texture(
            entry.raw_u15.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.u15_to_fp16_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&entry.raw_u15_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&entry.fp16_view),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("u15_to_fp16"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.u15_to_fp16_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);

        &self.inputs.get(name).unwrap().fp16
    }

    pub fn get_fp16_input(&self, name: &str) -> Option<&wgpu::Texture> {
        self.inputs.get(name).map(|e| &e.fp16)
    }

    /// Encodes `Rgba16Float` RGBA -> `Rgba16Uint` ARGB u15 conversion into `encoder` without submitting.
    pub fn encode_output(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        fp16_view: &wgpu::TextureView,
        u15_view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.fp16_to_u15_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(fp16_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(u15_view),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fp16_to_u15"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.fp16_to_u15_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
    }
}
