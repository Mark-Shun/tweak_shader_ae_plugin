use crate::input_type::{AudioBandInput, InputType, MutInput};
use crate::naga_bridge::{
    build_immediate_template, build_set_templates, validate_document_against_templates,
    work_groups_from_naga,
};
use crate::parsing::{Document, RenderPass, ShaderLanguage, detect_language, parse_document, strip_pragmas};
use crate::uniforms::{ImmediateTemplate, SetTemplate, TextureDesc, Uniforms};
use crate::{Error, ErrorLocation, ShaderError};
use parking_lot::RwLock;
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::naga::{self, ShaderStage, front::glsl};
use wgpu::{BindGroupLayout, TextureFormat};

static NEXT_SHADER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub(crate) enum CompiledPipeline {
    Compute {
        compute_pipeline: wgpu::ComputePipeline,
        workgroups: [u32; 3],
    },
    Pixel {
        pipeline: wgpu::RenderPipeline,
        pass_pipeline: Option<wgpu::RenderPipeline>,
    },
}

/// Immutable, thread-safe compiled shader + pipeline state shared via `Arc` across MFR workers.
#[derive(Debug)]
pub struct CompiledShader {
    pub id: u64,
    pub document: Document,
    pub language: ShaderLanguage,
    pub stage: ShaderStage,
    pub format: TextureFormat,
    pub pass_texture_format: TextureFormat,
    pub(crate) set_templates: Vec<SetTemplate>,
    pub(crate) bind_group_layouts: Vec<Arc<BindGroupLayout>>,
    pub(crate) immediate_template: Option<ImmediateTemplate>,
    pub(crate) pipeline: CompiledPipeline,
    pub has_user_images: bool,
    pub has_audio_inputs: bool,
    pub is_stateful: bool,
}

impl CompiledShader {
    pub fn compile(
        source: &str,
        format: TextureFormat,
        language_hint: Option<ShaderLanguage>,
        device: &wgpu::Device,
    ) -> Result<Arc<Self>, Error> {
        let document = parse_document(source)?;
        let language = detect_language(source, &document, language_hint);
        let stripped_src = strip_pragmas(source);

        let (naga_mod, resolved_stage, entry_point) = match language {
            ShaderLanguage::Glsl => {
                let options = glsl::Options {
                    stage: document.stage,
                    defines: [("TWEAK_SHADER".to_owned(), "1".to_owned())]
                        .into_iter()
                        .collect(),
                };
                let module = glsl::Frontend::default()
                    .parse(&options, &stripped_src)
                    .map_err(|e| {
                        let display = display_glsl_errors(&e.errors, &stripped_src);
                        let errors = e
                            .errors
                            .into_iter()
                            .map(|s| {
                                let location = s
                                    .location(&stripped_src)
                                    .map(|loc| ErrorLocation {
                                        line: loc.line_number,
                                        column: loc.line_position,
                                    })
                                    .unwrap_or_default();
                                ShaderError {
                                    location,
                                    message: format!("{}", s.kind),
                                }
                            })
                            .collect();
                        Error::ShaderCompilationFailed { display, errors }
                    })?;
                let ep = module
                    .entry_points
                    .iter()
                    .find(|ep| ep.stage == document.stage)
                    .map(|ep| ep.name.clone())
                    .unwrap_or_else(|| "main".to_owned());
                (module, document.stage, ep)
            }
            ShaderLanguage::Wgsl => {
                let module = naga::front::wgsl::parse_str(&stripped_src).map_err(|e| {
                    let loc = e
                        .location(&stripped_src)
                        .map(|l| ErrorLocation {
                            line: l.line_number,
                            column: l.line_position,
                        })
                        .unwrap_or_default();
                    let display = e.emit_to_string(&stripped_src);
                    Error::ShaderCompilationFailed {
                        display: display.clone(),
                        errors: vec![ShaderError {
                            location: loc,
                            message: display,
                        }],
                    }
                })?;

                let (ep_stage, ep_name) = {
                    let ep = module
                        .entry_points
                        .iter()
                        .find(|ep| ep.stage == document.stage)
                        .or_else(|| {
                            module.entry_points.iter().find(|ep| {
                                matches!(ep.stage, ShaderStage::Compute | ShaderStage::Fragment)
                            })
                        })
                        .ok_or_else(|| Error::ShaderCompilationFailed {
                            display: "No @fragment or @compute entry point found in WGSL shader."
                                .to_owned(),
                            errors: vec![],
                        })?;
                    (ep.stage, ep.name.clone())
                };

                (module, ep_stage, ep_name)
            }
        };

        let mut document = document;
        document.stage = resolved_stage;

        let pass_texture_format = render_pass_target_format(&format);

        let set_templates = build_set_templates(&naga_mod, &document, device, &format)?;
        let immediate_template = build_immediate_template(&naga_mod, &document)?;
        validate_document_against_templates(
            &document,
            &set_templates,
            immediate_template.as_ref(),
            &format,
        )?;

        let immediate_size = immediate_template
            .as_ref()
            .map(|t| match t {
                ImmediateTemplate::UtilityBlock => std::mem::size_of::<crate::uniforms::GlobalData>() as u32,
                ImmediateTemplate::Struct { span, .. } => *span as u32,
            })
            .unwrap_or(0);

        let max_imm = device.limits().max_immediate_size;
        if immediate_size > max_imm {
            return Err(crate::uniforms::Error::ImmediateLimitExceeded(
                immediate_size,
                max_imm,
            )
            .into());
        }

        let bind_group_layouts: Vec<Arc<BindGroupLayout>> = set_templates
            .iter()
            .map(|t| Arc::new(t.layout.clone()))
            .collect();
        let layout_refs: Vec<Option<&BindGroupLayout>> =
            bind_group_layouts.iter().map(|l| Some(l.as_ref())).collect();

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("TweakShader Pipeline Layout"),
            bind_group_layouts: layout_refs.as_slice(),
            immediate_size,
        });

        let workgroups = if resolved_stage == ShaderStage::Compute {
            work_groups_from_naga(&naga_mod, &entry_point)
        } else {
            [1, 1, 1]
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TweakShader Module"),
            source: wgpu::ShaderSource::Naga(Cow::Owned(naga_mod)),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(Error::ShaderCompilationFailed {
                display: format!("{err}"),
                errors: vec![],
            });
        }

        let pipeline = if resolved_stage == ShaderStage::Compute {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let compute_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("TweakShader Compute Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader_module,
                    entry_point: Some(entry_point.as_str()),
                    compilation_options: Default::default(),
                    cache: None,
                });
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(Error::ShaderCompilationFailed {
                    display: format!("{err}"),
                    errors: vec![],
                });
            }
            CompiledPipeline::Compute {
                compute_pipeline,
                workgroups,
            }
        } else {
            let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Fullscreen Vertex Stub"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                    "../resources/stub.wgsl"
                ))),
            });

            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("TweakShader Render Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &vs_module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader_module,
                    entry_point: Some(entry_point.as_str()),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(Error::ShaderCompilationFailed {
                    display: format!("{err}"),
                    errors: vec![],
                });
            }

            let pass_pipeline = if !document.passes.is_empty() {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let pp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("TweakShader Pass Pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &vs_module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader_module,
                        entry_point: Some(entry_point.as_str()),
                        compilation_options: Default::default(),
                        targets: &[Some(pass_texture_format.into())],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                });
                if let Some(err) = pollster::block_on(scope.pop()) {
                    return Err(Error::ShaderCompilationFailed {
                        display: format!("{err}"),
                        errors: vec![],
                    });
                }
                Some(pp)
            } else {
                None
            };

            CompiledPipeline::Pixel {
                pipeline,
                pass_pipeline,
            }
        };

        let has_user_images = document
            .inputs
            .values()
            .any(|v| v.is_user_image_input());
        let has_audio_inputs = document
            .inputs
            .values()
            .any(|v| v.is_audio_texture() || v.is_audio_band());
        let is_stateful = document.passes.iter().any(|p| p.persistent)
            || document.targets.iter().any(|t| t.persistent)
            || document.relays.iter().any(|r| r.persistent);

        Ok(Arc::new(Self {
            id: NEXT_SHADER_ID.fetch_add(1, Ordering::Relaxed),
            document,
            language,
            stage: resolved_stage,
            format,
            pass_texture_format,
            set_templates,
            bind_group_layouts,
            immediate_template,
            pipeline,
            has_user_images,
            has_audio_inputs,
            is_stateful,
        }))
    }

    pub fn is_compute(&self) -> bool {
        self.stage == ShaderStage::Compute
    }

    pub fn is_stateful(&self) -> bool {
        self.is_stateful
    }

    pub fn has_user_image_inputs(&self) -> bool {
        self.has_user_images
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    source_hash: u64,
    format: TextureFormat,
    language_hint: Option<ShaderLanguage>,
}

/// Thread-safe cache of compiled shaders & pipelines shared across all AE MFR threads.
#[derive(Debug, Default)]
pub struct PipelineCache {
    entries: RwLock<HashMap<CacheKey, Arc<CompiledShader>>>,
}

impl PipelineCache {
    const MAX_ENTRIES: usize = 64;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_compile(
        &self,
        source: &str,
        format: TextureFormat,
        language_hint: Option<ShaderLanguage>,
        device: &wgpu::Device,
    ) -> Result<Arc<CompiledShader>, Error> {
        let key = CacheKey {
            source_hash: hash_str(source),
            format,
            language_hint,
        };

        if let Some(hit) = self.entries.read().get(&key) {
            return Ok(Arc::clone(hit));
        }

        let compiled = CompiledShader::compile(source, format, language_hint, device)?;

        let mut guard = self.entries.write();
        if guard.len() >= Self::MAX_ENTRIES {
            guard.clear();
        }
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&compiled));
        Ok(Arc::clone(entry))
    }
}

pub fn hash_str(s: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut hasher);
    hasher.finish()
}

#[derive(Debug)]
struct RenderPassState {
    target_format: TextureFormat,
    persistent: bool,
    const_width: Option<u32>,
    const_height: Option<u32>,
    pass_target_var_name: Option<String>,
    render_target_texture: Option<(wgpu::Texture, wgpu::TextureView)>,
}

impl RenderPassState {
    fn from_pass(value: &RenderPass, target_format: TextureFormat) -> Self {
        Self {
            target_format,
            persistent: value.persistent,
            const_width: value.width,
            const_height: value.height,
            pass_target_var_name: value.target_texture.clone(),
            render_target_texture: None,
        }
    }

    fn needs_resize(&self, target_height: u32, target_width: u32) -> bool {
        let target_height = self.const_height.unwrap_or(target_height);
        let target_width = self.const_width.unwrap_or(target_width);
        let mapped_as_input = self.pass_target_var_name.is_some();
        let unallocated = self.render_target_texture.is_none();
        let wrong_size = self
            .render_target_texture
            .as_ref()
            .is_some_and(|t| t.0.height() != target_height || t.0.width() != target_width);
        (mapped_as_input && unallocated) || (!unallocated && wrong_size)
    }

    fn get_view(&self) -> Option<&wgpu::TextureView> {
        self.render_target_texture.as_ref().map(|t| &t.1)
    }

    fn get_load_op(&self) -> wgpu::LoadOp<wgpu::Color> {
        if self.persistent {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
        }
    }
}

/// Per-worker mutable execution state backed by a shared `Arc<CompiledShader>`.
#[derive(Debug)]
pub struct RenderInstance {
    compiled: Arc<CompiledShader>,
    uniforms: Uniforms,
    passes: Vec<RenderPassState>,
}

impl RenderInstance {
    pub fn from_compiled(
        compiled: Arc<CompiledShader>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Self {
        let passes: Vec<RenderPassState> = compiled
            .document
            .passes
            .iter()
            .map(|p| RenderPassState::from_pass(p, compiled.pass_texture_format))
            .chain(std::iter::once(RenderPassState::from_pass(
                &RenderPass::default(),
                compiled.format,
            )))
            .collect();

        let uniforms = Uniforms::new_from_templates(
            &compiled.document,
            compiled.format,
            &compiled.set_templates,
            &compiled.bind_group_layouts,
            compiled.immediate_template.as_ref(),
            passes.len(),
            device,
            queue,
        );

        Self {
            compiled,
            uniforms,
            passes,
        }
    }

    pub fn compiled(&self) -> &Arc<CompiledShader> {
        &self.compiled
    }

    pub fn is_compute(&self) -> bool {
        self.compiled.is_compute()
    }

    pub fn is_stateful(&self) -> bool {
        self.compiled.is_stateful()
    }

    pub fn set_compute_target(&mut self, uniform_name: &str) -> Result<(), crate::uniforms::Error> {
        self.uniforms.set_compute_target(uniform_name)
    }

    pub fn iter_inputs_mut(&mut self) -> impl Iterator<Item = (&String, MutInput<'_>)> {
        self.uniforms.iter_custom_uniforms_mut()
    }

    pub fn iter_inputs(&self) -> impl Iterator<Item = (&String, &InputType)> {
        self.uniforms.iter_custom_uniforms()
    }

    pub fn get_input_mut(&mut self, name: &str) -> Option<MutInput<'_>> {
        self.uniforms.get_input_mut(name)
    }

    pub fn get_input(&self, name: &str) -> Option<&InputType> {
        self.uniforms.get_input(name)
    }

    pub fn iter_audio_band_inputs_mut(&mut self) -> impl Iterator<Item = (&String, &mut AudioBandInput)> {
        self.uniforms
            .iter_custom_uniforms_mut()
            .filter_map(|(name, input)| {
                let is_band = matches!(input.variant(), crate::input_type::InputVariant::AudioBand);
                if is_band {
                    // Safety-free extraction via inner
                    Some((name, input.into_audio_band()?))
                } else {
                    None
                }
            })
    }

    pub fn load_texture<S: AsRef<str>>(
        &mut self,
        name: S,
        texture_desc: TextureDesc<'_>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        self.uniforms
            .load_texture(name.as_ref(), texture_desc, device, queue);
    }

    pub fn load_shared_texture(&mut self, texture: &wgpu::Texture, variable_name: &str) -> bool {
        if self
            .passes
            .iter()
            .filter_map(|p| p.pass_target_var_name.as_ref())
            .any(|t| t == variable_name)
        {
            return false;
        }
        self.uniforms
            .override_texture_view_with_tex(variable_name, texture)
    }

    pub fn remove_texture(&mut self, var: &str) -> bool {
        self.uniforms.unload_texture(var)
    }

    pub fn update_frame_count(&mut self, frame: u32) {
        self.uniforms.global_data_mut().frame = frame;
    }

    pub fn update_frame_rate(&mut self, fps: f32) {
        self.uniforms.global_data_mut().frame_rate = fps;
    }

    pub fn update_datetime(&mut self, date: [f32; 4]) {
        self.uniforms.global_data_mut().date = date;
    }

    pub fn update_delta(&mut self, delta: f32) {
        self.uniforms.global_data_mut().time_delta = delta;
    }

    pub fn update_time(&mut self, time: f32) {
        self.uniforms.global_data_mut().time = time;
    }

    pub fn update_resolution(&mut self, res: [f32; 2]) {
        let aspect = if res[1] > 0.0 { res[0] / res[1] } else { 1.0 };
        self.uniforms.global_data_mut().resolution = [res[0], res[1], aspect];
    }

    /// Encodes all render/compute passes into `command_encoder` targeting `target`
    /// without submitting, allowing the caller to batch input/output compute passes
    /// and readback copies into a single `queue.submit`.
    pub fn encode_render(
        &mut self,
        queue: &wgpu::Queue,
        device: &wgpu::Device,
        command_encoder: &mut wgpu::CommandEncoder,
        target: wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        match &self.compiled.pipeline {
            CompiledPipeline::Compute { .. } => {
                self.encode_compute_render(command_encoder, target, device, queue, width, height);
            }
            CompiledPipeline::Pixel { .. } => {
                self.update_pass_textures(command_encoder, device, width, height);
                self.uniforms.update_uniform_buffers(device, queue);
                self.encode_pixel_render(device, command_encoder, target);
            }
        }
    }

    fn encode_compute_render(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        target: wgpu::TextureView,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) {
        self.uniforms.map_target_view(target);
        self.uniforms
            .adjust_storage_texture_sizes(device, command_encoder, width, height);
        self.uniforms
            .clear_ephemeral_targets_and_buffers(command_encoder);
        self.uniforms.update_uniform_buffers(device, queue);

        let CompiledPipeline::Compute {
            ref compute_pipeline,
            workgroups: [wx, wy, wz],
        } = self.compiled.pipeline
        else {
            return;
        };

        for idx in 0..self.passes.len() {
            self.uniforms.set_pass_index(idx, command_encoder);

            let mut cpass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("TweakShader Compute Pass"),
                timestamp_writes: None,
            });

            cpass.set_pipeline(compute_pipeline);
            for (set, bind_group) in self.uniforms.iter_sets() {
                cpass.set_bind_group(set, bind_group, &[]);
            }
            if let Some(bytes) = self.uniforms.immediate_bytes() {
                cpass.set_immediates(0, bytes);
            }

            let dispatch_x = width.div_ceil(wx.max(1));
            let dispatch_y = height.div_ceil(wy.max(1));
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, wz.max(1));
            drop(cpass);

            self.uniforms.forward_relays(command_encoder);
        }

        self.uniforms.reset_targets_to_context_managed();
        self.post_render();
    }

    fn encode_pixel_render(
        &mut self,
        device: &wgpu::Device,
        command_encoder: &mut wgpu::CommandEncoder,
        view: wgpu::TextureView,
    ) {
        let CompiledPipeline::Pixel {
            ref pipeline,
            ref pass_pipeline,
        } = self.compiled.pipeline
        else {
            return;
        };

        let pass_count = self.passes.len();
        for idx in 0..pass_count {
            self.uniforms.set_pass_index(idx, command_encoder);

            let pass_view = self.passes[idx].get_view().cloned();
            let load_op = self.passes[idx].get_load_op();

            if let Some(ref tex_view) = pass_view {
                let pp = pass_pipeline.as_ref().unwrap_or(pipeline);
                let mut rpass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("TweakShader Intermediate Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: tex_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    depth_stencil_attachment: None,
                    multiview_mask: None,
                });

                rpass.set_pipeline(pp);
                for (set, bind_group) in self.uniforms.iter_sets() {
                    rpass.set_bind_group(set, bind_group, &[]);
                }
                if let Some(bytes) = self.uniforms.immediate_bytes() {
                    rpass.set_immediates(0, bytes);
                }
                rpass.draw(0..3, 0..1);
            } else {
                let mut rpass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("TweakShader Final Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    depth_stencil_attachment: None,
                    multiview_mask: None,
                });

                rpass.set_pipeline(pipeline);
                for (set, bind_group) in self.uniforms.iter_sets() {
                    rpass.set_bind_group(set, bind_group, &[]);
                }
                if let Some(bytes) = self.uniforms.immediate_bytes() {
                    rpass.set_immediates(0, bytes);
                }
                rpass.draw(0..3, 0..1);
            }

            self.uniforms.forward_relays(command_encoder);

            if let Some((ref target_tex, _)) = self.passes[idx].render_target_texture {
                if let Some(bind_group_tex) = self.passes[idx]
                    .pass_target_var_name
                    .as_ref()
                    .and_then(|name| self.uniforms.get_texture(name))
                {
                    command_encoder.copy_texture_to_texture(
                        target_tex.as_image_copy(),
                        bind_group_tex.as_image_copy(),
                        wgpu::Extent3d {
                            width: target_tex.width(),
                            height: target_tex.height(),
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }

        // Fixed upstream pass-clearing logic: clear non-persistent pass target textures once.
        let mut cleared = std::collections::HashSet::new();
        for pass in self.passes.iter().take(pass_count.saturating_sub(1)) {
            if !pass.persistent {
                if let Some(ref tex_name) = pass.pass_target_var_name {
                    if !cleared.insert(tex_name.clone()) {
                        continue;
                    }
                    let Some(tex) = self.uniforms.get_texture(tex_name) else {
                        continue;
                    };
                    if device.features().contains(wgpu::Features::CLEAR_TEXTURE) {
                        command_encoder.clear_texture(
                            tex,
                            &wgpu::ImageSubresourceRange {
                                aspect: wgpu::TextureAspect::All,
                                base_mip_level: 0,
                                mip_level_count: None,
                                base_array_layer: 0,
                                array_layer_count: None,
                            },
                        );
                    } else {
                        let tex_view = tex.create_view(&Default::default());
                        command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Clear Ephemeral Pass Texture"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &tex_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                                depth_slice: None,
                            })],
                            depth_stencil_attachment: None,
                            occlusion_query_set: None,
                            timestamp_writes: None,
                            multiview_mask: None,
                        });
                    }
                }
            }
        }

        self.post_render();
    }

    fn update_pass_textures(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) {
        if self
            .passes
            .iter()
            .all(|pass| pass.pass_target_var_name.is_none())
        {
            return;
        }
        let compute = self.is_compute();

        for pass in self.passes.iter_mut() {
            let Some(target) = pass.pass_target_var_name.clone() else {
                continue;
            };

            if pass.needs_resize(height, width) {
                let new_width = pass.const_width.unwrap_or(width);
                let new_height = pass.const_height.unwrap_or(height);

                let binding_tex = device.create_texture(&render_pass_result_desc(
                    new_width,
                    new_height,
                    pass.target_format,
                ));

                let new_target = device.create_texture(&target_desc(
                    new_width,
                    new_height,
                    pass.target_format,
                    compute,
                ));

                if let Some((old_target, _)) = pass.render_target_texture.as_ref() {
                    let min_width = u32::min(new_width, old_target.width());
                    let min_height = u32::min(new_height, old_target.height());

                    command_encoder.copy_texture_to_texture(
                        old_target.as_image_copy(),
                        binding_tex.as_image_copy(),
                        wgpu::Extent3d {
                            width: min_width,
                            height: min_height,
                            depth_or_array_layers: 1,
                        },
                    );
                    command_encoder.copy_texture_to_texture(
                        old_target.as_image_copy(),
                        new_target.as_image_copy(),
                        wgpu::Extent3d {
                            width: min_width,
                            height: min_height,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                let view = new_target.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(new_target.format()),
                    ..Default::default()
                });
                pass.render_target_texture = Some((new_target, view));
                self.uniforms.set_texture(&target, binding_tex);
            }
        }
    }

    fn post_render(&mut self) {
        let old = self.uniforms.global_data_mut().mouse[3];
        self.uniforms.global_data_mut().mouse[3] = -f32::abs(old);
    }
}

fn render_pass_target_format(format: &TextureFormat) -> TextureFormat {
    let is_fp = !matches!(
        format,
        TextureFormat::R8Uint
            | TextureFormat::R8Sint
            | TextureFormat::R16Uint
            | TextureFormat::R16Sint
            | TextureFormat::Rg8Uint
            | TextureFormat::Rg8Sint
            | TextureFormat::Rg16Uint
            | TextureFormat::Rg16Sint
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba16Sint
            | TextureFormat::R32Uint
            | TextureFormat::R32Sint
            | TextureFormat::Rg32Uint
            | TextureFormat::Rg32Sint
            | TextureFormat::Rgba32Uint
            | TextureFormat::Rgba32Sint
    );
    if is_fp {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba16Uint
    }
}

fn render_pass_result_desc(
    width: u32,
    height: u32,
    format: TextureFormat,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

fn target_desc(
    width: u32,
    height: u32,
    format: TextureFormat,
    compute: bool,
) -> wgpu::TextureDescriptor<'static> {
    let mut usage = wgpu::TextureUsages::COPY_DST
        | wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::COPY_SRC;
    if compute {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }

    wgpu::TextureDescriptor {
        usage,
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

fn display_glsl_errors(errors: &[glsl::Error], source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    errors
        .iter()
        .map(|e| {
            let loc = e.meta.location(source);
            let snippet = lines
                .get(loc.line_number.saturating_sub(1) as usize)
                .map(|l| l.trim())
                .unwrap_or("");
            format!(
                "{} at {}:{}: {}",
                e.kind, loc.line_number, loc.line_position, snippet
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}
