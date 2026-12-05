use crate::input_type::{InputType, MutInput, TextureStatus};
use crate::parsing::Document;
use bytemuck::{Pod, Zeroable, bytes_of};
use std::sync::Arc;
use thiserror::Error;
use wgpu::naga::{FastHashMap, FastHashSet, FastIndexMap};
use wgpu::{BindGroupLayout, BufferUsages, TextureFormat, util::DeviceExt};

macro_rules! extract {
    ($expression:expr, $(
        $(|)? $( $pattern:pat_param )|+ $( if $guard: expr )? => $output:expr
    ),+ $(,)?) => {
        match $expression {
            $($( $pattern )|+ $( if $guard )? => Some($output),)+
            _ => None
        }
    }
}

pub const GLOBAL_EXAMPLES: &str = r#"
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
"#;

pub const DEFAULT_SAMPLER: wgpu::SamplerDescriptor = wgpu::SamplerDescriptor {
    label: Some("Default Sampler"),
    address_mode_u: wgpu::AddressMode::ClampToEdge,
    address_mode_v: wgpu::AddressMode::ClampToEdge,
    address_mode_w: wgpu::AddressMode::ClampToEdge,
    mag_filter: wgpu::FilterMode::Nearest,
    min_filter: wgpu::FilterMode::Nearest,
    mipmap_filter: wgpu::MipmapFilterMode::Nearest,
    lod_min_clamp: 0.0,
    lod_max_clamp: 32.0,
    compare: None,
    anisotropy_clamp: 1,
    border_color: None,
};

pub fn default_view_desc(format: TextureFormat) -> wgpu::TextureViewDescriptor<'static> {
    wgpu::TextureViewDescriptor {
        label: Some("Default View"),
        format: Some(format),
        dimension: Some(wgpu::TextureViewDimension::D2),
        aspect: wgpu::TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    }
}

#[derive(Debug, Error)]
pub enum Error {
    #[error(
        "Pass {0} was not compute compatible: compute passes can only specify an index, targets are managed through relays."
    )]
    ComputePass(usize),

    #[error("Tried to set output to non-existent target `{0}`.")]
    NonexistentTarget(String),

    #[error("Tried to set output target to a uniform that is not a storage texture: `{0}`.")]
    NotStorageTexture(String),

    #[error("Internal Naga arena handle missing.")]
    Handle,

    #[error("Only 2D textures are supported at this time.")]
    TextureDimension,

    #[error("Inputs specified in pragma but no matching uniform found in shader: {0:?}")]
    MissingInput(Vec<String>),

    #[error("Targets found whose storage format mismatches output format {1:?}: {0:?}")]
    TargetFormatMismatch(Vec<(TextureFormat, String)>, TextureFormat),

    #[error("Validation error: {0}")]
    TargetValidation(String),

    #[error("Unsupported uniform type: {0}")]
    UnsupportedUniformType(String),

    #[error("Mismatched types: pragma `{0}`, shader has `{1}`")]
    InputTypeErr(String, String),

    #[error("Target specified in pragma but no matching uniform found: {0:?}")]
    MissingTarget(Vec<String>),

    #[error(
        "The utility block does not match expected ShaderInputs layout.\nExpected:\n{GLOBAL_EXAMPLES}"
    )]
    UtilityBlockType,

    #[error("The utility block specified `{0}` does not exist in shader.")]
    UtilityBlockMissing(String),

    #[error("Multiple push_constant / immediate blocks declared; at most one is allowed.")]
    MultiplePushConstants,

    #[error("Push constant / immediate variable must be a struct block.")]
    PushConstantOutSideOfBlock,

    #[error("Immediate block size {0} exceeds device limit {1}.")]
    ImmediateLimitExceeded(u32, u32),
}

#[derive(Debug, Clone)]
pub struct TextureDesc<'a> {
    pub width: u32,
    pub height: u32,
    pub stride: Option<u32>,
    pub data: &'a [u8],
    pub format: TextureFormat,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct VariableAddress {
    pub set: usize,
    pub binding: usize,
}

#[derive(Debug, Clone)]
pub enum StorageTextureKind {
    Relay {
        target: String,
        persistent: bool,
        width: Option<u32>,
        height: Option<u32>,
    },
    Target {
        persistent: bool,
        width: Option<u32>,
        height: Option<u32>,
    },
}

#[derive(Debug)]
pub enum TemplateBinding {
    UtilityUniformBlock {
        binding: u32,
    },
    UniformBlock {
        padded_size: usize,
        binding: u32,
        inputs: FastIndexMap<String, InputType>,
        offsets: Vec<usize>,
        #[allow(dead_code)]
        align: usize,
    },
    StorageTexture {
        binding: u32,
        format: TextureFormat,
        kind: StorageTextureKind,
        name: String,
    },
    Texture {
        binding: u32,
        name: String,
        default_input: InputType,
    },
    Sampler {
        binding: u32,
        sampler: wgpu::Sampler,
        name: String,
    },
}

#[derive(Debug)]
pub struct SetTemplate {
    pub set: u32,
    pub bindings: Vec<TemplateBinding>,
    pub layout: BindGroupLayout,
}

#[derive(Debug, Clone)]
pub enum ImmediateTemplate {
    UtilityBlock,
    Struct {
        span: usize,
        inputs: FastIndexMap<String, InputType>,
        offsets: Vec<usize>,
    },
}

#[repr(C)]
#[derive(Debug, PartialEq, PartialOrd, Clone, Copy, Pod, Zeroable)]
pub struct GlobalData {
    pub time: f32,
    pub time_delta: f32,
    pub frame_rate: f32,
    pub frame: u32,
    pub mouse: [f32; 4],
    pub date: [f32; 4],
    pub resolution: [f32; 3],
    pub pass_index: u32,
}

impl Default for GlobalData {
    fn default() -> Self {
        let mut out: Self = Zeroable::zeroed();
        out.mouse = [0.0, 0.0, -0.0, -0.0];
        out
    }
}

#[derive(Debug)]
pub enum StorageTextureState {
    Relay {
        target: String,
        persistent: bool,
        width: Option<u32>,
        height: Option<u32>,
    },
    Target {
        user_provided_view: Option<wgpu::TextureView>,
        previous_view: Option<wgpu::TextureView>,
        persistent: bool,
        width: Option<u32>,
        height: Option<u32>,
    },
}

#[derive(Debug)]
pub enum BindingEntry {
    UtilityUniformBlock {
        binding: u32,
        backing: GlobalData,
        buffer: wgpu::Buffer,
    },
    UniformBlock {
        backing: Vec<u8>,
        binding: u32,
        inputs: FastIndexMap<String, InputType>,
        offsets: Vec<usize>,
        buffer: wgpu::Buffer,
    },
    StorageTexture {
        binding: u32,
        tex: wgpu::Texture,
        view: wgpu::TextureView,
        state: StorageTextureState,
        name: String,
    },
    Texture {
        binding: u32,
        tex: Option<wgpu::Texture>,
        view: Option<wgpu::TextureView>,
        input: InputType,
        name: String,
    },
    Sampler {
        binding: u32,
        samp: wgpu::Sampler,
    },
}

#[derive(Debug)]
pub enum ImmediateData {
    UtilityBlock {
        backing: GlobalData,
    },
    Struct {
        backing: Vec<u8>,
        inputs: FastIndexMap<String, InputType>,
        offsets: Vec<usize>,
    },
}

#[derive(Debug)]
pub struct TweakBindGroup {
    pub set: u32,
    pub binding_entries: Vec<BindingEntry>,
    pub needs_rebind: bool,
    pub bind_group: wgpu::BindGroup,
    pub layout: Arc<BindGroupLayout>,
}

impl TweakBindGroup {
    pub(crate) fn from_template(
        template: &SetTemplate,
        layout: Arc<BindGroupLayout>,
        place_holder_tex: &wgpu::Texture,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Self {
        let mut binding_entries = Vec::with_capacity(template.bindings.len());

        for tb in &template.bindings {
            match tb {
                TemplateBinding::UtilityUniformBlock { binding } => {
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Utility Uniform Buffer"),
                        size: std::mem::size_of::<GlobalData>() as u64,
                        usage: BufferUsages::UNIFORM
                            | BufferUsages::COPY_SRC
                            | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    binding_entries.push(BindingEntry::UtilityUniformBlock {
                        binding: *binding,
                        backing: GlobalData::default(),
                        buffer,
                    });
                }
                TemplateBinding::UniformBlock {
                    padded_size,
                    binding,
                    inputs,
                    offsets,
                    ..
                } => {
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Custom Uniform Buffer"),
                        size: *padded_size as u64,
                        usage: BufferUsages::UNIFORM
                            | BufferUsages::COPY_SRC
                            | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    binding_entries.push(BindingEntry::UniformBlock {
                        backing: vec![0u8; *padded_size],
                        binding: *binding,
                        inputs: inputs.clone(),
                        offsets: offsets.clone(),
                        buffer,
                    });
                }
                TemplateBinding::StorageTexture {
                    binding,
                    format,
                    kind,
                    name,
                } => {
                    let pixel_size = format.block_copy_size(None).unwrap_or(16);
                    let tex = device.create_texture_with_data(
                        queue,
                        &storage_desc(1, 1, *format),
                        Default::default(),
                        &vec![0u8; pixel_size as usize],
                    );
                    let view = tex.create_view(&default_view_desc(*format));

                    let state = match kind {
                        StorageTextureKind::Relay {
                            target,
                            persistent,
                            width,
                            height,
                        } => StorageTextureState::Relay {
                            target: target.clone(),
                            persistent: *persistent,
                            width: *width,
                            height: *height,
                        },
                        StorageTextureKind::Target {
                            persistent,
                            width,
                            height,
                        } => StorageTextureState::Target {
                            user_provided_view: None,
                            previous_view: None,
                            persistent: *persistent,
                            width: *width,
                            height: *height,
                        },
                    };

                    binding_entries.push(BindingEntry::StorageTexture {
                        binding: *binding,
                        tex,
                        view,
                        state,
                        name: name.clone(),
                    });
                }
                TemplateBinding::Texture {
                    binding,
                    name,
                    default_input,
                } => {
                    binding_entries.push(BindingEntry::Texture {
                        binding: *binding,
                        tex: None,
                        view: None,
                        input: default_input.clone(),
                        name: name.clone(),
                    });
                }
                TemplateBinding::Sampler {
                    binding, sampler, ..
                } => {
                    binding_entries.push(BindingEntry::Sampler {
                        binding: *binding,
                        samp: sampler.clone(),
                    });
                }
            }
        }

        let bind_group = Self::build_bind_group(
            &mut binding_entries,
            place_holder_tex,
            &layout,
            device,
            queue,
        );

        Self {
            set: template.set,
            binding_entries,
            needs_rebind: false,
            bind_group,
            layout,
        }
    }

    fn get_mut(&mut self, name: &str, addr: &VariableAddress) -> Option<MutInput<'_>> {
        match self.binding_entries.get_mut(addr.binding)? {
            BindingEntry::Texture { input, .. } => Some(input.into()),
            BindingEntry::UniformBlock { inputs, .. } => inputs.get_mut(name).map(|i| i.into()),
            _ => None,
        }
    }

    fn get_texture(&self, addr: &VariableAddress) -> Option<&wgpu::Texture> {
        match self.binding_entries.get(addr.binding)? {
            BindingEntry::Texture { tex, .. } => tex.as_ref(),
            _ => None,
        }
    }

    fn unload_texture(&mut self, addr: &VariableAddress) -> bool {
        match self.binding_entries.get_mut(addr.binding) {
            Some(BindingEntry::Texture {
                tex, view, input, ..
            }) => {
                let was_loaded = tex.is_some() || view.is_some();
                *tex = None;
                *view = None;
                if let Some(status) = input.texture_status_mut() {
                    *status = TextureStatus::Uninit;
                } else {
                    return false;
                }
                if was_loaded {
                    self.needs_rebind = true;
                }
                true
            }
            _ => false,
        }
    }

    fn override_texture_view(
        &mut self,
        height: u32,
        width: u32,
        addr: &VariableAddress,
        new_view: wgpu::TextureView,
    ) -> bool {
        match self.binding_entries.get_mut(addr.binding) {
            Some(BindingEntry::Texture {
                tex, view, input, ..
            }) => {
                if let Some(status) = input.texture_status_mut() {
                    *tex = None;
                    *view = Some(new_view);
                    *status = TextureStatus::Loaded { width, height };
                    self.needs_rebind = true;
                    true
                } else {
                    false
                }
            }
            Some(BindingEntry::StorageTexture {
                state: StorageTextureState::Target { .. },
                ..
            }) => true,
            _ => false,
        }
    }

    fn set_texture(&mut self, addr: &VariableAddress, new_tex: wgpu::Texture) -> bool {
        match self.binding_entries.get_mut(addr.binding) {
            Some(BindingEntry::Texture {
                tex, view, input, ..
            }) => {
                let new_view = new_tex.create_view(&default_view_desc(new_tex.format()));
                let width = new_tex.width();
                let height = new_tex.height();
                *view = Some(new_view);
                *tex = Some(new_tex);
                if let Some(status) = input.texture_status_mut() {
                    *status = TextureStatus::Loaded { width, height };
                    self.needs_rebind = true;
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn get(&self, name: &str, addr: &VariableAddress) -> Option<&InputType> {
        match self.binding_entries.get(addr.binding)? {
            BindingEntry::Texture { input, .. } => Some(input),
            BindingEntry::UniformBlock { inputs, .. } => inputs.get(name),
            _ => None,
        }
    }

    fn write_struct_bytes(
        backing: &mut [u8],
        inputs: &FastIndexMap<String, InputType>,
        offsets: &[usize],
    ) -> bool {
        let mut changed = false;
        for ((_, input), &offset) in inputs.iter().zip(offsets.iter()) {
            let bytes = input.as_bytes();
            let end = offset + bytes.len();
            if end <= backing.len() && &backing[offset..end] != bytes {
                backing[offset..end].copy_from_slice(bytes);
                changed = true;
            }
        }
        changed
    }

    fn update_uniforms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        place_holder_tex: &wgpu::Texture,
    ) {
        if self.needs_rebind {
            self.bind_group = Self::build_bind_group(
                &mut self.binding_entries,
                place_holder_tex,
                &self.layout,
                device,
                queue,
            );
            self.needs_rebind = false;
        } else {
            for binding in self.binding_entries.iter_mut() {
                match binding {
                    BindingEntry::UtilityUniformBlock {
                        backing, buffer, ..
                    } => {
                        queue.write_buffer(buffer, 0, bytemuck::bytes_of(backing));
                    }
                    BindingEntry::UniformBlock {
                        backing,
                        inputs,
                        offsets,
                        buffer,
                        ..
                    } => {
                        if Self::write_struct_bytes(backing, inputs, offsets) {
                            queue.write_buffer(buffer, 0, backing);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn build_bind_group(
        bindings: &mut [BindingEntry],
        place_holder_tex: &wgpu::Texture,
        layout: &BindGroupLayout,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> wgpu::BindGroup {
        let placeholder_view =
            place_holder_tex.create_view(&default_view_desc(place_holder_tex.format()));
        let mut entries = Vec::with_capacity(bindings.len());

        for binding in bindings.iter_mut() {
            match binding {
                BindingEntry::UtilityUniformBlock {
                    binding,
                    backing,
                    buffer,
                } => {
                    queue.write_buffer(buffer, 0, bytemuck::bytes_of(backing));
                    entries.push(wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: buffer.as_entire_binding(),
                    });
                }
                BindingEntry::UniformBlock {
                    backing,
                    binding,
                    inputs,
                    offsets,
                    buffer,
                } => {
                    if Self::write_struct_bytes(backing, inputs, offsets) {
                        queue.write_buffer(buffer, 0, backing);
                    }
                    entries.push(wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: buffer.as_entire_binding(),
                    });
                }
                BindingEntry::Texture { binding, view, .. } => {
                    entries.push(wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: wgpu::BindingResource::TextureView(
                            view.as_ref().unwrap_or(&placeholder_view),
                        ),
                    });
                }
                BindingEntry::Sampler { binding, samp } => {
                    entries.push(wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: wgpu::BindingResource::Sampler(samp),
                    });
                }
                BindingEntry::StorageTexture {
                    binding,
                    view,
                    state,
                    ..
                } => {
                    let target_view = match state {
                        StorageTextureState::Relay { .. } => &*view,
                        StorageTextureState::Target {
                            user_provided_view, ..
                        } => user_provided_view.as_ref().unwrap_or(&*view),
                    };
                    entries.push(wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: wgpu::BindingResource::TextureView(target_view),
                    });
                }
            }
        }

        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: entries.as_slice(),
        })
    }
}

#[derive(Debug)]
pub struct Uniforms {
    lookup_table: FastHashMap<String, VariableAddress>,
    private_textures: FastHashSet<String>,
    utility_block_addr: Option<VariableAddress>,
    immediates: Option<ImmediateData>,
    sets: Vec<TweakBindGroup>,
    utility_block_data: GlobalData,
    place_holder_texture: wgpu::Texture,
    pass_indices: wgpu::Buffer,
    format: TextureFormat,
    default_compute_texture: Option<String>,
}

impl Uniforms {
    pub(crate) fn new_from_templates(
        document: &Document,
        format: TextureFormat,
        templates: &[SetTemplate],
        layouts: &[Arc<BindGroupLayout>],
        imm_template: Option<&ImmediateTemplate>,
        pass_count: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Self {
        let place_holder_texture = device.create_texture_with_data(
            queue,
            &txtr_desc(1, 1),
            Default::default(),
            &[0, 0, 0, 255u8],
        );

        let sets: Vec<TweakBindGroup> = templates
            .iter()
            .zip(layouts.iter())
            .map(|(tmpl, layout)| {
                TweakBindGroup::from_template(
                    tmpl,
                    Arc::clone(layout),
                    &place_holder_texture,
                    device,
                    queue,
                )
            })
            .collect();

        let mut lookup_table = FastHashMap::default();
        let mut utility_block_addr = None;

        for (set_idx, set) in sets.iter().enumerate() {
            for (binding_idx, binding) in set.binding_entries.iter().enumerate() {
                match binding {
                    BindingEntry::UtilityUniformBlock { .. } => {
                        utility_block_addr = Some(VariableAddress {
                            set: set_idx,
                            binding: binding_idx,
                        });
                    }
                    BindingEntry::UniformBlock { inputs, .. } => {
                        for name in inputs.keys() {
                            lookup_table.insert(
                                name.clone(),
                                VariableAddress {
                                    set: set_idx,
                                    binding: binding_idx,
                                },
                            );
                        }
                    }
                    BindingEntry::Texture { name, .. }
                    | BindingEntry::StorageTexture { name, .. } => {
                        lookup_table.insert(
                            name.clone(),
                            VariableAddress {
                                set: set_idx,
                                binding: binding_idx,
                            },
                        );
                    }
                    BindingEntry::Sampler { .. } => {}
                }
            }
        }

        let mut private_textures: FastHashSet<_> = document
            .passes
            .iter()
            .filter_map(|pass| pass.target_texture.clone())
            .collect();

        for tex in sets
            .iter()
            .flat_map(|s| &s.binding_entries)
            .filter_map(|entry| extract!(entry, BindingEntry::Texture { name, .. } => name))
        {
            if !document.inputs.contains_key(tex) {
                private_textures.insert(tex.clone());
            }
        }

        let contents: Vec<u32> = (0..pass_count as u32).collect();
        let pass_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            contents: bytemuck::cast_slice(&contents),
            label: Some("Pass Indices Buffer"),
            usage: BufferUsages::COPY_SRC,
        });

        let first_target = sets
            .iter()
            .flat_map(|s| s.binding_entries.iter())
            .find_map(|t| {
                extract!(
                    t,
                    BindingEntry::StorageTexture {
                        state: StorageTextureState::Target { .. },
                        name,
                        ..
                    } => name.clone()
                )
            });

        let immediates = imm_template.map(|t| match t {
            ImmediateTemplate::UtilityBlock => ImmediateData::UtilityBlock {
                backing: GlobalData::default(),
            },
            ImmediateTemplate::Struct {
                span,
                inputs,
                offsets,
            } => ImmediateData::Struct {
                backing: vec![0u8; *span],
                inputs: inputs.clone(),
                offsets: offsets.clone(),
            },
        });

        Self {
            lookup_table,
            private_textures,
            utility_block_addr,
            immediates,
            sets,
            utility_block_data: GlobalData::default(),
            place_holder_texture,
            pass_indices,
            format,
            default_compute_texture: first_target,
        }
    }

    pub fn set_compute_target(&mut self, name: &str) -> Result<(), Error> {
        let addr = self
            .lookup_table
            .get(name)
            .ok_or_else(|| Error::NonexistentTarget(name.to_owned()))?;

        let set = self
            .sets
            .get(addr.set)
            .ok_or_else(|| Error::NonexistentTarget(name.to_owned()))?;

        if let Some(BindingEntry::StorageTexture {
            state: StorageTextureState::Target { .. },
            ..
        }) = set.binding_entries.get(addr.binding)
        {
            self.default_compute_texture = Some(name.to_owned());
            Ok(())
        } else {
            Err(Error::NotStorageTexture(name.to_owned()))
        }
    }

    pub fn update_uniform_buffers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(addr) = self.utility_block_addr {
            if let Some(BindingEntry::UtilityUniformBlock { backing, .. }) = self
                .sets
                .get_mut(addr.set)
                .and_then(|s| s.binding_entries.get_mut(addr.binding))
            {
                *backing = self.utility_block_data;
            }
        }

        if let Some(imm) = self.immediates.as_mut() {
            match imm {
                ImmediateData::UtilityBlock { backing } => *backing = self.utility_block_data,
                ImmediateData::Struct {
                    backing,
                    inputs,
                    offsets,
                } => {
                    TweakBindGroup::write_struct_bytes(backing, inputs, offsets);
                }
            }
        }

        for set in self.sets.iter_mut() {
            set.update_uniforms(device, queue, &self.place_holder_texture);
        }
    }

    pub fn adjust_storage_texture_sizes(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        screen_width: u32,
        screen_height: u32,
    ) {
        let mut pass_jobs = Vec::new();
        for target in self
            .sets
            .iter_mut()
            .flat_map(|e| e.binding_entries.iter_mut())
        {
            match target {
                BindingEntry::StorageTexture {
                    tex,
                    view,
                    state:
                        StorageTextureState::Relay {
                            target: tname,
                            width,
                            height,
                            ..
                        },
                    ..
                } => {
                    if let Some(new_tex) = resize_texture(
                        device,
                        encoder,
                        tex,
                        width.unwrap_or(screen_width),
                        height.unwrap_or(screen_height),
                    ) {
                        *view = new_tex.create_view(&Default::default());
                        *tex = new_tex;
                    }
                    pass_jobs.push((tex.format(), tname.clone(), *width, *height));
                }
                BindingEntry::StorageTexture {
                    name,
                    tex,
                    view,
                    state:
                        StorageTextureState::Target {
                            width,
                            height,
                            user_provided_view: None,
                            ..
                        },
                    ..
                } => {
                    if Some(name.as_str()) == self.default_compute_texture.as_deref() {
                        continue;
                    }
                    if let Some(new_tex) = resize_texture(
                        device,
                        encoder,
                        tex,
                        width.unwrap_or(screen_width),
                        height.unwrap_or(screen_height),
                    ) {
                        *view = new_tex.create_view(&Default::default());
                        *tex = new_tex;
                    }
                }
                _ => {}
            }
        }

        for (fmt, storage_name, width_opt, height_opt) in pass_jobs {
            let width = width_opt.unwrap_or(screen_width);
            let height = height_opt.unwrap_or(screen_height);

            let Some((tex, view)) = self
                .sets
                .iter_mut()
                .flat_map(|e| e.binding_entries.iter_mut())
                .find_map(|entry| match entry {
                    BindingEntry::Texture {
                        tex, view, name, ..
                    } if name == &storage_name => Some((tex, view)),
                    _ => None,
                })
            else {
                continue;
            };

            if tex.is_none() {
                let mut desc = txtr_desc(width, height);
                desc.format = fmt;
                *tex = Some(device.create_texture(&desc));
                *view = tex.as_ref().map(|t| t.create_view(&Default::default()));
            }

            let tex_ref = tex.as_mut().unwrap();
            let view_ref = view.as_mut().unwrap();
            if let Some(new_tex) = resize_texture(device, encoder, tex_ref, width, height) {
                *view_ref = new_tex.create_view(&Default::default());
                *tex_ref = new_tex;
            }
        }
    }

    pub fn map_target_view(&mut self, substitute_view: wgpu::TextureView) {
        let mut user_view = None;
        for set in self.sets.iter_mut() {
            for entry in set.binding_entries.iter_mut() {
                if let BindingEntry::StorageTexture {
                    state:
                        StorageTextureState::Target {
                            user_provided_view,
                            previous_view,
                            ..
                        },
                    name,
                    ..
                } = entry
                {
                    if Some(name.as_str()) == self.default_compute_texture.as_deref() {
                        set.needs_rebind = true;
                        user_view = Some((user_provided_view, previous_view));
                        break;
                    }
                }
            }
        }

        if let Some((view, previous)) = user_view {
            *previous = view.take();
            *view = Some(substitute_view);
        }
    }

    pub fn forward_relays(&self, command_encoder: &mut wgpu::CommandEncoder) {
        for group in self.sets.iter().flat_map(|e| e.binding_entries.iter()) {
            if let BindingEntry::StorageTexture {
                tex,
                state: StorageTextureState::Relay { target, .. },
                ..
            } = group
            {
                let Some(target_tex) = self.get_texture(target) else {
                    continue;
                };
                command_encoder.copy_texture_to_texture(
                    tex.as_image_copy(),
                    target_tex.as_image_copy(),
                    wgpu::Extent3d {
                        width: target_tex.width().min(tex.width()),
                        height: target_tex.height().min(tex.height()),
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }

    pub fn reset_targets_to_context_managed(&mut self) {
        for set in self.sets.iter_mut() {
            for group in set.binding_entries.iter_mut() {
                if let BindingEntry::StorageTexture {
                    state:
                        StorageTextureState::Target {
                            user_provided_view,
                            previous_view,
                            ..
                        },
                    name,
                    ..
                } = group
                {
                    if Some(name.as_str()) == self.default_compute_texture.as_deref() {
                        *user_provided_view = previous_view.take();
                        set.needs_rebind = true;
                    }
                }
            }
        }
    }

    pub fn clear_ephemeral_targets_and_buffers(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
    ) {
        let views: Vec<_> = self
            .sets
            .iter()
            .flat_map(|e| e.binding_entries.iter())
            .filter_map(|group| match group {
                BindingEntry::StorageTexture {
                    view,
                    state:
                        StorageTextureState::Target {
                            persistent: false,
                            user_provided_view,
                            ..
                        },
                    ..
                } => Some(user_provided_view.as_ref().unwrap_or(view)),
                BindingEntry::StorageTexture {
                    view,
                    state:
                        StorageTextureState::Relay {
                            persistent: false, ..
                        },
                    ..
                } => Some(view),
                _ => None,
            })
            .collect();

        for ephemeral_view in views {
            command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Clear Texture Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ephemeral_view,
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

    pub fn unload_texture(&mut self, var: &str) -> bool {
        if self.private_textures.contains(var) {
            return false;
        }
        let Some(addr) = self.lookup_table.get(var) else {
            return false;
        };
        self.sets
            .get_mut(addr.set)
            .is_some_and(|set| set.unload_texture(addr))
    }

    pub fn immediate_bytes(&self) -> Option<&[u8]> {
        match self.immediates.as_ref() {
            Some(ImmediateData::UtilityBlock { backing }) => Some(bytes_of(backing)),
            Some(ImmediateData::Struct { backing, .. }) => Some(backing.as_slice()),
            None => None,
        }
    }

    pub fn format(&self) -> TextureFormat {
        self.format
    }

    pub fn load_texture(
        &mut self,
        var_name: &str,
        desc: TextureDesc<'_>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let TextureDesc {
            width,
            height,
            stride,
            data,
            format,
        } = desc;

        let Some(addr) = self.lookup_table.get(var_name).copied() else {
            return;
        };

        let is_tex_input = self
            .sets
            .get_mut(addr.set)
            .and_then(|s| s.get_mut(var_name, &addr))
            .and_then(|mut t| t.texture_status())
            .is_some();

        if !is_tex_input {
            return;
        }

        let existing_matches = self.get_texture(var_name).is_some_and(|t| {
            t.height() == height && t.width() == width && t.format() == format
        });

        if !existing_matches {
            let mut tex_desc = txtr_desc(width, height);
            tex_desc.format = format;
            let tex = device.create_texture(&tex_desc);
            self.set_texture(var_name, tex);
        }

        let Some(texture) = self.get_texture(var_name) else {
            return;
        };

        let block_size = texture
            .format()
            .block_copy_size(Some(wgpu::TextureAspect::All))
            .unwrap_or(4);

        queue.write_texture(
            texture.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: stride.or(Some(width * block_size)),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn global_data_mut(&mut self) -> &mut GlobalData {
        &mut self.utility_block_data
    }

    pub fn override_texture_view_with_tex(&mut self, name: &str, new_tex: &wgpu::Texture) -> bool {
        let tex_view = new_tex.create_view(&default_view_desc(new_tex.format()));
        let width = new_tex.width();
        let height = new_tex.height();

        let Some(addr) = self.lookup_table.get(name) else {
            return false;
        };

        self.sets
            .get_mut(addr.set)
            .is_some_and(|set| set.override_texture_view(height, width, addr, tex_view))
    }

    pub fn set_texture(&mut self, name: &str, tex: wgpu::Texture) -> bool {
        let Some(addr) = self.lookup_table.get(name) else {
            return false;
        };
        if let Some(set) = self.sets.get_mut(addr.set) {
            let out = set.set_texture(addr, tex);
            if out {
                set.needs_rebind = true;
            }
            out
        } else {
            false
        }
    }

    pub fn get_texture(&self, name: &str) -> Option<&wgpu::Texture> {
        for group in self.sets.iter().flat_map(|e| e.binding_entries.iter()) {
            if let BindingEntry::StorageTexture {
                name: targ_name,
                tex,
                ..
            } = group
            {
                if targ_name == name {
                    return Some(tex);
                }
            }
        }
        let addr = self.lookup_table.get(name)?;
        self.sets.get(addr.set)?.get_texture(addr)
    }

    pub fn set_pass_index(&mut self, index: usize, enc: &mut wgpu::CommandEncoder) {
        self.utility_block_data.pass_index = index as u32;
        if let Some(ImmediateData::UtilityBlock { backing }) = self.immediates.as_mut() {
            backing.pass_index = index as u32;
        }

        if let Some(addr) = self.utility_block_addr {
            if let Some(BindingEntry::UtilityUniformBlock {
                backing, buffer, ..
            }) = self
                .sets
                .get_mut(addr.set)
                .and_then(|set| set.binding_entries.get_mut(addr.binding))
            {
                backing.pass_index = index as u32;
                enc.copy_buffer_to_buffer(
                    &self.pass_indices,
                    index as u64 * 4,
                    buffer,
                    bytemuck::offset_of!(GlobalData, pass_index) as u64,
                    std::mem::size_of::<u32>() as u64,
                );
            }
        }
    }

    pub fn get_input_mut(&mut self, name: &str) -> Option<MutInput<'_>> {
        if let Some(ImmediateData::Struct { inputs, .. }) = self.immediates.as_mut() {
            if let Some(i) = inputs.get_mut(name) {
                return Some(i.into());
            }
        }
        let addr = self.lookup_table.get(name)?;
        let set = self.sets.get_mut(addr.set)?;
        set.get_mut(name, addr)
    }

    pub fn get_input(&self, name: &str) -> Option<&InputType> {
        if let Some(ImmediateData::Struct { inputs, .. }) = self.immediates.as_ref() {
            if let Some(i) = inputs.get(name) {
                return Some(i);
            }
        }
        let addr = self.lookup_table.get(name)?;
        let set = self.sets.get(addr.set)?;
        set.get(name, addr)
    }

    pub fn iter_custom_uniforms_mut(&mut self) -> impl Iterator<Item = (&String, MutInput<'_>)> {
        let imm = if let Some(ImmediateData::Struct { inputs, .. }) = self.immediates.as_mut() {
            Some(Box::new(inputs.iter_mut().map(|(k, v)| (k, v.into())))
                as Box<dyn Iterator<Item = _>>)
        } else {
            None
        };

        let private = &self.private_textures;
        let lookup = &self.lookup_table;

        self.sets
            .iter_mut()
            .flat_map(|b| b.binding_entries.iter_mut())
            .filter_map(|entry| match entry {
                BindingEntry::UniformBlock { inputs, .. } => {
                    let iter = inputs.iter_mut().filter_map(|(k, v)| {
                        if !matches!(v, InputType::RawBytes(_)) && lookup.contains_key(k) {
                            Some((k, v.into()))
                        } else {
                            None
                        }
                    });
                    Some(Box::new(iter) as Box<dyn Iterator<Item = _>>)
                }
                BindingEntry::Texture { input, name, .. } => {
                    if private.contains(name) {
                        None
                    } else {
                        Some(Box::new(std::iter::once((&*name, input.into())))
                            as Box<dyn Iterator<Item = _>>)
                    }
                }
                _ => None,
            })
            .chain(imm)
            .flatten()
    }

    pub fn iter_custom_uniforms(&self) -> impl Iterator<Item = (&String, &InputType)> {
        let imm = if let Some(ImmediateData::Struct { inputs, .. }) = self.immediates.as_ref() {
            Some(Box::new(inputs.iter()) as Box<dyn Iterator<Item = _>>)
        } else {
            None
        };

        let private = &self.private_textures;
        let lookup = &self.lookup_table;

        self.sets
            .iter()
            .flat_map(|b| b.binding_entries.iter())
            .filter_map(|entry| match entry {
                BindingEntry::UniformBlock { inputs, .. } => {
                    let iter = inputs.iter().filter(|(k, v)| {
                        !matches!(v, InputType::RawBytes(_)) && lookup.contains_key(*k)
                    });
                    Some(Box::new(iter) as Box<dyn Iterator<Item = _>>)
                }
                BindingEntry::Texture { input, name, .. } => {
                    if private.contains(name) {
                        None
                    } else {
                        Some(Box::new(std::iter::once((name, input)))
                            as Box<dyn Iterator<Item = _>>)
                    }
                }
                _ => None,
            })
            .chain(imm)
            .flatten()
    }

    pub fn iter_sets(&self) -> impl Iterator<Item = (u32, &wgpu::BindGroup)> {
        self.sets.iter().map(|set| (set.set, &set.bind_group))
    }
}

pub fn txtr_desc(width: u32, height: u32) -> wgpu::TextureDescriptor<'static> {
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
        format: TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

pub fn storage_desc(
    width: u32,
    height: u32,
    fmt: TextureFormat,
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
        format: fmt,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

fn resize_texture(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    old_tex: &wgpu::Texture,
    target_width: u32,
    target_height: u32,
) -> Option<wgpu::Texture> {
    if target_width == old_tex.width() && target_height == old_tex.height() {
        return None;
    }

    let new_desc = storage_desc(target_width, target_height, old_tex.format());
    let new_tex = device.create_texture(&new_desc);

    encoder.copy_texture_to_texture(
        old_tex.as_image_copy(),
        new_tex.as_image_copy(),
        wgpu::Extent3d {
            width: old_tex.width().min(target_width),
            height: old_tex.height().min(target_height),
            depth_or_array_layers: 1,
        },
    );

    Some(new_tex)
}
