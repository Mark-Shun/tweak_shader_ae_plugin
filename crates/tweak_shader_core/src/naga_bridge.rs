use crate::input_type::{InputType, RawBytes, TextureStatus};
use crate::parsing::{Document, SamplerDesc};
use std::num::NonZeroU32;
use wgpu::naga::{self, AddressSpace, FastHashMap, FastIndexMap, StorageAccess, StructMember};
use wgpu::{ShaderStages, TextureFormat};

pub use crate::uniforms::{
    DEFAULT_SAMPLER, Error, GlobalData, ImmediateTemplate, SetTemplate, StorageTextureKind,
    TemplateBinding,
};

pub fn texture_fmt(fmt: &naga::StorageFormat) -> TextureFormat {
    match fmt {
        naga::StorageFormat::R8Unorm => TextureFormat::R8Unorm,
        naga::StorageFormat::R8Snorm => TextureFormat::R8Snorm,
        naga::StorageFormat::R8Uint => TextureFormat::R8Uint,
        naga::StorageFormat::R8Sint => TextureFormat::R8Sint,
        naga::StorageFormat::R16Uint => TextureFormat::R16Uint,
        naga::StorageFormat::R16Sint => TextureFormat::R16Sint,
        naga::StorageFormat::R16Float => TextureFormat::R16Float,
        naga::StorageFormat::Rg8Unorm => TextureFormat::Rg8Unorm,
        naga::StorageFormat::Rg8Snorm => TextureFormat::Rg8Snorm,
        naga::StorageFormat::Rg8Uint => TextureFormat::Rg8Uint,
        naga::StorageFormat::Rg8Sint => TextureFormat::Rg8Sint,
        naga::StorageFormat::R32Uint => TextureFormat::R32Uint,
        naga::StorageFormat::R32Sint => TextureFormat::R32Sint,
        naga::StorageFormat::R32Float => TextureFormat::R32Float,
        naga::StorageFormat::Rg16Uint => TextureFormat::Rg16Uint,
        naga::StorageFormat::Rg16Sint => TextureFormat::Rg16Sint,
        naga::StorageFormat::Rg16Float => TextureFormat::Rg16Float,
        naga::StorageFormat::Rgba8Unorm => TextureFormat::Rgba8Unorm,
        naga::StorageFormat::Rgba8Snorm => TextureFormat::Rgba8Snorm,
        naga::StorageFormat::Rgba8Uint => TextureFormat::Rgba8Uint,
        naga::StorageFormat::Rgba8Sint => TextureFormat::Rgba8Sint,
        naga::StorageFormat::Rgb10a2Unorm => TextureFormat::Rgb10a2Unorm,
        naga::StorageFormat::Rg32Uint => TextureFormat::Rg32Uint,
        naga::StorageFormat::Rg32Sint => TextureFormat::Rg32Sint,
        naga::StorageFormat::Rg32Float => TextureFormat::Rg32Float,
        naga::StorageFormat::Rgba16Uint => TextureFormat::Rgba16Uint,
        naga::StorageFormat::Rgba16Sint => TextureFormat::Rgba16Sint,
        naga::StorageFormat::Rgba16Float => TextureFormat::Rgba16Float,
        naga::StorageFormat::Rgba32Uint => TextureFormat::Rgba32Uint,
        naga::StorageFormat::Rgba32Sint => TextureFormat::Rgba32Sint,
        naga::StorageFormat::Rgba32Float => TextureFormat::Rgba32Float,
        naga::StorageFormat::R16Unorm => TextureFormat::R16Unorm,
        naga::StorageFormat::R16Snorm => TextureFormat::R16Snorm,
        naga::StorageFormat::Rg16Unorm => TextureFormat::Rg16Unorm,
        naga::StorageFormat::Rg16Snorm => TextureFormat::Rg16Snorm,
        naga::StorageFormat::Rgba16Unorm => TextureFormat::Rgba16Unorm,
        naga::StorageFormat::Rgba16Snorm => TextureFormat::Rgba16Snorm,
        naga::StorageFormat::Bgra8Unorm => TextureFormat::Bgra8Unorm,
        naga::StorageFormat::Rgb10a2Uint => TextureFormat::Rgb10a2Uint,
        naga::StorageFormat::Rg11b10Ufloat => TextureFormat::Rg11b10Ufloat,
        naga::StorageFormat::R64Uint => TextureFormat::R64Uint,
    }
}

pub fn storage_access(access: &StorageAccess) -> wgpu::StorageTextureAccess {
    let r = access.contains(StorageAccess::LOAD);
    let w = access.contains(StorageAccess::STORE);
    match (r, w) {
        (true, true) => wgpu::StorageTextureAccess::ReadWrite,
        (false, true) => wgpu::StorageTextureAccess::WriteOnly,
        (false | true, false) => wgpu::StorageTextureAccess::ReadOnly,
    }
}

pub fn sample_kind(scalar: &naga::ScalarKind, format: &TextureFormat) -> wgpu::TextureSampleType {
    match scalar {
        naga::ScalarKind::Sint => wgpu::TextureSampleType::Sint,
        naga::ScalarKind::Uint => wgpu::TextureSampleType::Uint,
        naga::ScalarKind::Float => wgpu::TextureSampleType::Float {
            filterable: !matches!(format, TextureFormat::Rgba32Float),
        },
        naga::ScalarKind::Bool => wgpu::TextureSampleType::Uint,
        naga::ScalarKind::AbstractInt | naga::ScalarKind::AbstractFloat => unreachable!(),
    }
}

pub fn image_dim(dim: &naga::ImageDimension) -> Result<wgpu::TextureViewDimension, Error> {
    match dim {
        naga::ImageDimension::D2 => Ok(wgpu::TextureViewDimension::D2),
        _ => Err(Error::TextureDimension),
    }
}

pub fn work_groups_from_naga(module: &naga::Module, entry_name: &str) -> [u32; 3] {
    module
        .entry_points
        .iter()
        .find(|e| e.name == entry_name)
        .or_else(|| module.entry_points.first())
        .map(|e| e.workgroup_size)
        .unwrap_or([1, 1, 1])
}

pub fn image_entry_from_naga(
    class: &naga::ImageClass,
    dim: &naga::ImageDimension,
    arrayed: bool,
    binding: u32,
    format: &TextureFormat,
) -> Result<wgpu::BindGroupLayoutEntry, Error> {
    let count = if arrayed { NonZeroU32::new(1) } else { None };
    let out = match class {
        naga::ImageClass::Sampled { kind, multi } => wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Texture {
                sample_type: sample_kind(kind, format),
                view_dimension: image_dim(dim)?,
                multisampled: *multi,
            },
            visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
            binding,
            count,
        },
        naga::ImageClass::Depth { multi } => wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: image_dim(dim)?,
                multisampled: *multi,
            },
            visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
            binding,
            count,
        },
        naga::ImageClass::Storage { format, access } => wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::StorageTexture {
                view_dimension: image_dim(dim)?,
                format: texture_fmt(format),
                access: storage_access(access),
            },
            binding,
            count,
            visibility: ShaderStages::COMPUTE | ShaderStages::FRAGMENT,
        },
        naga::ImageClass::External => wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Texture {
                sample_type: sample_kind(&naga::ScalarKind::Float, format),
                view_dimension: image_dim(dim)?,
                multisampled: false,
            },
            visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
            binding,
            count,
        },
    };
    Ok(out)
}

pub fn build_set_templates(
    module: &naga::Module,
    document: &Document,
    device: &wgpu::Device,
    format: &TextureFormat,
) -> Result<Vec<SetTemplate>, Error> {
    let max_set_index = module
        .global_variables
        .iter()
        .filter_map(|(_, var)| var.binding.as_ref().map(|b| b.group))
        .max()
        .unwrap_or(0);

    let has_any_bindings = module
        .global_variables
        .iter()
        .any(|(_, var)| var.binding.is_some());

    if !has_any_bindings {
        return Ok(vec![]);
    }

    (0..=max_set_index)
        .map(|set| build_single_set_template(set, module, document, device, format))
        .collect()
}

fn build_single_set_template(
    set: u32,
    module: &naga::Module,
    document: &Document,
    device: &wgpu::Device,
    format: &TextureFormat,
) -> Result<SetTemplate, Error> {
    let mut layout_entries = Vec::new();
    let mut bindings = Vec::new();

    for (_, uniform) in module.global_variables.iter() {
        let Some(naga::ResourceBinding { group, binding }) = uniform.binding else {
            continue;
        };

        if group != set {
            continue;
        }

        let ty = module
            .types
            .get_handle(uniform.ty)
            .map_err(|_| Error::Handle)?;

        match &ty.inner {
            naga::TypeInner::Array { .. } => {
                return Err(Error::UnsupportedUniformType(
                    "Uniform arrays are not supported at this time.".into(),
                ));
            }
            naga::TypeInner::Struct { members, span } => {
                let struct_name = ty.name.clone().unwrap_or_default();
                let template = build_struct_template(
                    module,
                    document,
                    *span as usize,
                    &struct_name,
                    binding,
                    members,
                )?;
                bindings.push(template);

                layout_entries.push(wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    visibility: if document.stage == naga::ShaderStage::Compute {
                        ShaderStages::COMPUTE
                    } else {
                        ShaderStages::FRAGMENT
                    },
                    binding,
                    count: None,
                });
            }
            naga::TypeInner::Image {
                dim,
                arrayed,
                class,
            } => {
                let entry = image_entry_from_naga(class, dim, *arrayed, binding, format)?;
                let var_name = uniform.name.clone().unwrap_or_default();

                if let wgpu::BindingType::StorageTexture {
                    format: st_fmt, ..
                } = entry.ty
                {
                    let maybe_target = document.targets.iter().find(|t| t.name == var_name);
                    let maybe_relay = document.relays.iter().find(|r| r.name == var_name);

                    let kind = match (maybe_target, maybe_relay) {
                        (Some(targ), None) => StorageTextureKind::Target {
                            persistent: targ.persistent,
                            width: targ.width,
                            height: targ.height,
                        },
                        (None, Some(relay)) => StorageTextureKind::Relay {
                            persistent: relay.persistent,
                            target: relay.target.clone(),
                            width: relay.width,
                            height: relay.height,
                        },
                        (None, None) => {
                            return Err(Error::TargetValidation(format!(
                                "Storage texture `{var_name}` has no matching #pragma target or #pragma relay"
                            )));
                        }
                        (Some(_), Some(_)) => {
                            return Err(Error::TargetValidation(format!(
                                "Storage texture `{var_name}` referenced in both target and relay"
                            )));
                        }
                    };

                    bindings.push(TemplateBinding::StorageTexture {
                        binding,
                        format: st_fmt,
                        kind,
                        name: var_name,
                    });
                } else {
                    let input = match document.inputs.get(&var_name) {
                        Some(v) if v.is_stored_as_texture() => v.clone(),
                        Some(v) => {
                            return Err(Error::InputTypeErr(format!("{v}"), "image".to_owned()));
                        }
                        None => InputType::Image(TextureStatus::Uninit),
                    };

                    bindings.push(TemplateBinding::Texture {
                        binding,
                        name: var_name,
                        default_input: input,
                    });
                }

                layout_entries.push(entry);
            }
            naga::TypeInner::Sampler { .. } => {
                let var_name = uniform.name.clone().unwrap_or_default();
                let mut samp_desc = DEFAULT_SAMPLER;

                if let Some(config) = document.samplers.iter().find(|e| e.name == var_name) {
                    samp_desc.mag_filter = config.filter_mode;
                    samp_desc.min_filter = config.filter_mode;
                    samp_desc.mipmap_filter = match config.filter_mode {
                        wgpu::FilterMode::Nearest => wgpu::MipmapFilterMode::Nearest,
                        wgpu::FilterMode::Linear => wgpu::MipmapFilterMode::Linear,
                    };
                    samp_desc.address_mode_u = config.clamp_mode;
                    samp_desc.address_mode_v = config.clamp_mode;
                    samp_desc.address_mode_w = config.clamp_mode;
                }

                if matches!(format, TextureFormat::Rgba32Float) {
                    samp_desc.mag_filter = wgpu::FilterMode::Nearest;
                    samp_desc.min_filter = wgpu::FilterMode::Nearest;
                    samp_desc.mipmap_filter = wgpu::MipmapFilterMode::Nearest;
                }

                let sampler = device.create_sampler(&samp_desc);

                bindings.push(TemplateBinding::Sampler {
                    binding,
                    sampler,
                    name: var_name,
                });

                let sampler_type = if matches!(format, TextureFormat::Rgba32Float) {
                    wgpu::SamplerBindingType::NonFiltering
                } else {
                    wgpu::SamplerBindingType::Filtering
                };

                layout_entries.push(wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Sampler(sampler_type),
                    visibility: if document.stage == naga::ShaderStage::Compute {
                        ShaderStages::COMPUTE
                    } else {
                        ShaderStages::FRAGMENT
                    },
                    binding,
                    count: None,
                });
            }
            t => return Err(Error::UnsupportedUniformType(format!("{t:?}"))),
        }
    }

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(&format!("Set {set}")),
        entries: &layout_entries,
    });

    Ok(SetTemplate {
        set,
        bindings,
        layout,
    })
}

fn build_struct_template(
    module: &naga::Module,
    document: &Document,
    padded_size: usize,
    name: &str,
    binding: u32,
    members: &[StructMember],
) -> Result<TemplateBinding, Error> {
    if document
        .utility_block_name
        .as_ref()
        .is_some_and(|util_name| util_name == name)
    {
        let layout = members.iter().filter_map(|member| {
            let ty = module.types.get_handle(member.ty).ok()?;
            Some((ty.inner.clone(), member.offset as usize))
        });
        GlobalData::validate(layout)?;
        return Ok(TemplateBinding::UtilityUniformBlock { binding });
    }

    let (inputs, offsets, align) = reflect_struct_inputs(module, document, members)?;
    Ok(TemplateBinding::UniformBlock {
        padded_size,
        binding,
        inputs,
        offsets,
        align,
    })
}

fn reflect_struct_inputs(
    module: &naga::Module,
    document: &Document,
    members: &[StructMember],
) -> Result<(FastIndexMap<String, InputType>, Vec<usize>, usize), Error> {
    let mut inputs = FastIndexMap::default();
    let mut offsets = Vec::with_capacity(members.len());

    for member in members {
        let name = member.name.clone().unwrap_or_default();
        let ty = module
            .types
            .get_handle(member.ty)
            .map_err(|_| Error::Handle)?;

        if let Some(var) = document.inputs.get(&name) {
            var.validate(&ty.inner)?;
            inputs.insert(name, var.clone());
        } else {
            let input = InputType::RawBytes(RawBytes {
                inner: vec![0; ty.inner.size(module.to_ctx()) as usize],
            });
            inputs.insert(name, input);
        }
        offsets.push(member.offset as usize);
    }

    let align = inputs
        .values()
        .map(|i| match i {
            InputType::Point(_) => std::mem::size_of::<[f32; 4]>(),
            _ => i.as_bytes().len(),
        })
        .max()
        .unwrap_or(0)
        .div_ceil(16)
        * 16;

    Ok((inputs, offsets, align))
}

pub fn build_immediate_template(
    module: &naga::Module,
    document: &Document,
) -> Result<Option<ImmediateTemplate>, Error> {
    let immediates: Vec<_> = module
        .global_variables
        .iter()
        .filter(|(_, var)| var.space == AddressSpace::Immediate)
        .collect();

    let (_, immediate_var) = match immediates.as_slice() {
        [one] => one,
        [] => return Ok(None),
        _ => return Err(Error::MultiplePushConstants),
    };

    let imm_type = module
        .types
        .get_handle(immediate_var.ty)
        .map_err(|_| Error::Handle)?;

    let naga::TypeInner::Struct { members, span } = &imm_type.inner else {
        return Err(Error::PushConstantOutSideOfBlock);
    };

    if document
        .utility_block_name
        .as_ref()
        .is_some_and(|util_name| *util_name == imm_type.name.clone().unwrap_or_default())
    {
        let layout = members.iter().filter_map(|member| {
            let ty = module.types.get_handle(member.ty).ok()?;
            Some((ty.inner.clone(), member.offset as usize))
        });
        GlobalData::validate(layout)?;
        Ok(Some(ImmediateTemplate::UtilityBlock))
    } else {
        let (inputs, offsets, _align) = reflect_struct_inputs(module, document, members)?;
        Ok(Some(ImmediateTemplate::Struct {
            span: *span as usize,
            inputs,
            offsets,
        }))
    }
}

pub fn validate_document_against_templates(
    document: &Document,
    sets: &[SetTemplate],
    immediates: Option<&ImmediateTemplate>,
    format: &TextureFormat,
) -> Result<(), Error> {
    if document.stage == naga::ShaderStage::Compute {
        if let Some(i) = document
            .passes
            .iter()
            .position(|pass| !pass.is_compute_compatible())
        {
            return Err(Error::ComputePass(i));
        }
    }

    let missing_input: Vec<_> = document
        .inputs
        .keys()
        .filter(|key| {
            let in_imm = matches!(
                immediates,
                Some(ImmediateTemplate::Struct { inputs, .. }) if inputs.contains_key(*key)
            );
            let in_sets = sets.iter().any(|set| {
                set.bindings.iter().any(|b| match b {
                    TemplateBinding::UniformBlock { inputs, .. } => inputs.contains_key(*key),
                    TemplateBinding::Texture { name, .. } => name == *key,
                    _ => false,
                })
            });
            !in_imm && !in_sets
        })
        .cloned()
        .collect();

    if !missing_input.is_empty() {
        return Err(Error::MissingInput(missing_input));
    }

    let missing_targets: Vec<_> = document
        .targets
        .iter()
        .filter(|target| {
            !sets.iter().any(|set| {
                set.bindings.iter().any(|entry| {
                    matches!(
                        entry,
                        TemplateBinding::StorageTexture { name, .. } if *name == target.name
                    )
                })
            })
        })
        .map(|t| t.name.clone())
        .collect();

    if !missing_targets.is_empty() {
        return Err(Error::MissingTarget(missing_targets));
    }

    let mismatch_targets: Vec<_> = sets
        .iter()
        .flat_map(|s| s.bindings.iter())
        .filter_map(|b| match b {
            TemplateBinding::StorageTexture {
                format: st_fmt,
                name,
                kind: StorageTextureKind::Target { .. },
                ..
            } if st_fmt != format => Some((*st_fmt, name.clone())),
            _ => None,
        })
        .collect();

    if !mismatch_targets.is_empty() {
        return Err(Error::TargetFormatMismatch(mismatch_targets, *format));
    }

    let has_util_set = sets.iter().any(|s| {
        s.bindings
            .iter()
            .any(|b| matches!(b, TemplateBinding::UtilityUniformBlock { .. }))
    });
    let has_util_imm = matches!(immediates, Some(ImmediateTemplate::UtilityBlock));

    if let Some(ref util_name) = document.utility_block_name {
        if !has_util_set && !has_util_imm {
            return Err(Error::UtilityBlockMissing(util_name.clone()));
        }
    }

    Ok(())
}

/// Helper struct unused externally; keeps unused warnings away.
#[allow(dead_code)]
fn _unused_check(_: &FastHashMap<String, SamplerDesc>) {}
