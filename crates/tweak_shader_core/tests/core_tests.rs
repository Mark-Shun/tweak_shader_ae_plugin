use std::sync::Arc;
use tweak_shader_core::input_type::{AudioBandKind, InputType};
use tweak_shader_core::parsing::{ShaderLanguage, parse_document};
use tweak_shader_core::wgpu::{self, TextureFormat};
use tweak_shader_core::{CompiledShader, Error, PipelineCache, RenderInstance};

fn create_test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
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

    let adapter_limits = adapter.limits();
    let mut required_limits = wgpu::Limits::default().using_resolution(adapter_limits.clone());
    required_limits.max_immediate_size = adapter_limits.max_immediate_size.min(256);
    required_limits.max_storage_textures_per_shader_stage =
        adapter_limits.max_storage_textures_per_shader_stage.min(4);
    required_limits.max_buffer_size = adapter_limits.max_buffer_size;
    required_limits.max_storage_buffer_binding_size =
        adapter_limits.max_storage_buffer_binding_size;
    required_limits.max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d;

    let mut required_features = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    if adapter.features().contains(wgpu::Features::IMMEDIATES) {
        required_features |= wgpu::Features::IMMEDIATES;
    }

    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tweak_shader_core test device"),
        required_features,
        required_limits,
        memory_hints: Default::default(),
        experimental_features: Default::default(),
        trace: Default::default(),
        default_queue: Default::default(),
    }))
    .ok()
}

fn render_test_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    instance: &mut RenderInstance,
    width: u32,
    height: u32,
    format: TextureFormat,
    is_compute: bool,
) -> Vec<u8> {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    if is_compute {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());

    let bpp = format.block_copy_size(Some(wgpu::TextureAspect::All)).unwrap();
    let unaligned_row = width * bpp;
    let aligned_row = (unaligned_row + 255) & !255;

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (aligned_row * height) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    instance.update_resolution([width as f32, height as f32]);
    instance.update_time(1.25);

    let mut enc = device.create_command_encoder(&Default::default());
    instance.encode_render(queue, device, &mut enc, view, width, height);
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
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
    queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    let mapped = slice.get_mapped_range().expect("map read range");
    let mut out = Vec::with_capacity((unaligned_row * height) as usize);
    for row in mapped.chunks(aligned_row as usize) {
        out.extend_from_slice(&row[..unaligned_row as usize]);
    }
    drop(mapped);
    staging.unmap();
    out
}

#[test]
fn parse_standard_and_audio_pragmas() {
    let src = r#"
        //#pragma language("wgsl")
        #pragma stage("fragment")
        #pragma utility_block(ShaderInputs)
        #pragma input(float, name=speed, default=1.0, min=0.0, max=5.0)
        #pragma input(int, name="mode", default=0, values=[0, 1], labels=["A", "B"])
        #pragma input(bool, name=enabled, default=true)
        #pragma input(point, name=center, default=[0.5, 0.5], min=[0.0, 0.0], max=[1.0, 1.0])
        #pragma input(color, name=tint, default=[1.0, 0.2, 0.3, 1.0])
        #pragma input(image, name=bg_tex)
        #pragma input(audio, name=audio_tex)
        #pragma input(audio_band, name=bass, band="bass")
        #pragma input(audio_band, name=sub, min_hz=20.0, max_hz=60.0)
        #pragma sampler(name=samp, linear, mirror)
        #pragma pass(0, persistent, target="buf_a", width=256, height=256)
    "#;

    let doc = parse_document(src).expect("parse failed");
    assert_eq!(doc.language, Some(ShaderLanguage::Wgsl));
    assert_eq!(doc.utility_block_name.as_deref(), Some("ShaderInputs"));
    assert_eq!(doc.passes.len(), 1);
    assert_eq!(doc.samplers.len(), 1);
    assert_eq!(doc.inputs.len(), 9);
    let ordered_keys: Vec<&str> = doc.inputs.keys().map(String::as_str).collect();
    assert_eq!(
        ordered_keys,
        vec![
            "speed",
            "mode",
            "enabled",
            "center",
            "tint",
            "bg_tex",
            "audio_tex",
            "bass",
            "sub"
        ]
    );

    assert!(matches!(
        doc.inputs.get("audio_tex"),
        Some(InputType::AudioTexture(_))
    ));
    assert!(doc.inputs.get("audio_tex").unwrap().is_stored_as_texture());
    assert!(!doc.inputs.get("audio_tex").unwrap().is_user_image_input());
    assert!(doc.inputs.get("bg_tex").unwrap().is_user_image_input());

    match doc.inputs.get("bass") {
        Some(InputType::AudioBand(b)) => assert_eq!(b.kind, AudioBandKind::Bass),
        other => panic!("expected AudioBand, got {other:?}"),
    }
    match doc.inputs.get("sub") {
        Some(InputType::AudioBand(b)) => assert_eq!(
            b.kind,
            AudioBandKind::CustomHz {
                min_hz: 20.0,
                max_hz: 60.0
            }
        ),
        other => panic!("expected CustomHz AudioBand, got {other:?}"),
    }
}

#[test]
fn headless_gpu_compile_and_render_existing_shaders() {
    let Some((device, queue)) = create_test_device() else {
        eprintln!("Skipping GPU test: no compatible wgpu adapter available");
        return;
    };

    let deep_sea = include_str!("../../../../Xbio - Deep Sea/deep_sea_tweak_shader.glsl");
    let heart_beats =
        include_str!("../../../../Noztol - Heart Beats/noztol_heart_beats_tweak_shader.glsl");
    let twister = include_str!("../../../example_shaders/twister.fs");
    let hello_compute = include_str!("../../../example_shaders/hello_compute.glsl");
    let error_fs = include_str!("../../../src/resources/error.fs");

    let cache = PipelineCache::new();

    for (name, src, fmt) in [
        ("deep_sea_u8", deep_sea, TextureFormat::Rgba8Unorm),
        ("deep_sea_f16", deep_sea, TextureFormat::Rgba16Float),
        ("deep_sea_f32", deep_sea, TextureFormat::Rgba32Float),
        ("heart_beats_u8", heart_beats, TextureFormat::Rgba8Unorm),
        ("twister_u8", twister, TextureFormat::Rgba8Unorm),
        ("hello_compute_u8", hello_compute, TextureFormat::Rgba8Unorm),
        ("error_fs_u8", error_fs, TextureFormat::Rgba8Unorm),
    ] {
        let compiled = cache
            .get_or_compile(src, fmt, None, &device)
            .unwrap_or_else(|e| panic!("failed to compile {name}: {e}"));
        let mut instance = RenderInstance::from_compiled(Arc::clone(&compiled), &device, &queue);
        let bytes = render_test_frame(&device, &queue, &mut instance, 64, 64, fmt, compiled.is_compute());
        assert!(!bytes.is_empty(), "{name} rendered empty output");
        if name == "deep_sea_u8" {
            assert!(bytes.iter().any(|&b| b != 0), "deep_sea produced all zeros");
        }
    }
}

#[test]
fn headless_gpu_wgsl_shader_and_pipeline_cache_arc_sharing() {
    let Some((device, queue)) = create_test_device() else {
        return;
    };

    let wgsl_src = r#"
//#pragma language("wgsl")
//#pragma utility_block(ShaderInputs)
struct ShaderInputs {
    time: f32,
    time_delta: f32,
    frame_rate: f32,
    frame_index: u32,
    mouse: vec4<f32>,
    date: vec4<f32>,
    resolution: vec3<f32>,
    pass_index: u32,
};
var<immediate> u: ShaderInputs;

//#pragma input(audio_band, name="bass", band="bass")
struct CustomInputs {
    bass: f32,
};
@group(0) @binding(1) var<uniform> custom: CustomInputs;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / u.resolution.xy;
    return vec4<f32>(uv.x, uv.y, clamp(custom.bass, 0.0, 1.0), 1.0);
}
"#;

    let cache = Arc::new(PipelineCache::new());
    let a = cache
        .get_or_compile(wgsl_src, TextureFormat::Rgba8Unorm, None, &device)
        .expect("wgsl compile failed");
    let b = cache
        .get_or_compile(wgsl_src, TextureFormat::Rgba8Unorm, None, &device)
        .expect("wgsl cache hit failed");
    assert!(Arc::ptr_eq(&a, &b), "PipelineCache should return identical Arc");

    let mut inst = RenderInstance::from_compiled(a, &device, &queue);
    if let Some((_, band)) = inst.iter_audio_band_inputs_mut().next() {
        band.value.current = 0.75;
    }
    let out = render_test_frame(&device, &queue, &mut inst, 32, 32, TextureFormat::Rgba8Unorm, false);
    assert_eq!(out.len(), 32 * 32 * 4);
    // Blue channel should reflect bass = 0.75 (~191)
    assert!((out[2] as i32 - 191).abs() <= 2, "expected blue ~191, got {}", out[2]);
}

#[test]
fn invalid_shader_returns_diagnostics_without_panicking() {
    let Some((device, _)) = create_test_device() else {
        return;
    };

    let bad_glsl = r#"
layout(location = 0) out vec4 out_color;
void main() {
    out_color = undefined_symbol;
}
"#;

    let err = CompiledShader::compile(bad_glsl, TextureFormat::Rgba8Unorm, None, &device)
        .expect_err("expected compile error");
    match err {
        Error::ShaderCompilationFailed { display, errors } => {
            assert!(!display.is_empty());
            assert!(!errors.is_empty());
            assert!(errors[0].location.line >= 1);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn headless_gpu_example_audio_glsl_and_abstract_wgsl() {
    let Some((device, queue)) = create_test_device() else {
        return;
    };

    let cache = PipelineCache::new();
    let audio_glsl = include_str!("../../../example_shaders/audio_reactive_spectrum.glsl");
    let plasma_wgsl = include_str!("../../../example_shaders/abstract_plasma.wgsl");

    let compiled_glsl = cache
        .get_or_compile(audio_glsl, TextureFormat::Rgba8Unorm, None, &device)
        .expect("audio_reactive_spectrum.glsl compile failed");
    let mut glsl_inst = RenderInstance::from_compiled(compiled_glsl, &device, &queue);
    let audio_bytes = vec![180u8; 512 * 2 * 4];
    glsl_inst.load_texture(
        "iChannel0",
        tweak_shader_core::TextureDesc {
            width: 512,
            height: 2,
            stride: None,
            data: &audio_bytes,
            format: TextureFormat::Rgba8Unorm,
        },
        &device,
        &queue,
    );
    for (_, band) in glsl_inst.iter_audio_band_inputs_mut() {
        band.value.current = 0.65;
    }
    let glsl_out = render_test_frame(
        &device,
        &queue,
        &mut glsl_inst,
        64,
        64,
        TextureFormat::Rgba8Unorm,
        false,
    );
    assert_eq!(glsl_out.len(), 64 * 64 * 4);
    assert!(
        glsl_out.iter().any(|&b| b != 0),
        "audio_reactive_spectrum rendered all zeros"
    );

    let compiled_wgsl = cache
        .get_or_compile(plasma_wgsl, TextureFormat::Rgba8Unorm, None, &device)
        .expect("abstract_plasma.wgsl compile failed");
    let mut wgsl_inst = RenderInstance::from_compiled(compiled_wgsl, &device, &queue);
    for (_, band) in wgsl_inst.iter_audio_band_inputs_mut() {
        band.value.current = 0.5;
    }
    let wgsl_out = render_test_frame(
        &device,
        &queue,
        &mut wgsl_inst,
        64,
        64,
        TextureFormat::Rgba8Unorm,
        false,
    );
    assert_eq!(wgsl_out.len(), 64 * 64 * 4);
    assert!(
        wgsl_out.iter().any(|&b| b != 0),
        "abstract_plasma rendered all zeros"
    );
}

#[test]
fn parse_and_evaluate_show_if_visibility_conditions() {
    let src = r#"
        #pragma input(int, name="mode", default=0, values=[0, 1, 2], labels=["A", "B", "C"])
        #pragma input(bool, name="subject_only", default=true)
        #pragma input(float, name="b_or_c", default=1.0, show_if="mode==1,2")
        #pragma input(float, name="not_a_and_subject", default=0.5, show_if="mode!=0 && subject_only==true")
    "#;
    let doc = parse_document(src).expect("show_if parse failed");
    assert_eq!(doc.input_visibility.len(), 2);

    let b_or_c = doc.input_visibility.get("b_or_c").unwrap();
    assert!(!b_or_c.evaluate(|k| match k {
        "mode" => Some(0),
        _ => None,
    }));
    assert!(b_or_c.evaluate(|k| match k {
        "mode" => Some(1),
        _ => None,
    }));
    assert!(b_or_c.evaluate(|k| match k {
        "mode" => Some(2),
        _ => None,
    }));

    let combo = doc.input_visibility.get("not_a_and_subject").unwrap();
    assert!(!combo.evaluate(|k| match k {
        "mode" => Some(0),
        "subject_only" => Some(1),
        _ => None,
    }));
    assert!(!combo.evaluate(|k| match k {
        "mode" => Some(2),
        "subject_only" => Some(0),
        _ => None,
    }));
    assert!(combo.evaluate(|k| match k {
        "mode" => Some(2),
        "subject_only" => Some(1),
        _ => None,
    }));
    // Unknown driver fails open so broken refs never hide UI permanently
    assert!(combo.evaluate(|_| None));
}
