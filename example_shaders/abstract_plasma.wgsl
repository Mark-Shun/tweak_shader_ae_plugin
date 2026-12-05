//#pragma language("wgsl")
//#pragma tweak_shader(version=1.0)
//#pragma stage("fragment")
//#pragma utility_block(ShaderInputs)
//#pragma input(audio_band, name="bass", band="bass")
//#pragma input(audio_band, name="treble", band="treble")
//#pragma input(float, name="warp_scale", default=2.2, min=0.2, max=8.0)
//#pragma input(float, name="speed", default=0.8, min=0.0, max=4.0)
//#pragma input(color, name="accent_color", default=[0.2, 0.85, 1.0, 1.0])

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

struct CustomInputs {
    bass: f32,
    treble: f32,
    warp_scale: f32,
    speed: f32,
    accent_color: vec4<f32>,
};
@group(0) @binding(1) var<uniform> custom: CustomInputs;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let res = max(u.resolution.xy, vec2<f32>(1.0, 1.0));
    let uv = (pos.xy - 0.5 * res) / min(res.x, res.y);
    let t = u.time * custom.speed;

    var p = uv * custom.warp_scale;
    p.x += sin(p.y * 1.7 + t) * (0.45 + custom.bass * 0.6);
    p.y += cos(p.x * 1.9 - t * 1.2) * (0.45 + custom.treble * 0.6);

    let pattern = 0.5 + 0.5 * sin(p.x + sin(p.y * 1.4 + t * 0.7));
    let rim = pow(clamp(1.0 - abs(length(uv) - (0.35 + custom.bass * 0.15)), 0.0, 1.0), 4.0);

    let base_col = vec3<f32>(
        0.15 + 0.65 * pattern,
        0.25 + 0.55 * sin(pattern * 3.14159 + t * 0.4) * 0.5 + 0.25,
        0.45 + 0.5 * cos(pattern * 4.0 - t * 0.3)
    );
    let final_col = mix(base_col, custom.accent_color.rgb, clamp(rim * 0.8 + custom.treble * 0.3, 0.0, 1.0));
    return vec4<f32>(clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
