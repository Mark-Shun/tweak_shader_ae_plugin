#version 450

#pragma tweak_shader(version=1.0)
#pragma utility_block(ShaderInputs)
#pragma input(audio, name="iChannel0")
#pragma sampler(name="audio_sampler", linear, clamp)
#pragma input(audio_band, name="bass", band="bass")
#pragma input(audio_band, name="mid", band="mid")
#pragma input(audio_band, name="treble", band="treble")
#pragma input(float, name="palette_shift", default=0.15, min=0.0, max=1.0)
#pragma input(float, name="glow", default=1.1, min=0.2, max=3.0)
#pragma input(float, name="ring_count", default=5.0, min=1.0, max=12.0)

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

layout(set = 0, binding = 1) uniform texture2D iChannel0;
layout(set = 0, binding = 2) uniform sampler audio_sampler;

layout(set = 0, binding = 3) uniform CustomInputs {
    float bass;
    float mid;
    float treble;
    float palette_shift;
    float glow;
    float ring_count;
};

layout(location = 0) out vec4 out_color;

vec3 cosine_palette(float t) {
    vec3 a = vec3(0.5, 0.5, 0.5);
    vec3 b = vec3(0.5, 0.5, 0.5);
    vec3 c = vec3(1.0, 1.0, 1.0);
    vec3 d = vec3(0.0, 0.33, 0.67) + palette_shift;
    return a + b * cos(6.28318 * (c * t + d));
}

void main() {
    vec2 res = max(resolution.xy, vec2(1.0));
    vec2 uv = (gl_FragCoord.xy - 0.5 * res) / min(res.x, res.y);
    float r = length(uv);
    float angle = atan(uv.y, uv.x);
    float norm_angle = (angle + 3.14159265) / 6.2831853;

    // Sample FFT magnitude row (row 0 = 0.25) and time-domain waveform (row 1 = 0.75).
    float fft_val = texture(sampler2D(iChannel0, audio_sampler), vec2(fract(norm_angle * 2.0), 0.25)).r;
    float wave_val = texture(sampler2D(iChannel0, audio_sampler), vec2(gl_FragCoord.x / res.x, 0.75)).r - 0.5;

    float radius_warp = 0.26 + 0.14 * fft_val + 0.12 * bass;
    float ring_wave = abs(sin((r - radius_warp) * ring_count * 3.14159 - time * 1.8));
    float ring_glow = pow(clamp(1.0 - ring_wave, 0.0, 1.0), 6.0) * (0.4 + glow * (0.6 + mid));

    float scope_line = smoothstep(0.04, 0.0, abs(uv.y - wave_val * (0.35 + treble * 0.4)));

    vec3 col = cosine_palette(r * 0.65 + time * 0.12 + fft_val * 0.35) * ring_glow;
    col += cosine_palette(norm_angle + time * 0.25 + 0.3) * scope_line * (0.35 + treble);
    col *= exp(-r * 0.65);

    out_color = vec4(col, clamp(max(max(col.r, col.g), col.b), 0.0, 1.0));
}
