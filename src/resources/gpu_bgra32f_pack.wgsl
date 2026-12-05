struct Params {
    width: u32,
    height: u32,
    stride_pixels: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var rgba_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> bgra_buf: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let rgba = textureLoad(rgba_tex, vec2<i32>(gid.xy), 0);
    let idx = gid.y * params.stride_pixels + gid.x;
    // Shader [R, G, B, A] -> AE GPU_BGRA128 [B, G, R, A]
    bgra_buf[idx] = rgba.zyxw;
}
