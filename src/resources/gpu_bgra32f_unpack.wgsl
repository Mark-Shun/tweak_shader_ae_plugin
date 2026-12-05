struct Params {
    width: u32,
    height: u32,
    stride_pixels: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bgra_buf: array<vec4<f32>>;
@group(0) @binding(2) var rgba_tex: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.stride_pixels + gid.x;
    let bgra = bgra_buf[idx];
    // AE GPU_BGRA128 is [B, G, R, A] -> [R, G, B, A]
    textureStore(rgba_tex, vec2<i32>(gid.xy), bgra.zyxw);
}
