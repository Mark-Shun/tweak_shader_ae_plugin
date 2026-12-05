@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba16uint, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let rgba = textureLoad(input_tex, vec2<i32>(gid.xy), 0);
    // Swizzle RGBA -> ARGB and quantize to AE 16-bpc u15 [0..32768]
    let argb = clamp(rgba.wxyz, vec4<f32>(0.0), vec4<f32>(1.0));
    let out_u15 = vec4<u32>(argb * 32768.0 + 0.5);
    textureStore(output_tex, vec2<i32>(gid.xy), min(out_u15, vec4<u32>(32768u)));
}
