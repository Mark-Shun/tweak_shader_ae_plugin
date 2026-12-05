@group(0) @binding(0) var input_tex: texture_2d<u32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let argb_u15 = textureLoad(input_tex, vec2<i32>(gid.xy), 0);
    // AE 16-bpc uses [A, R, G, B] in range [0..32768]
    let rgba = vec4<f32>(argb_u15.yzwx) / 32768.0;
    textureStore(output_tex, vec2<i32>(gid.xy), rgba);
}
