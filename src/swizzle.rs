/// Fast CPU channel-order swizzling between After Effects' ARGB pixel layout
/// (`[A, R, G, B]`) and GPU/shader RGBA layout (`[R, G, B, A]`).

/// Converts AE 8-bpc ARGB rows into tightly or strided packed RGBA8 rows.
pub fn argb8_to_rgba8(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    let row_bytes = width * 4;
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        for (sp, dp) in s_row.chunks_exact(4).zip(d_row.chunks_exact_mut(4)) {
            dp[0] = sp[1];
            dp[1] = sp[2];
            dp[2] = sp[3];
            dp[3] = sp[0];
        }
    }
}

/// Converts GPU RGBA8 rows (from mapped staging buffer) into AE 8-bpc ARGB rows inline.
pub fn rgba8_to_argb8(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    let row_bytes = width * 4;
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        for (sp, dp) in s_row.chunks_exact(4).zip(d_row.chunks_exact_mut(4)) {
            dp[0] = sp[3];
            dp[1] = sp[0];
            dp[2] = sp[1];
            dp[3] = sp[2];
        }
    }
}

/// Converts AE 32-bpc float ARGB rows (16 bytes/pixel) into RGBA32F rows.
pub fn argb32f_to_rgba32f(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    let row_bytes = width * 16;
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        for (sp, dp) in s_row.chunks_exact(16).zip(d_row.chunks_exact_mut(16)) {
            dp[0..4].copy_from_slice(&sp[4..8]);
            dp[4..8].copy_from_slice(&sp[8..12]);
            dp[8..12].copy_from_slice(&sp[12..16]);
            dp[12..16].copy_from_slice(&sp[0..4]);
        }
    }
}

/// Converts GPU RGBA32F rows (16 bytes/pixel) into AE 32-bpc float ARGB rows inline.
pub fn rgba32f_to_argb32f(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    let row_bytes = width * 16;
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        for (sp, dp) in s_row.chunks_exact(16).zip(d_row.chunks_exact_mut(16)) {
            dp[0..4].copy_from_slice(&sp[12..16]);
            dp[4..8].copy_from_slice(&sp[0..4]);
            dp[8..12].copy_from_slice(&sp[4..8]);
            dp[12..16].copy_from_slice(&sp[8..12]);
        }
    }
}

/// Straight row copy for formats where swizzle was already handled on the GPU (16-bpc u15).
pub fn copy_rows(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    row_bytes: usize,
    height: usize,
) {
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        d_row.copy_from_slice(s_row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_8bpc_with_strided_padding() {
        let width = 3;
        let height = 2;
        let ae_stride = 16; // 12 bytes pixel + 4 padding
        let gpu_stride = 256; // 256-byte aligned staging buffer

        let mut ae_in = vec![0u8; ae_stride * height];
        // Pixel (0,0): A=255, R=10, G=20, B=30
        ae_in[0..4].copy_from_slice(&[255, 10, 20, 30]);
        // Pixel (2,1): A=128, R=200, G=150, B=50
        ae_in[ae_stride + 8..ae_stride + 12].copy_from_slice(&[128, 200, 150, 50]);

        let mut gpu_buf = vec![0u8; gpu_stride * height];
        argb8_to_rgba8(&ae_in, ae_stride, &mut gpu_buf, gpu_stride, width, height);

        assert_eq!(&gpu_buf[0..4], &[10, 20, 30, 255]);
        assert_eq!(&gpu_buf[gpu_stride + 8..gpu_stride + 12], &[200, 150, 50, 128]);

        let mut ae_out = vec![0u8; ae_stride * height];
        rgba8_to_argb8(&gpu_buf, gpu_stride, &mut ae_out, ae_stride, width, height);

        assert_eq!(&ae_out[0..4], &[255, 10, 20, 30]);
        assert_eq!(&ae_out[ae_stride + 8..ae_stride + 12], &[128, 200, 150, 50]);
    }

    #[test]
    fn roundtrip_32bpc_with_strided_padding() {
        let width = 2;
        let height = 2;
        let ae_stride = 40;
        let gpu_stride = 256;

        let px0: [f32; 4] = [0.75, 0.1, 0.2, 0.3]; // A, R, G, B
        let px1: [f32; 4] = [1.0, 2.5, -0.5, 0.0]; // HDR values preserved

        let mut ae_in = vec![0u8; ae_stride * height];
        ae_in[0..16].copy_from_slice(bytemuck::bytes_of(&px0));
        ae_in[ae_stride + 16..ae_stride + 32].copy_from_slice(bytemuck::bytes_of(&px1));

        let mut gpu_buf = vec![0u8; gpu_stride * height];
        argb32f_to_rgba32f(&ae_in, ae_stride, &mut gpu_buf, gpu_stride, width, height);

        let gpu_px0: [f32; 4] = *bytemuck::from_bytes(&gpu_buf[0..16]);
        assert_eq!(gpu_px0, [0.1, 0.2, 0.3, 0.75]);

        let mut ae_out = vec![0u8; ae_stride * height];
        rgba32f_to_argb32f(&gpu_buf, gpu_stride, &mut ae_out, ae_stride, width, height);

        let out_px0: [f32; 4] = *bytemuck::from_bytes(&ae_out[0..16]);
        let out_px1: [f32; 4] = *bytemuck::from_bytes(&ae_out[ae_stride + 16..ae_stride + 32]);
        assert_eq!(out_px0, px0);
        assert_eq!(out_px1, px1);
    }
}
