use super::{Coefficients, Convolution};
#[cfg(not(feature = "rayon"))]
use crate::compat::Vec;
use crate::convolution::optimisations::Normalizer16;
use crate::convolution::vertical_u8::vert_convolution_u8;
use crate::pixels::U8x4;
use crate::{CpuExtensions, ImageView, ImageViewMut};

#[cfg(target_arch = "x86_64")]
mod avx2;
mod native;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod sse4;
#[cfg(target_arch = "wasm32")]
mod wasm32;

type P = U8x4;

impl Convolution for P {
    #[cfg(not(feature = "rayon"))]
    fn vertical_first(
        src_view: &impl ImageView<Pixel = Self>,
        dst_view: &mut impl ImageViewMut<Pixel = Self>,
        mut horiz_coeffs: Coefficients,
        vert_coeffs: Coefficients,
        buffer: &mut Vec<u8>,
        cpu_extensions: CpuExtensions,
    ) {
        let x_first = horiz_coeffs.min_bound_start();
        let temp_width = horiz_coeffs.max_bound_end() - x_first;
        for bound in &mut horiz_coeffs.bounds {
            bound.start -= x_first;
        }
        let dst_width = dst_view.width();
        // Quantize once for the entire image so the fixed-point precision
        // does not depend on which rows happen to share a band.
        let horizontal = Normalizer16::new(horiz_coeffs);
        let vertical = Normalizer16::new(vert_coeffs);
        // Bound the intermediate to 1 MiB at a source width of 8192 pixels.
        const BAND_ROWS: usize = 32;
        let mut top = 0;
        for band in vertical.into_bands(BAND_ROWS) {
            let height = band.chunks_len() as u32;
            let mut temp = crate::resizer::get_temp_image_from_buffer(buffer, temp_width, height);
            vert_convolution_u8(src_view, &mut temp, x_first, &band, cpu_extensions);
            let mut dst =
                crate::images::TypedCroppedImageMut::from_ref(dst_view, 0, top, dst_width, height)
                    .unwrap();
            horiz_convolution(&temp, &mut dst, 0, &horizontal, cpu_extensions);
            top += height;
        }
    }

    fn horiz_convolution(
        src_view: &impl ImageView<Pixel = Self>,
        dst_view: &mut impl ImageViewMut<Pixel = Self>,
        offset: u32,
        coeffs: Coefficients,
        cpu_extensions: CpuExtensions,
    ) {
        debug_assert!(src_view.height() - offset >= dst_view.height());

        let normalizer = Normalizer16::new(coeffs);
        let normalizer_ref = &normalizer;

        try_process_in_threads_h! {
            horiz_convolution(
                src_view,
                dst_view,
                offset,
                normalizer_ref,
                cpu_extensions,
            );
        }
    }

    fn vert_convolution(
        src_view: &impl ImageView<Pixel = Self>,
        dst_view: &mut impl ImageViewMut<Pixel = Self>,
        offset: u32,
        coeffs: Coefficients,
        cpu_extensions: CpuExtensions,
    ) {
        debug_assert!(src_view.width() - offset >= dst_view.width());

        let normalizer = Normalizer16::new(coeffs);
        let normalizer_ref = &normalizer;

        try_process_in_threads_v! {
            vert_convolution_u8(
                src_view,
                dst_view,
                offset,
                normalizer_ref,
                cpu_extensions,
            );
        }
    }
}

fn horiz_convolution(
    src_view: &impl ImageView<Pixel = P>,
    dst_view: &mut impl ImageViewMut<Pixel = P>,
    offset: u32,
    normalizer: &Normalizer16,
    cpu_extensions: CpuExtensions,
) {
    match cpu_extensions {
        #[cfg(target_arch = "x86_64")]
        CpuExtensions::Avx2 => avx2::horiz_convolution(src_view, dst_view, offset, normalizer),
        #[cfg(target_arch = "x86_64")]
        CpuExtensions::Sse4_1 => sse4::horiz_convolution(src_view, dst_view, offset, normalizer),
        #[cfg(target_arch = "aarch64")]
        CpuExtensions::Neon => neon::horiz_convolution(src_view, dst_view, offset, normalizer),
        #[cfg(target_arch = "wasm32")]
        CpuExtensions::Simd128 => wasm32::horiz_convolution(src_view, dst_view, offset, normalizer),
        _ => native::horiz_convolution(src_view, dst_view, offset, normalizer),
    }
}
