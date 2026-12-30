use super::ICT;

#[derive(Clone, Copy)]
pub(super) struct Levels {
    pub shift: [i32; 3],
    pub precision: u8,
}

pub(super) trait RowSample: Copy {
    fn plain(sample: i32, precision: u8) -> Self;
    fn transformed<const COMPONENT: usize>(rgb: [i32; 3], precision: u8) -> Self;
    fn transform_blocks(_: &[u8], _: usize, _: Levels, _: &mut [Self]) -> usize {
        0
    }
}

#[inline(always)]
fn reversible<const COMPONENT: usize>([r, g, b]: [i32; 3]) -> i32 {
    match COMPONENT {
        0 => (r + 2 * g + b) >> 2,
        1 => b - g,
        _ => r - g,
    }
}

impl RowSample for i16 {
    #[inline(always)]
    fn plain(sample: i32, _: u8) -> i16 {
        sample as i16
    }

    #[inline(always)]
    fn transformed<const COMPONENT: usize>(rgb: [i32; 3], _: u8) -> i16 {
        reversible::<COMPONENT>(rgb) as i16
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn transform_blocks(rgb: &[u8], component: usize, levels: Levels, out: &mut [i16]) -> usize {
        match crate::decode::simd::vectors() {
            // SAFETY: `vectors` is true only where the processor has AVX2 or NEON.
            true => unsafe { blocks::reversible(rgb, component, levels.shift, out) },
            false => 0,
        }
    }
}

impl RowSample for i32 {
    #[inline(always)]
    fn plain(sample: i32, _: u8) -> i32 {
        sample
    }

    #[inline(always)]
    fn transformed<const COMPONENT: usize>(rgb: [i32; 3], _: u8) -> i32 {
        reversible::<COMPONENT>(rgb)
    }
}

impl RowSample for f32 {
    #[inline(always)]
    fn plain(sample: i32, _: u8) -> f32 {
        sample as f32
    }

    #[inline(always)]
    fn transformed<const COMPONENT: usize>([r, g, b]: [i32; 3], _: u8) -> f32 {
        let k = ICT[COMPONENT];
        k[0] * r as f32 + k[1] * g as f32 + k[2] * b as f32
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn transform_blocks(rgb: &[u8], component: usize, levels: Levels, out: &mut [f32]) -> usize {
        match crate::decode::simd::vectors() {
            // SAFETY: `vectors` is true only where the processor has AVX2 or NEON.
            true => unsafe { blocks::irreversible(rgb, component, levels.shift, out) },
            false => 0,
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod blocks {
    use super::super::fixed97::Fixed97;
    use super::{ICT, Levels};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn separate(rgb: &[u8; 48]) -> [__m128i; 3] {
        let parts = rgb.as_chunks::<16>().0;
        // SAFETY: each part holds 16 bytes.
        let [a, b, c] = [0, 1, 2].map(|k| unsafe { _mm_loadu_si128(parts[k].as_ptr().cast()) });
        let every_third = [
            _mm_setr_epi8(-1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1),
            _mm_setr_epi8(0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0),
            _mm_setr_epi8(0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0),
        ];
        // bytes of one component are three apart, so two blends gather its 16 bytes out of order
        let gather = |from_b: usize, from_c: usize| {
            let a_and_b = _mm_blendv_epi8(a, b, every_third[from_b]);
            _mm_blendv_epi8(a_and_b, c, every_third[from_c])
        };
        [
            _mm_shuffle_epi8(
                gather(2, 1),
                _mm_setr_epi8(0, 3, 6, 9, 12, 15, 2, 5, 8, 11, 14, 1, 4, 7, 10, 13),
            ),
            _mm_shuffle_epi8(
                gather(0, 2),
                _mm_setr_epi8(1, 4, 7, 10, 13, 0, 3, 6, 9, 12, 15, 2, 5, 8, 11, 14),
            ),
            _mm_shuffle_epi8(
                gather(1, 0),
                _mm_setr_epi8(2, 5, 8, 11, 14, 1, 4, 7, 10, 13, 0, 3, 6, 9, 12, 15),
            ),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn reversible(
        rgb: &[u8],
        component: usize,
        shift: [i32; 3],
        out: &mut [i16],
    ) -> usize {
        let shift = shift.map(|s| _mm256_set1_epi16(s as i16));
        let blocks = rgb
            .as_chunks::<48>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<16>().0);
        let done = 16 * blocks.len();
        for (block, out) in blocks {
            let planes = separate(block);
            let [r, g, b] =
                [0, 1, 2].map(|k| _mm256_sub_epi16(_mm256_cvtepu8_epi16(planes[k]), shift[k]));
            let v = match component {
                0 => {
                    let sum = _mm256_add_epi16(_mm256_add_epi16(r, _mm256_slli_epi16::<1>(g)), b);
                    _mm256_srai_epi16::<2>(sum)
                }
                1 => _mm256_sub_epi16(b, g),
                _ => _mm256_sub_epi16(r, g),
            };
            // SAFETY: `out` holds 16 values.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
        }
        done
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn irreversible(
        rgb: &[u8],
        component: usize,
        shift: [i32; 3],
        out: &mut [f32],
    ) -> usize {
        let shift = shift.map(|s| _mm256_set1_epi32(s));
        let k = ICT[component].map(|k| _mm256_set1_ps(k));
        let blocks = rgb
            .as_chunks::<48>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<16>().0);
        let done = 16 * blocks.len();
        for (block, out) in blocks {
            let planes = separate(block);
            let upper = planes.map(|plane| _mm_unpackhi_epi64(plane, plane));
            for (half, out) in [planes, upper].iter().zip(out.as_chunks_mut::<8>().0) {
                let weighted: [__m256; 3] = std::array::from_fn(|c| {
                    let sample = _mm256_sub_epi32(_mm256_cvtepu8_epi32(half[c]), shift[c]);
                    _mm256_mul_ps(k[c], _mm256_cvtepi32_ps(sample))
                });
                let sum = _mm256_add_ps(_mm256_add_ps(weighted[0], weighted[1]), weighted[2]);
                // SAFETY: `out` holds 8 values.
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sum) };
            }
        }
        done
    }

    #[target_feature(enable = "avx2")]
    pub(in crate::encode) fn fixed(
        rgb: &[u8],
        coefficients: &[i16; 3],
        levels: Levels,
        out: &mut [Fixed97],
    ) -> usize {
        let shift = levels.shift.map(|s| _mm256_set1_epi16(s as i16));
        let k = coefficients.map(|k| _mm256_set1_epi16(k));
        let to_15_bits = _mm_cvtsi32_si128(15 - i32::from(levels.precision));
        let blocks = rgb
            .as_chunks::<48>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<16>().0);
        let done = 16 * blocks.len();
        for (block, out) in blocks {
            let planes = separate(block);
            let [r, g, b] = [0, 1, 2].map(|c| {
                let sample = _mm256_sub_epi16(_mm256_cvtepu8_epi16(planes[c]), shift[c]);
                _mm256_mulhrs_epi16(_mm256_sll_epi16(sample, to_15_bits), k[c])
            });
            let sum = _mm256_add_epi16(_mm256_add_epi16(r, g), b);
            let one = _mm256_set1_epi16(1);
            let is_odd = _mm256_and_si256(_mm256_srai_epi16::<2>(sum), one);
            let rounding = _mm256_add_epi16(is_odd, one);
            let v = _mm256_srai_epi16::<2>(_mm256_add_epi16(sum, rounding));
            // SAFETY: `out` has 16 values.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
        }
        done
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) mod blocks {
    use super::super::fixed97::Fixed97;
    use super::{ICT, Levels};
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) fn reversible(
        rgb: &[u8],
        component: usize,
        shift: [i32; 3],
        out: &mut [i16],
    ) -> usize {
        let shift = shift.map(|s| vdupq_n_s16(s as i16));
        let blocks = rgb
            .as_chunks::<24>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0);
        let done = 8 * blocks.len();
        for (block, out) in blocks {
            // SAFETY: `block` holds 24 bytes.
            let planes = unsafe { vld3_u8(block.as_ptr()) };
            let widen = |plane, s| vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(plane)), s);
            let r = widen(planes.0, shift[0]);
            let g = widen(planes.1, shift[1]);
            let b = widen(planes.2, shift[2]);
            let v = match component {
                0 => vshrq_n_s16::<2>(vaddq_s16(vaddq_s16(r, vshlq_n_s16::<1>(g)), b)),
                1 => vsubq_s16(b, g),
                _ => vsubq_s16(r, g),
            };
            // SAFETY: `out` holds 8 values.
            unsafe { vst1q_s16(out.as_mut_ptr(), v) };
        }
        done
    }

    #[target_feature(enable = "neon")]
    pub(super) fn irreversible(
        rgb: &[u8],
        component: usize,
        shift: [i32; 3],
        out: &mut [f32],
    ) -> usize {
        let shift = shift.map(|s| vdupq_n_s16(s as i16));
        let k = ICT[component].map(|k| vdupq_n_f32(k));
        let blocks = rgb
            .as_chunks::<24>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0);
        let done = 8 * blocks.len();
        for (block, out) in blocks {
            // SAFETY: `block` holds 24 bytes.
            let planes = unsafe { vld3_u8(block.as_ptr()) };
            let weigh = |plane, c: usize| {
                let sample = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(plane)), shift[c]);
                let low = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sample)));
                let high = vcvtq_f32_s32(vmovl_high_s16(sample));
                [vmulq_f32(k[c], low), vmulq_f32(k[c], high)]
            };
            let (r, g, b) = (weigh(planes.0, 0), weigh(planes.1, 1), weigh(planes.2, 2));
            for (half, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let sum = vaddq_f32(vaddq_f32(r[half], g[half]), b[half]);
                // SAFETY: `out` holds 4 values.
                unsafe { vst1q_f32(out.as_mut_ptr(), sum) };
            }
        }
        done
    }

    #[target_feature(enable = "neon")]
    pub(in crate::encode) fn fixed(
        rgb: &[u8],
        coefficients: &[i16; 3],
        levels: Levels,
        out: &mut [Fixed97],
    ) -> usize {
        let to_15_bits = vdupq_n_s16(15 - i16::from(levels.precision));
        let blocks = rgb
            .as_chunks::<24>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<8>().0);
        let done = 8 * blocks.len();
        for (block, out) in blocks {
            // SAFETY: `block` has 24 bytes.
            let planes = unsafe { vld3_u8(block.as_ptr()) };
            let weigh = |plane, c: usize| {
                let shift = vdupq_n_s16(levels.shift[c] as i16);
                let sample = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(plane)), shift);
                vqrdmulhq_n_s16(vshlq_s16(sample, to_15_bits), coefficients[c])
            };
            let sum = vaddq_s16(
                vaddq_s16(weigh(planes.0, 0), weigh(planes.1, 1)),
                weigh(planes.2, 2),
            );
            let one = vdupq_n_s16(1);
            let rounding = vaddq_s16(vandq_s16(vshrq_n_s16::<2>(sum), one), one);
            let v = vshrq_n_s16::<2>(vaddq_s16(sum, rounding));
            // SAFETY: `out` has 8 values.
            unsafe { vst1q_s16(out.as_mut_ptr().cast(), v) };
        }
        done
    }
}

#[derive(Clone, Copy)]
pub(super) struct Interleaved<'a> {
    pub bytes: &'a [u8],
    pub component_count: usize,
    pub sample_bytes: usize,
}

#[inline(always)]
pub(super) fn component_row<T: RowSample>(
    pixels: Interleaved,
    component: usize,
    levels: Levels,
    transform: bool,
    out: &mut [T],
) {
    let bytes = pixels.bytes;
    match (pixels.component_count, pixels.sample_bytes) {
        (1, 1) => {
            for (o, &v) in out.iter_mut().zip(bytes) {
                *o = T::plain(i32::from(v) - levels.shift[0], levels.precision);
            }
        }
        (1, 2) => {
            for (o, &v) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = T::plain(
                    i32::from(u16::from_be_bytes(v)) - levels.shift[0],
                    levels.precision,
                );
            }
        }
        (3, 1) => {
            let done = match transform {
                true => T::transform_blocks(bytes, component, levels, out),
                false => 0,
            };
            let rgb = bytes[3 * done..].as_chunks::<3>().0.iter();
            let rgb = rgb.map(
                #[inline(always)]
                |v| v.map(i32::from),
            );
            rgb_row(rgb, component, levels, transform, &mut out[done..]);
        }
        (3, 2) => {
            let rgb = bytes.as_chunks::<6>().0.iter();
            let rgb = rgb.map(
                #[inline(always)]
                |&[r0, r1, g0, g1, b0, b1]| {
                    [[r0, r1], [g0, g1], [b0, b1]].map(|v| i32::from(u16::from_be_bytes(v)))
                },
            );
            rgb_row(rgb, component, levels, transform, out);
        }
        other => unreachable!("interleaved rows of {other:?} components and bytes"),
    }
}

#[inline(always)]
fn rgb_row<T: RowSample>(
    rgb: impl Iterator<Item = [i32; 3]>,
    component: usize,
    levels: Levels,
    transform: bool,
    out: &mut [T],
) {
    let pixels = out.iter_mut().zip(rgb);
    let shifted = pixels.map(
        #[inline(always)]
        |(o, [r, g, b])| {
            (
                o,
                [
                    r - levels.shift[0],
                    g - levels.shift[1],
                    b - levels.shift[2],
                ],
            )
        },
    );
    match (transform, component) {
        (false, k) => shifted.for_each(
            #[inline(always)]
            |(o, v)| *o = T::plain(v[k], levels.precision),
        ),
        (true, 0) => shifted.for_each(
            #[inline(always)]
            |(o, v)| *o = T::transformed::<0>(v, levels.precision),
        ),
        (true, 1) => shifted.for_each(
            #[inline(always)]
            |(o, v)| *o = T::transformed::<1>(v, levels.precision),
        ),
        (true, _) => shifted.for_each(
            #[inline(always)]
            |(o, v)| *o = T::transformed::<2>(v, levels.precision),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_each_layout_give_the_transformed_component() {
        let samples: Vec<[i32; 3]> = (0..203)
            .map(|i| [i * 37 % 256, i * 91 % 256, i * 53 % 256])
            .collect();
        let shift = [128, 100, 7];
        let levels = Levels {
            shift,
            precision: 8,
        };
        for (component_count, sample_bytes) in [(1, 1), (1, 2), (3, 1), (3, 2)] {
            let mut bytes = Vec::new();
            for sample in samples.iter().flat_map(|s| &s[..component_count]) {
                bytes.extend_from_slice(&(*sample as u16).to_be_bytes()[2 - sample_bytes..]);
            }
            let pixels = Interleaved {
                bytes: &bytes,
                component_count,
                sample_bytes,
            };
            for component in 0..component_count {
                let transform = component_count == 3;
                let (mut plain, mut short) = ([0i16; 203], [0i16; 203]);
                let (mut whole, mut float) = ([0i32; 203], [0f32; 203]);
                crate::decode::simd::wide(|| {
                    component_row(pixels, component, levels, false, &mut plain);
                    component_row(pixels, component, levels, transform, &mut short);
                    component_row(pixels, component, levels, transform, &mut whole);
                    component_row(pixels, component, levels, transform, &mut float);
                });
                for (i, s) in samples.iter().enumerate() {
                    let [r, g, b] = std::array::from_fn(|k| s[k] - shift[k]);
                    let own = [r, g, b][component];
                    assert_eq!(i32::from(plain[i]), own);
                    let (rct, ict) = match transform {
                        true => (
                            [(r + 2 * g + b).div_euclid(4), b - g, r - g][component],
                            ICT[component][0] * r as f32
                                + ICT[component][1] * g as f32
                                + ICT[component][2] * b as f32,
                        ),
                        false => (own, own as f32),
                    };
                    assert_eq!((whole[i], float[i]), (rct, ict), "pixel {i}");
                    assert_eq!(i32::from(short[i]), rct, "pixel {i}");
                }
            }
        }
    }
}
