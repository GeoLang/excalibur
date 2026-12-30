use super::colour::RowSample;
use super::dwt::{Lift, split};
use super::stream::{Chain, Narrow, Quantiser, Slab};
use super::{ICT, Samples, band_gain};
use crate::decode::dwt::{ALPHA, BETA, DELTA, GAMMA, K, Lifting};
use crate::decode::fixed::{mulhrs, q15};
use crate::decode::geom::{Band, Orientation};

const RANGE_BITS: u32 = 13;
const MOST_PRECISION: u8 = 10;
// 15 of 16 samples are in the finest two levels, rounding in deeper ones adds as much noise
const LEVELS: usize = 2;
// 8-bit images at quality 98 have this many and lose 0.2 dB to rounding, finer steps lose more
const LEAST_VALUES_PER_STEP: f64 = 3.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub(super) struct Fixed97(pub i16);

fn value_of_one(precision: u8, orientation: Orientation) -> f64 {
    let sample = 1.0 / f64::from(1u32 << (RANGE_BITS - u32::from(precision)));
    match orientation {
        Orientation::Ll => sample,
        Orientation::Hl | Orientation::Lh => 2.0 * sample,
        Orientation::Hh => 2.0 * K * K * sample,
    }
}

pub(super) fn fits(slab: &Slab, precision: u8, delta: &[f64]) -> bool {
    let mut fine_bands =
        (slab.window.iter().flat_map(|r| &r.bands)).filter(|band| band.level as usize <= LEVELS);
    slab.window.len() > 1
        && precision <= MOST_PRECISION
        && slab.is_regular()
        && fine_bands.all(|band| {
            let least = LEAST_VALUES_PER_STEP * value_of_one(precision, band.orientation);
            delta[band.index] >= least && sixteenths(band, precision, delta).is_some()
        })
}

fn largest_in_steps(band: &Band, precision: u8, delta: &[f64]) -> f64 {
    let top = 2f64.powi(i32::from(precision) - 1);
    let largest = band_gain(band) * top + (2 << band.level) as f64;
    largest * (1.0 / delta[band.index])
}

pub(super) fn sixteenths(band: &Band, precision: u8, delta: &[f64]) -> Option<Quantiser> {
    let inverse_step = 1.0 / delta[band.index];
    (largest_in_steps(band, precision, delta) < 2047.0)
        .then_some(Quantiser::Sixteenths { inverse_step })
}

pub(super) fn whole_steps(band: &Band, precision: u8, delta: &[f64]) -> Option<Quantiser> {
    let inverse_step = 1.0 / delta[band.index];
    (largest_in_steps(band, precision, delta) < 32767.0)
        .then_some(Quantiser::WholeSteps { inverse_step })
}

pub(super) fn chain(
    slab: &Slab,
    precision: u8,
    quantiser: impl Fn(&Band) -> Option<Quantiser> + Copy,
) -> Chain<Fixed97> {
    let mut chain = Chain::split(
        slab,
        |rows: Vec<Fixed97>, unit| {
            Samples::Float(rows.iter().map(|v| f32::from(v.0) * unit as f32).collect())
        },
        |rows, unit| Samples::Float(rows.into_iter().map(|v| v * unit as f32).collect()),
        LEVELS,
    );
    chain.scale(quantiser, |band| value_of_one(precision, band.orientation));
    chain.scale_deeper(quantiser, |_| value_of_one(precision, Orientation::Ll));
    chain
}

const NARROW_LOW: i16 = q15(1.0 / (K * K));

const HALVED: [i16; 4] = [
    q15(ALPHA / 2.0),
    q15(4.0 * BETA),
    q15(GAMMA / 2.0),
    q15(2.0 * DELTA),
];
const WHOLE: [i16; 4] = [q15(ALPHA + 1.0), q15(2.0 * BETA), q15(GAMMA), q15(DELTA)];

#[inline(always)]
fn half(x: i16) -> i16 {
    x.wrapping_add(x >> 1 & 1) >> 1
}

#[inline(always)]
fn quarter(x: i16) -> i16 {
    (x + 1 + (x >> 2 & 1)) >> 2
}

#[inline(always)]
fn average(a: i16, b: i16) -> i16 {
    // ties go to the even number, rounding them one way moves the mean of the low bands
    let below = (a >> 1) + (b >> 1) + (a & b & 1);
    below + ((a ^ b) & below & 1)
}

#[inline(always)]
fn step<const HALVES: bool, const STEP: usize>(x: Fixed97, a: Fixed97, b: Fixed97) -> Fixed97 {
    let (Fixed97(x), Fixed97(a), Fixed97(b)) = (x, a, b);
    let coefficient = if HALVES { HALVED[STEP] } else { WHOLE[STEP] };
    let sum = match STEP {
        1 => average(a, b),
        _ => a.wrapping_add(b),
    };
    let x = match (STEP, HALVES) {
        (0, true) => half(x),
        (0, false) => x.wrapping_sub(sum),
        _ => x,
    };
    Fixed97(x.wrapping_add(mulhrs(sum, coefficient)))
}

#[inline(always)]
fn rows<const HALVES: bool, const STEP: usize>(x: &mut [Fixed97], a: &[Fixed97], b: &[Fixed97]) {
    let count = x.len();
    let (a, b) = (&a[..count], &b[..count]);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let done = match crate::decode::simd::vectors() {
        // SAFETY: `vectors` is true only where the processor has AVX2 or NEON.
        true => unsafe { vectors::rows::<HALVES, STEP>(x, a, b) },
        false => 0,
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0;
    for ((x, &a), &b) in x[done..].iter_mut().zip(&a[done..]).zip(&b[done..]) {
        *x = step::<HALVES, STEP>(*x, a, b);
    }
}

#[inline(always)]
fn lift<const HALVES: bool, const STEP: usize>(x: &mut [Fixed97], other: &[Fixed97], p: usize) {
    let last = other.len() - 1;
    let first = 1 - p;
    let end = (other.len() - p).clamp(first, x.len().max(first));
    for i in (0..first.min(x.len())).chain(end..x.len()) {
        let (a, b) = ((i + p).saturating_sub(1).min(last), (i + p).min(last));
        let (a, b) = match (i + p, i + p > last) {
            (0, _) => (b, b),
            (_, true) => (a, a),
            _ => (a, b),
        };
        x[i] = step::<HALVES, STEP>(x[i], other[a], other[b]);
    }
    if first < end {
        let inner = &mut x[first..end];
        rows::<HALVES, STEP>(inner, &other[first + p - 1..], &other[first + p..]);
    }
}

#[inline(always)]
fn along<const HALVES: bool>(lo: &mut [Fixed97], hi: &mut [Fixed97], p: usize) {
    lift::<HALVES, 0>(hi, lo, 1 - p);
    lift::<HALVES, 1>(lo, hi, p);
    lift::<HALVES, 2>(hi, lo, 1 - p);
    lift::<HALVES, 3>(lo, hi, p);
}

#[inline(always)]
fn scale_low(row: &mut [Fixed97]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let done = match crate::decode::simd::vectors() {
        // SAFETY: `vectors` is true only where the processor has AVX2 or NEON.
        true => unsafe { vectors::multiply(row, NARROW_LOW) },
        false => 0,
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0;
    for v in &mut row[done..] {
        v.0 = mulhrs(v.0, NARROW_LOW);
    }
}

#[inline(always)]
fn separate(row: &[Fixed97], px: usize, lo: &mut Vec<Fixed97>, hi: &mut Vec<Fixed97>) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if px == 0 && crate::decode::simd::vectors() {
        lo.resize(row.len().div_ceil(2), Fixed97(0));
        hi.resize(row.len() / 2, Fixed97(0));
        // SAFETY: `vectors` is true only where the processor has AVX2 or NEON.
        let done = unsafe { vectors::separate(row, lo, hi) };
        let rest = row[2 * done..].chunks(2);
        for (i, pair) in rest.enumerate() {
            lo[done + i] = pair[0];
            if let Some(&high) = pair.get(1) {
                hi[done + i] = high;
            }
        }
        return;
    }
    split(row, px, lo, hi);
}

#[cfg(target_arch = "x86_64")]
mod vectors {
    use super::{Fixed97, HALVED, WHOLE};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(v: &[Fixed97; 16]) -> __m256i {
        // SAFETY: `v` has 16 values of 16 bits.
        unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(v: &mut [Fixed97; 16], value: __m256i) {
        // SAFETY: `v` has 16 values of 16 bits.
        unsafe { _mm256_storeu_si256(v.as_mut_ptr().cast(), value) }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rows<const HALVES: bool, const STEP: usize>(
        x: &mut [Fixed97],
        a: &[Fixed97],
        b: &[Fixed97],
    ) -> usize {
        let coefficient = if HALVES { HALVED[STEP] } else { WHOLE[STEP] };
        let (coefficient, one) = (_mm256_set1_epi16(coefficient), _mm256_set1_epi16(1));
        let blocks = x.as_chunks_mut::<16>().0;
        let done = 16 * blocks.len();
        let neighbours = a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0);
        for (block, (a, b)) in blocks.iter_mut().zip(neighbours) {
            let (x, a, b) = (load(block), load(a), load(b));
            let sum = match STEP {
                1 => {
                    let half = _mm256_srai_epi16::<1>(_mm256_xor_si256(a, b));
                    let below = _mm256_add_epi16(_mm256_and_si256(a, b), half);
                    let is_tie = _mm256_and_si256(_mm256_xor_si256(a, b), one);
                    _mm256_add_epi16(below, _mm256_and_si256(is_tie, below))
                }
                _ => _mm256_add_epi16(a, b),
            };
            let x = match (STEP, HALVES) {
                (0, true) => {
                    let is_odd = _mm256_and_si256(_mm256_srai_epi16::<1>(x), one);
                    _mm256_srai_epi16::<1>(_mm256_add_epi16(x, is_odd))
                }
                (0, false) => _mm256_sub_epi16(x, sum),
                _ => x,
            };
            store(
                block,
                _mm256_add_epi16(x, _mm256_mulhrs_epi16(sum, coefficient)),
            );
        }
        done
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn multiply(row: &mut [Fixed97], coefficient: i16) -> usize {
        let blocks = row.as_chunks_mut::<16>().0;
        let done = 16 * blocks.len();
        for block in blocks {
            let v = _mm256_mulhrs_epi16(load(block), _mm256_set1_epi16(coefficient));
            store(block, v);
        }
        done
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn separate(row: &[Fixed97], lo: &mut [Fixed97], hi: &mut [Fixed97]) -> usize {
        let pairs = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3,
            6, 7, 10, 11, 14, 15,
        );
        let blocks = row.as_chunks::<32>().0;
        let outs = (lo.as_chunks_mut::<16>().0.iter_mut()).zip(hi.as_chunks_mut::<16>().0);
        for (block, (lo, hi)) in blocks.iter().zip(outs) {
            let halves = block.as_chunks::<16>().0;
            let [first, second] = [0, 1].map(|k| {
                let sorted = _mm256_shuffle_epi8(load(&halves[k]), pairs);
                _mm256_permute4x64_epi64::<0b11_01_10_00>(sorted)
            });
            store(lo, _mm256_permute2x128_si256::<0x20>(first, second));
            store(hi, _mm256_permute2x128_si256::<0x31>(first, second));
        }
        16 * blocks.len()
    }
}

#[cfg(target_arch = "aarch64")]
mod vectors {
    use super::{Fixed97, HALVED, WHOLE};
    use std::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn load(v: &[Fixed97; 8]) -> int16x8_t {
        // SAFETY: `v` has 8 values of 16 bits.
        unsafe { vld1q_s16(v.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store(v: &mut [Fixed97; 8], value: int16x8_t) {
        // SAFETY: `v` has 8 values of 16 bits.
        unsafe { vst1q_s16(v.as_mut_ptr().cast(), value) }
    }

    #[target_feature(enable = "neon")]
    pub(super) fn rows<const HALVES: bool, const STEP: usize>(
        x: &mut [Fixed97],
        a: &[Fixed97],
        b: &[Fixed97],
    ) -> usize {
        let coefficient = if HALVES { HALVED[STEP] } else { WHOLE[STEP] };
        let one = vdupq_n_s16(1);
        let blocks = x.as_chunks_mut::<8>().0;
        let done = 8 * blocks.len();
        let neighbours = a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0);
        for (block, (a, b)) in blocks.iter_mut().zip(neighbours) {
            let (x, a, b) = (load(block), load(a), load(b));
            let sum = match STEP {
                1 => {
                    let below = vhaddq_s16(a, b);
                    let is_tie = vandq_s16(veorq_s16(a, b), one);
                    vaddq_s16(below, vandq_s16(is_tie, below))
                }
                _ => vaddq_s16(a, b),
            };
            let x = match (STEP, HALVES) {
                (0, true) => {
                    let is_odd = vandq_s16(vshrq_n_s16::<1>(x), one);
                    vshrq_n_s16::<1>(vaddq_s16(x, is_odd))
                }
                (0, false) => vsubq_s16(x, sum),
                _ => x,
            };
            store(block, vaddq_s16(x, vqrdmulhq_n_s16(sum, coefficient)));
        }
        done
    }

    #[target_feature(enable = "neon")]
    pub(super) fn multiply(row: &mut [Fixed97], coefficient: i16) -> usize {
        let blocks = row.as_chunks_mut::<8>().0;
        let done = 8 * blocks.len();
        for block in blocks {
            store(block, vqrdmulhq_n_s16(load(block), coefficient));
        }
        done
    }

    #[target_feature(enable = "neon")]
    pub(super) fn separate(row: &[Fixed97], lo: &mut [Fixed97], hi: &mut [Fixed97]) -> usize {
        let blocks = row.as_chunks::<16>().0;
        let outs = (lo.as_chunks_mut::<8>().0.iter_mut()).zip(hi.as_chunks_mut::<8>().0);
        for (block, (lo, hi)) in blocks.iter().zip(outs) {
            // SAFETY: `block` has 16 values of 16 bits.
            let halves = unsafe { vld2q_s16(block.as_ptr().cast()) };
            store(lo, halves.0);
            store(hi, halves.1);
        }
        8 * blocks.len()
    }
}

impl Lift for Fixed97 {
    type Work = Fixed97;
    const STEPS: usize = 4;

    #[inline(always)]
    fn widen(self) -> Fixed97 {
        self
    }

    #[inline(always)]
    fn narrow(w: Fixed97) -> Fixed97 {
        w
    }

    fn line(_: &mut [Fixed97], _: u32) {
        unreachable!("only regular bands are lifted in 16 bits")
    }

    fn lifting(_: &Lifting, _: &mut [Fixed97], _: u32) {
        unreachable!("only the 9/7 kernel is lifted in 16 bits")
    }

    fn sso(_: &Lifting, _: &mut [Fixed97], _: u32, _: u32) {
        unreachable!("only the 9/7 kernel is lifted in 16 bits")
    }

    #[inline(always)]
    fn vstep(s: usize, x: &mut [Fixed97], a: &[Fixed97], b: &[Fixed97]) {
        match s {
            0 => rows::<true, 0>(x, a, b),
            1 => rows::<true, 1>(x, a, b),
            2 => rows::<true, 2>(x, a, b),
            _ => rows::<true, 3>(x, a, b),
        }
    }

    fn vscale(_: &mut [Fixed97], _: bool) {
        unreachable!("rows are scaled as they are split")
    }

    fn hlift(_: &mut [Fixed97], _: &mut [Fixed97], _: usize) {
        unreachable!("rows are lifted as they are split")
    }

    #[inline(always)]
    fn fused(
        row: &[Fixed97],
        px: usize,
        high: bool,
        lo: &mut Vec<Fixed97>,
        hi: &mut Vec<Fixed97>,
    ) -> bool {
        separate(row, px, lo, hi);
        if high {
            along::<false>(lo, hi, px);
        } else {
            along::<true>(lo, hi, px);
            scale_low(lo);
        }
        true
    }
}

impl Narrow for Fixed97 {
    const NARROW: bool = false;
    type Deep = f32;

    #[inline(always)]
    fn scan(v: &[Fixed97]) -> (f64, bool) {
        let peak = v.iter().fold(0, |peak, v| v.0.unsigned_abs().max(peak));
        (peak.into(), false)
    }

    fn short(_: &[Fixed97], _: &mut Vec<i16>) {
        unreachable!("16-bit 9/7 rows are quantised or kept as floats")
    }

    fn from_short(_: i16) -> Fixed97 {
        unreachable!("16-bit 9/7 rows are quantised or kept as floats")
    }

    #[inline(always)]
    fn deep(v: Fixed97) -> f32 {
        v.0.into()
    }

    #[inline(always)]
    fn quant(v: &[Fixed97], factor: f64, out: &mut Vec<i16>) -> f64 {
        let shift = 15 - factor.log2().floor() as i32;
        let multiplier = (factor * 2f64.powi(shift)).round().min(65535.0) as u16;
        let (before, after) = ((16 - shift).max(0) as u32, (shift - 16).clamp(0, 15) as u32);
        let mut peak = 0u16;
        out.extend(v.iter().map(
            #[inline(always)]
            |&Fixed97(x)| {
                let magnitude = x.unsigned_abs();
                peak = peak.max(magnitude);
                let product = u32::from(magnitude << before) * u32::from(multiplier);
                let quantised = ((product >> 16) as u16 >> after) as i16;
                if x < 0 { -quantised } else { quantised }
            },
        ));
        peak.into()
    }
}

const ICT_Q15: [[i16; 3]; 3] = {
    let mut fixed = [[0; 3]; 3];
    let mut i = 0;
    while i < 9 {
        fixed[i / 3][i % 3] = q15(ICT[i / 3][i % 3] as f64);
        i += 1;
    }
    fixed
};

impl RowSample for Fixed97 {
    #[inline(always)]
    fn plain(sample: i32, precision: u8) -> Fixed97 {
        Fixed97((sample << (RANGE_BITS - u32::from(precision))) as i16)
    }

    #[inline(always)]
    fn transformed<const COMPONENT: usize>(rgb: [i32; 3], precision: u8) -> Fixed97 {
        let k = ICT_Q15[COMPONENT];
        let weigh = |c: usize| mulhrs((rgb[c] << (15 - u32::from(precision))) as i16, k[c]);
        Fixed97(quarter(weigh(0) + weigh(1) + weigh(2)))
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn transform_blocks(
        rgb: &[u8],
        component: usize,
        levels: super::colour::Levels,
        out: &mut [Fixed97],
    ) -> usize {
        match crate::decode::simd::vectors() {
            // SAFETY: `vectors` is true only where the processor has AVX2 or NEON.
            true => unsafe { super::colour::blocks::fixed(rgb, &ICT_Q15[component], levels, out) },
            false => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::dwt::hrow;

    fn floats(row: &[Fixed97]) -> Vec<f32> {
        row.iter().map(|v| f32::from(v.0)).collect()
    }

    #[test]
    fn rows_are_near_the_float_transform_at_the_largest_samples() {
        for width in [2usize, 3, 5, 16, 61, 300] {
            for px in [0, 1] {
                for pattern in 0..3 {
                    let row: Vec<Fixed97> = (0..width)
                        .map(|x| match pattern {
                            0 => Fixed97(if x % 2 == 0 { 4095 } else { -4096 }),
                            1 => Fixed97(-4096),
                            _ => Fixed97(((x * x * 977 + x * 31) % 8192) as i16 - 4096),
                        })
                        .collect();
                    for high in [false, true] {
                        let (mut lo, mut hi) = (Vec::new(), Vec::new());
                        hrow(&row, px, high, &mut lo, &mut hi);
                        let (mut want_lo, mut want_hi) = (Vec::new(), Vec::new());
                        hrow(&floats(&row), px, high, &mut want_lo, &mut want_hi);
                        let k = K as f32;
                        let (low_unit, high_unit) = match high {
                            false => (1.0, 0.5),
                            true => (1.0, 1.0 / (k * k)),
                        };
                        for (got, want) in floats(&lo).iter().zip(&want_lo) {
                            assert!((got - want * low_unit).abs() < 3.0, "{width} {px} {high}");
                        }
                        for (got, want) in floats(&hi).iter().zip(&want_hi) {
                            assert!((got - want * high_unit).abs() < 3.0, "{width} {px} {high}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vector_rows_match_one_value_at_a_time() {
        fn check<const HALVES: bool, const STEP: usize>() {
            let values = |seed: i32| -> Vec<Fixed97> {
                let v = (0..75).map(|i| ((i * 7919 + seed * 104729) % 16001 - 8000) as i16);
                v.map(Fixed97).collect()
            };
            let (x, a, b) = (values(1), values(2), values(3));
            let mut got = x.clone();
            rows::<HALVES, STEP>(&mut got, &a, &b);
            for (i, got) in got.iter().enumerate() {
                assert_eq!(
                    *got,
                    step::<HALVES, STEP>(x[i], a[i], b[i]),
                    "{HALVES} {STEP} {i}"
                );
            }
        }
        check::<true, 0>();
        check::<true, 1>();
        check::<true, 2>();
        check::<true, 3>();
        check::<false, 0>();
        check::<false, 1>();
        check::<false, 2>();
        check::<false, 3>();
    }

    #[test]
    fn quantised_values_are_the_scaled_magnitudes_cut_off() {
        let values: Vec<Fixed97> = (-3000..3000).map(|v| Fixed97(v * 5)).collect();
        for inv in [0.004, 0.0313, 0.0625, 0.11, 0.13] {
            let mut got = Vec::new();
            let peak = Fixed97::quant(&values, 16.0 * inv, &mut got);
            assert_eq!(peak, 15000.0);
            for (v, got) in values.iter().zip(got) {
                let want = f64::from(v.0) * inv * 16.0;
                assert!((f64::from(got) - want.trunc()).abs() <= 1.0, "{v:?} {inv}");
                assert!(f64::from(got).abs() <= want.abs() + 1.0);
            }
        }
    }
}
