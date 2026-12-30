use super::dwt::{Lift, Stream};
use super::{BandData, Samples};
use crate::decode::geom::{Band, Rect, Resolution};
use crate::decode::simd::wide;
use std::sync::{Arc, Mutex};

pub(super) trait Narrow: Lift<Work = Self> {
    const NARROW: bool;
    type Deep: Narrow;
    fn scan(v: &[Self]) -> (f64, bool);
    fn short(v: &[Self], out: &mut Vec<i16>);
    fn from_short(v: i16) -> Self;
    fn deep(v: Self) -> Self::Deep;
    fn quant(_: &[Self], _: f64, _: &mut Vec<i16>) -> f64 {
        unreachable!("only float bands are quantised in their strips")
    }
}

impl Narrow for i16 {
    const NARROW: bool = true;
    type Deep = i32;

    #[inline(always)]
    fn scan(v: &[i16]) -> (f64, bool) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        return unsafe { (pack::scan_i16(v) as f64, true) };
        #[cfg(target_arch = "x86_64")]
        if crate::decode::simd::isa() != crate::decode::simd::Isa::Base {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { (avx2::scan_i16(v) as f64, true) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let m = v.iter().fold(0u16, |m, &x| m.max(x.unsigned_abs()));
            (m as f64, true)
        }
    }

    #[inline(always)]
    fn short(v: &[i16], out: &mut Vec<i16>) {
        out.extend_from_slice(v);
    }

    fn from_short(v: i16) -> i16 {
        v
    }

    fn deep(v: i16) -> i32 {
        v.into()
    }
}

impl Narrow for i32 {
    const NARROW: bool = true;
    type Deep = i32;

    #[inline(always)]
    fn scan(v: &[i32]) -> (f64, bool) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        return unsafe { pack::scan_i32(v) };
        #[cfg(target_arch = "x86_64")]
        if crate::decode::simd::isa() != crate::decode::simd::Isa::Base {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { avx2::scan_i32(v) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let (m, f) = v.iter().fold((0u32, 0i32), |(m, f), &x| {
                (m.max(x.unsigned_abs()), f | (x ^ (x >> 31)))
            });
            (m as f64, f <= i16::MAX as i32)
        }
    }

    #[inline(always)]
    fn short(v: &[i32], out: &mut Vec<i16>) {
        #[cfg(target_arch = "aarch64")]
        {
            let (at, n) = (out.len(), v.len() / 8 * 8);
            out.resize(at + n, 0);
            // SAFETY: NEON is part of every aarch64 target; `out` holds `n` values from `at`.
            unsafe { pack::short_i32(&v[..n], &mut out[at..]) };
            out.extend(v[n..].iter().map(|&x| x as i16));
        }
        #[cfg(target_arch = "x86_64")]
        if crate::decode::simd::isa() != crate::decode::simd::Isa::Base {
            let (at, n) = (out.len(), v.len() / 16 * 16);
            out.resize(at + n, 0);
            // SAFETY: AVX2 was detected; `out` holds `n` values from `at`.
            unsafe { avx2::short_i32(&v[..n], &mut out[at..]) };
            out.extend(v[n..].iter().map(|&x| x as i16));
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        out.extend(v.iter().map(|&x| x as i16));
    }

    fn from_short(v: i16) -> i32 {
        v.into()
    }

    fn deep(v: i32) -> i32 {
        v
    }
}

impl Narrow for f32 {
    const NARROW: bool = false;
    type Deep = f32;

    fn quant(v: &[f32], factor: f64, out: &mut Vec<i16>) -> f64 {
        #[cfg(target_arch = "aarch64")]
        let (v, mut peak) = {
            let (at, n) = (out.len(), v.len() / 4 * 4);
            out.resize(at + n, 0);
            // SAFETY: NEON is part of every aarch64 target; `out` holds `n` values from `at`.
            let peak = unsafe { pack::quant(&v[..n], factor, &mut out[at..]) };
            (&v[n..], peak)
        };
        #[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
        let (v, mut peak) = {
            #[cfg(target_arch = "x86_64")]
            let avx512_q = crate::decode::simd::cap() >= 2
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl");
            #[cfg(target_arch = "x86_64")]
            if avx512_q {
                let (at, n) = (out.len(), v.len() / 8 * 8);
                out.resize(at + n, 0);
                // SAFETY: AVX-512 BW and VL were detected; `out` holds `n` values from `at`.
                let (k, peak) = unsafe { avx512::quant(&v[..n], factor, &mut out[at..]) };
                out.truncate(at + k);
                (&v[k..], peak)
            } else if crate::decode::simd::vectors() {
                let (at, n) = (out.len(), v.len() / 16 * 16);
                out.resize(at + n, 0);
                // SAFETY: `vectors` is true only where the processor has AVX2.
                let (k, peak) = unsafe { avx2::quant(&v[..n], factor, &mut out[at..]) };
                out.truncate(at + k);
                (&v[k..], peak)
            } else if crate::decode::simd::narrow() {
                let (at, n) = (out.len(), v.len() / 4 * 4);
                out.resize(at + n, 0);
                // SAFETY: `narrow` is true only where the processor has SSE4.1 and SSSE3; `out`
                // holds `n` values from `at`.
                let (k, peak) = unsafe { narrow::quant(&v[..n], factor, &mut out[at..]) };
                out.truncate(at + k);
                (&v[k..], peak)
            } else {
                (v, 0f32)
            }
            #[cfg(not(target_arch = "x86_64"))]
            match cfg!(target_feature = "simd128") || crate::decode::simd::narrow() {
                true => {
                    let (at, n) = (out.len(), v.len() / 4 * 4);
                    out.resize(at + n, 0);
                    // SAFETY: simd128 target; `out` holds `n` values from `at`.
                    let (k, peak) = unsafe { narrow::quant(&v[..n], factor, &mut out[at..]) };
                    out.truncate(at + k);
                    (&v[k..], peak)
                }
                false => (v, 0f32),
            }
        };
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            target_feature = "simd128"
        )))]
        let mut peak = 0f32;
        out.extend(v.iter().map(|&x| {
            peak = peak.max(x.abs());
            let q = ((x.abs() as f64) * factor) as u32 as i16;
            if x < 0.0 { -q } else { q }
        }));
        peak as f64
    }

    #[inline(always)]
    fn scan(v: &[f32]) -> (f64, bool) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        return unsafe { (pack::scan_f32(v) as f64, false) };
        #[cfg(target_arch = "x86_64")]
        if crate::decode::simd::isa() != crate::decode::simd::Isa::Base {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { (avx2::scan_f32(v) as f64, false) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        (v.iter().fold(0f32, |m, x| m.max(x.abs())) as f64, false)
    }

    fn short(_: &[f32], _: &mut Vec<i16>) {}

    fn from_short(v: i16) -> f32 {
        v.into()
    }

    fn deep(v: f32) -> f32 {
        v
    }
}

#[cfg(target_arch = "aarch64")]
mod pack {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) fn quant(v: &[f32], factor: f64, out: &mut [i16]) -> f32 {
        let scale = vdupq_n_f64(factor);
        let mut peak = vdupq_n_f32(0.0);
        for (x, o) in v.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<4>().0) {
            // SAFETY: each chunk holds four values.
            unsafe {
                let x = vld1q_f32(x.as_ptr());
                let a = vabsq_f32(x);
                peak = vmaxnmq_f32(peak, a);
                let q = [
                    vcvtq_u64_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(a)), scale)),
                    vcvtq_u64_f64(vmulq_f64(vcvt_high_f64_f32(a), scale)),
                ];
                let q = vcombine_u32(vmovn_u64(q[0]), vmovn_u64(q[1]));
                let q = vreinterpret_s16_u16(vmovn_u32(q));
                let below = vmovn_u32(vcltzq_f32(x));
                vst1_s16(o.as_mut_ptr(), vbsl_s16(below, vneg_s16(q), q));
            }
        }
        vmaxnmvq_f32(peak)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_f32(v: &[f32]) -> f32 {
        let (mut p0, mut p1, mut p2, mut p3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let (chunks, tail) = v.as_chunks::<16>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` holds 16 f32s.
            unsafe {
                p0 = vmaxnmq_f32(p0, vabsq_f32(vld1q_f32(p)));
                p1 = vmaxnmq_f32(p1, vabsq_f32(vld1q_f32(p.add(4))));
                p2 = vmaxnmq_f32(p2, vabsq_f32(vld1q_f32(p.add(8))));
                p3 = vmaxnmq_f32(p3, vabsq_f32(vld1q_f32(p.add(12))));
            }
        }
        let m = vmaxnmq_f32(vmaxnmq_f32(p0, p1), vmaxnmq_f32(p2, p3));
        let mut peak = vmaxnmvq_f32(m);
        for &x in tail {
            peak = peak.max(x.abs());
        }
        peak
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_i16(v: &[i16]) -> u16 {
        let (mut p0, mut p1) = (vdupq_n_u16(0), vdupq_n_u16(0));
        let (chunks, tail) = v.as_chunks::<16>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` holds 16 i16s; wrapping abs of i16::MIN is 0x8000 == 32768u16.
            unsafe {
                p0 = vmaxq_u16(p0, vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(p))));
                p1 = vmaxq_u16(p1, vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(p.add(8)))));
            }
        }
        let mut m = vmaxvq_u16(vmaxq_u16(p0, p1));
        for &x in tail {
            m = m.max(x.unsigned_abs());
        }
        m
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_i32(v: &[i32]) -> (f64, bool) {
        let (mut m0, mut m1) = (vdupq_n_u32(0), vdupq_n_u32(0));
        let (mut f0, mut f1) = (vdupq_n_u32(0), vdupq_n_u32(0));
        let (chunks, tail) = v.as_chunks::<8>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` holds 8 i32s; wrapping abs of i32::MIN is 0x8000_0000u32.
            unsafe {
                let x0 = vld1q_s32(p);
                let x1 = vld1q_s32(p.add(4));
                m0 = vmaxq_u32(m0, vreinterpretq_u32_s32(vabsq_s32(x0)));
                m1 = vmaxq_u32(m1, vreinterpretq_u32_s32(vabsq_s32(x1)));
                let z0 = veorq_s32(x0, vshrq_n_s32::<31>(x0));
                let z1 = veorq_s32(x1, vshrq_n_s32::<31>(x1));
                f0 = vorrq_u32(f0, vreinterpretq_u32_s32(z0));
                f1 = vorrq_u32(f1, vreinterpretq_u32_s32(z1));
            }
        }
        let mut m = vmaxvq_u32(vmaxq_u32(m0, m1));
        let f_lane = vmaxvq_u32(vorrq_u32(f0, f1));
        let mut fits = f_lane <= i16::MAX as u32;
        for &x in tail {
            m = m.max(x.unsigned_abs());
            fits &= (x ^ (x >> 31)) <= i16::MAX as i32;
        }
        (m as f64, fits)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn short_i32(v: &[i32], out: &mut [i16]) {
        for (c, o) in v.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
            let p = c.as_ptr();
            // SAFETY: `c` holds 8 i32s and `o` holds 8 i16s.
            unsafe {
                let x0 = vmovn_s32(vld1q_s32(p));
                let x1 = vmovn_s32(vld1q_s32(p.add(4)));
                vst1q_s16(o.as_mut_ptr(), vcombine_s16(x0, x1));
            }
        }
    }
}

#[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
mod narrow {
    use crate::encode::unit::*;

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    pub(super) unsafe fn quant(v: &[f32], factor: f64, out: &mut [i16]) -> (usize, f32) {
        let (scale, big) = (f64x2_splat(factor), f64x2_splat(2147483648.0));
        let (zero, ones, word) = (u32x4_splat(0), u32x4_splat(!0), u32x4_splat(0xFFFF));
        let (mut peak, mut k) = (zero, 0);
        for (x, o) in v.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<4>().0) {
            // SAFETY: each chunk holds four values.
            unsafe {
                let x = v128_load(x.as_ptr().cast());
                let a = f32x4_abs(x);
                let p = [
                    f64x2_mul(f64x2_promote_low_f32x4(a), scale),
                    f64x2_mul(f64x2_promote_low_f32x4(high_half(a)), scale),
                ];
                let fits = v128_and(f64x2_lt(p[0], big), f64x2_lt(p[1], big));
                if v128_any_true(v128_andnot(ones, fits)) {
                    break;
                }
                peak = f32x4_pmax(peak, a);
                let q = [
                    i32x4_trunc_sat_f64x2_zero(p[0]),
                    i32x4_trunc_sat_f64x2_zero(p[1]),
                ];
                let q = u16x8_narrow_i32x4(v128_and(join_low(q[0], q[1]), word), zero);
                let below = f32x4_lt(x, zero);
                let below = i16x8_narrow_i32x4(below, below);
                store_low(i16x8_sub(v128_xor(q, below), below), o.as_mut_ptr().cast());
            }
            k += 4;
        }
        let mut p = [0f32; 4];
        // SAFETY: the array holds one vector.
        unsafe { v128_store(p.as_mut_ptr().cast(), peak) };
        (k, p.into_iter().fold(0.0, f32::max))
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) fn quant(v: &[f32], factor: f64, out: &mut [i16]) -> (usize, f32) {
        let scale = _mm256_set1_pd(factor);
        let big = _mm256_set1_pd(32768.0);
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        let mut peak = _mm256_setzero_ps();
        let mut done = 0;
        for (x, out) in v
            .as_chunks::<16>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<16>().0)
        {
            let mut fits = _mm256_castsi256_pd(_mm256_set1_epi32(-1));
            let mut largest = peak;
            let quantised = [0, 1].map(
                #[inline(always)]
                |half| {
                    // SAFETY: `x` has 16 values.
                    let x = unsafe { _mm256_loadu_ps(x.as_ptr().add(8 * half)) };
                    let magnitude = _mm256_and_ps(x, abs);
                    largest = _mm256_max_ps(largest, magnitude);
                    let [low, high] = [
                        _mm256_castps256_ps128(magnitude),
                        _mm256_extractf128_ps::<1>(magnitude),
                    ]
                    .map(
                        #[inline(always)]
                        |quarter| {
                            let scaled = _mm256_mul_pd(_mm256_cvtps_pd(quarter), scale);
                            fits = _mm256_and_pd(fits, _mm256_cmp_pd::<_CMP_LT_OQ>(scaled, big));
                            _mm256_cvttpd_epi32(scaled)
                        },
                    );
                    let below =
                        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_setzero_ps()));
                    let words = _mm256_setr_m128i(low, high);
                    _mm256_sub_epi32(_mm256_xor_si256(words, below), below)
                },
            );
            if _mm256_movemask_pd(fits) != 0xF {
                break;
            }
            peak = largest;
            let packed = _mm256_packs_epi32(quantised[0], quantised[1]);
            let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
            // SAFETY: `out` has 32 bytes.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), packed) };
            done += 16;
        }
        let mut peaks = [0f32; 8];
        // SAFETY: `peaks` has 32 bytes.
        unsafe { _mm256_storeu_ps(peaks.as_mut_ptr(), peak) };
        (done, peaks.into_iter().fold(0.0, f32::max))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scan_f32(v: &[f32]) -> f32 {
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let (mut p0, mut p1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (chunks, tail) = v.as_chunks::<16>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` holds 16 f32s.
            unsafe {
                let a0 = _mm256_and_ps(_mm256_loadu_ps(p), abs);
                let a1 = _mm256_and_ps(_mm256_loadu_ps(p.add(8)), abs);
                let o0 = _mm256_and_ps(a0, _mm256_cmp_ps::<_CMP_ORD_Q>(a0, a0));
                let o1 = _mm256_and_ps(a1, _mm256_cmp_ps::<_CMP_ORD_Q>(a1, a1));
                p0 = _mm256_max_ps(p0, o0);
                p1 = _mm256_max_ps(p1, o1);
            }
        }
        let mut buf = [0f32; 8];
        // SAFETY: `buf` holds 8 f32s.
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), _mm256_max_ps(p0, p1)) };
        let mut peak = buf.into_iter().fold(0f32, f32::max);
        for &x in tail {
            peak = peak.max(x.abs());
        }
        peak
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scan_i16(v: &[i16]) -> u16 {
        let mut p0 = _mm256_setzero_si256();
        let (chunks, tail) = v.as_chunks::<16>();
        for c in chunks {
            // SAFETY: `c` holds 16 i16s; wrapping abs of i16::MIN is 0x8000 == 32768u16.
            unsafe {
                let a = _mm256_abs_epi16(_mm256_loadu_si256(c.as_ptr().cast()));
                p0 = _mm256_max_epu16(p0, a);
            }
        }
        let mut buf = [0u16; 16];
        // SAFETY: `buf` holds 16 u16s.
        unsafe { _mm256_storeu_si256(buf.as_mut_ptr().cast(), p0) };
        let mut m = buf.into_iter().fold(0u16, u16::max);
        for &x in tail {
            m = m.max(x.unsigned_abs());
        }
        m
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scan_i32(v: &[i32]) -> (f64, bool) {
        let mut m0 = _mm256_setzero_si256();
        let mut f0 = _mm256_setzero_si256();
        let (chunks, tail) = v.as_chunks::<8>();
        for c in chunks {
            // SAFETY: `c` holds 8 i32s.
            unsafe {
                let x = _mm256_loadu_si256(c.as_ptr().cast());
                m0 = _mm256_max_epu32(m0, _mm256_abs_epi32(x));
                let z = _mm256_xor_si256(x, _mm256_srai_epi32::<31>(x));
                f0 = _mm256_or_si256(f0, z);
            }
        }
        let mut mb = [0u32; 8];
        let mut fb = [0i32; 8];
        // SAFETY: buffers hold 8 words each.
        unsafe {
            _mm256_storeu_si256(mb.as_mut_ptr().cast(), m0);
            _mm256_storeu_si256(fb.as_mut_ptr().cast(), f0);
        }
        let mut m = mb.into_iter().fold(0u32, u32::max);
        let mut f = fb.into_iter().fold(0i32, |a, b| a | b);
        for &x in tail {
            m = m.max(x.unsigned_abs());
            f |= x ^ (x >> 31);
        }
        (m as f64, f <= i16::MAX as i32)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn short_i32(v: &[i32], out: &mut [i16]) {
        for (c, o) in v
            .as_chunks::<16>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<16>().0)
        {
            let p = c.as_ptr();
            // SAFETY: `c` holds 16 i32s and `o` holds 16 i16s (values already verified in i16 range).
            unsafe {
                let x0 = _mm256_loadu_si256(p.cast());
                let x1 = _mm256_loadu_si256(p.add(8).cast());
                let p = _mm256_packs_epi32(x0, x1);
                let ordered = _mm256_permute4x64_epi64::<0xD8>(p);
                _mm256_storeu_si256(o.as_mut_ptr().cast(), ordered);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512bw,avx512vl")]
    pub(super) unsafe fn quant(v: &[f32], factor: f64, out: &mut [i16]) -> (usize, f32) {
        let scale = _mm512_set1_pd(factor);
        let big = _mm512_set1_pd(4294967296.0);
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let mut peak = _mm256_setzero_ps();
        let mut k = 0;
        for (x, o) in v.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
            // SAFETY: each chunk holds 8 values.
            unsafe {
                let x = _mm256_loadu_ps(x.as_ptr());
                let ax = _mm256_and_ps(x, abs);
                let p = _mm512_mul_pd(_mm512_cvtps_pd(ax), scale);
                if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(p, big) != 0xFF {
                    break;
                }
                peak = _mm256_max_ps(peak, ax);
                let q = _mm256_cvtepi32_epi16(_mm512_cvttpd_epu32(p));
                let below = _mm256_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm256_setzero_ps());
                let neg = _mm_mask_sub_epi16(q, below, _mm_setzero_si128(), q);
                _mm_storeu_si128(o.as_mut_ptr().cast(), neg);
            }
            k += 8;
        }
        let mut buf = [0f32; 8];
        // SAFETY: `buf` holds 8 floats.
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), peak) };
        (k, buf.into_iter().fold(0.0, f32::max))
    }
}

pub(super) struct Pool<T> {
    pub rows: Mutex<Vec<Vec<T>>>,
    pub short: Arc<Mutex<Vec<Vec<i16>>>>,
}

impl<T> Default for Pool<T> {
    fn default() -> Pool<T> {
        Pool {
            rows: Mutex::default(),
            short: Arc::default(),
        }
    }
}

impl<T> Pool<T> {
    pub fn sharing_short_rows<U>(other: &Pool<U>) -> Pool<T> {
        Pool {
            short: other.short.clone(),
            ..Pool::default()
        }
    }
}

pub(super) fn spare<V>(pool: &Mutex<Vec<Vec<V>>>, n: usize) -> Vec<V> {
    let mut pool = pool.lock().expect("unpoisoned");
    let fit = (0..pool.len())
        .filter(|&i| (n..=n + n / 4).contains(&pool[i].capacity()))
        .min_by_key(|&i| pool[i].capacity());
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => {
            if !pool.is_empty() {
                pool.swap_remove(0);
            }
            Vec::with_capacity(n)
        }
    };
    v.clear();
    v
}

#[derive(Clone, Copy)]
pub(super) enum Quantiser {
    Sixteenths { inverse_step: f64 },
    WholeSteps { inverse_step: f64 },
}

impl Quantiser {
    fn factor(self) -> f64 {
        match self {
            Quantiser::Sixteenths { inverse_step } => 16.0 * inverse_step,
            Quantiser::WholeSteps { inverse_step } => inverse_step,
        }
    }
}

type Wrap<T> = fn(Vec<T>, f64) -> Samples;

struct Cx<'a, T: Lift> {
    wrap: Wrap<T>,
    pool: &'a Pool<T>,
}

struct Strip<T> {
    band: Band,
    skipped_columns: usize,
    row_width: usize,
    y0: u32,
    rows: Vec<T>,
    short: Vec<i16>,
    wide: bool,
    peak: f64,
    quantiser: Option<Quantiser>,
    value_of_one: f64,
}

impl<T: Narrow> Strip<T> {
    fn new(band: &Band, window: Rect) -> Strip<T> {
        Strip {
            band: band.clone(),
            skipped_columns: (band.rect.x0 - window.x0) as usize,
            row_width: window.width() as usize,
            y0: band.rect.y0,
            rows: Vec::new(),
            short: Vec::new(),
            wide: false,
            peak: 0.0,
            quantiser: None,
            value_of_one: 1.0,
        }
    }

    fn take(&mut self, rows: &[T], cx: &Cx<T>, out: &mut Vec<BandData>) {
        let w = self.band.rect.width() as usize;
        if w == self.row_width {
            return self.take_columns(rows, cx, out);
        }
        for row in rows.chunks_exact(self.row_width) {
            self.take_columns(&row[self.skipped_columns..][..w], cx, out);
        }
    }

    fn take_columns(&mut self, rows: &[T], cx: &Cx<T>, out: &mut Vec<BandData>) {
        let r = self.band.rect;
        let w = r.width() as usize;
        let tall = 1u32 << self.band.cb_h;
        let n = rows.len() / w;
        let mut from = 0;
        while from < n {
            let have = self.rows.len() + self.short.len();
            let y = self.y0 + (have / w) as u32;
            let end = ((y / tall + 1) * tall).min(r.y1);
            let k = ((end - y) as usize).min(n - from);
            let size = w * (end - y) as usize;
            let part = &rows[from * w..(from + k) * w];
            if have == 0 {
                self.wide = !T::NARROW && self.quantiser.is_none();
                self.peak = 0.0;
            }
            let quantiser = self.quantiser.filter(|_| !self.wide);
            let fits = match quantiser {
                Some(_) => false,
                None => {
                    let (peak, fits) = wide(
                        #[inline(always)]
                        || T::scan(part),
                    );
                    self.peak = self.peak.max(peak * self.value_of_one);
                    fits
                }
            };
            if self.wide {
                if have == 0 {
                    self.rows = spare(&cx.pool.rows, size);
                }
                self.rows.extend_from_slice(part);
            } else if let Some(quantiser) = quantiser {
                let factor = quantiser.factor() * self.value_of_one;
                if have == 0 {
                    self.short = spare(&cx.pool.short, size);
                }
                let short = &mut self.short;
                let peak = wide(
                    #[inline(always)]
                    || T::quant(part, factor, short),
                );
                self.peak = self.peak.max(peak * self.value_of_one);
            } else {
                if have == 0 {
                    self.short = spare(&cx.pool.short, size);
                }
                if fits {
                    let short = &mut self.short;
                    wide(
                        #[inline(always)]
                        || T::short(part, short),
                    );
                } else {
                    self.rows = spare(&cx.pool.rows, size);
                    self.rows
                        .extend(self.short.iter().map(|&v| T::from_short(v)));
                    self.rows.extend_from_slice(part);
                    let short = std::mem::take(&mut self.short);
                    cx.pool.short.lock().expect("unpoisoned").push(short);
                    self.wide = true;
                }
            }
            from += k;
            if y + k as u32 == end {
                let full = std::mem::take(&mut self.rows);
                self.emit(full, end, cx, out);
            }
        }
    }

    fn emit(&mut self, rows: Vec<T>, y1: u32, cx: &Cx<T>, out: &mut Vec<BandData>) {
        let samples = if self.peak == 0.0 {
            if self.wide {
                cx.pool.rows.lock().expect("unpoisoned").push(rows);
            } else {
                let short = std::mem::take(&mut self.short);
                cx.pool.short.lock().expect("unpoisoned").push(short);
            }
            Samples::Empty
        } else {
            let short = std::mem::take(&mut self.short);
            match (self.wide, self.quantiser) {
                (true, _) => (cx.wrap)(rows, self.value_of_one),
                (false, None) => Samples::Short(short),
                (false, Some(Quantiser::Sixteenths { .. })) => Samples::Quant(short),
                (false, Some(Quantiser::WholeSteps { .. })) => Samples::WholeSteps(short),
            }
        };
        out.push(BandData {
            rect: Rect {
                y0: self.y0,
                y1,
                ..self.band.rect
            },
            orientation: self.band.orientation,
            index: self.band.index,
            samples,
            mask: None,
            peak: self.peak,
        });
        self.y0 = y1;
    }
}

// filter margins add a quarter to slabs of half a 64-column block, and more to narrower ones
const NARROWEST_CUT_BLOCK: u32 = 6;

pub(super) struct Slab {
    pub kept: Vec<Resolution>,
    pub window: Vec<Resolution>,
    pub bands_with_cut_blocks: Vec<usize>,
}

impl Slab {
    pub fn whole(resolutions: &[Resolution]) -> Slab {
        Slab {
            kept: resolutions.to_vec(),
            window: resolutions.to_vec(),
            bands_with_cut_blocks: Vec::new(),
        }
    }

    pub fn split(resolutions: &[Resolution], wanted: usize, may_cut_blocks: bool) -> Vec<Slab> {
        let full = resolutions.last().expect("a resolution").rect;
        let levels = resolutions.len() as u32 - 1;
        let bands = || resolutions.iter().flat_map(|r| &r.bands);
        let widest_block = bands().map(|b| b.cb_w).max().expect("a band");
        let is_regular = bands().all(|b| b.ax == 0) && are_regular(resolutions);
        if wanted < 2 || !is_regular || levels + widest_block >= 31 {
            return vec![Slab::whole(resolutions)];
        }
        let block_columns = 1u32 << (levels + widest_block);
        let has_too_few_blocks = ((full.width() / block_columns) as usize) < wanted;
        let can_cut_blocks = may_cut_blocks && levels > 0 && widest_block >= NARROWEST_CUT_BLOCK;
        let unit = match has_too_few_blocks && can_cut_blocks {
            true => block_columns / 2,
            false => block_columns,
        };
        let first = full.x0.div_ceil(unit) + 1;
        let end = (full.x1 / unit).max(first);
        let step = ((end - first + 1) as usize / wanted).max(1);
        let mut edges = vec![full.x0];
        edges.extend((first..end).step_by(step).map(|k| k * unit));
        edges.push(full.x1);
        // 9/7 filters read four samples to each side at every level
        let margin = 4 << levels;
        let mut bands_with_cut_blocks: Vec<usize> = edges[1..edges.len() - 1]
            .iter()
            .flat_map(|&edge| columns(resolutions, (edge, full.x1)))
            .flat_map(|resolution| resolution.bands)
            .filter(|band| !band.rect.x0.is_multiple_of(1 << band.cb_w))
            .map(|band| band.index)
            .collect();
        bands_with_cut_blocks.sort_unstable();
        bands_with_cut_blocks.dedup();
        edges
            .windows(2)
            .map(|e| Slab {
                bands_with_cut_blocks: bands_with_cut_blocks.clone(),
                kept: columns(resolutions, (e[0], e[1])),
                window: columns(
                    resolutions,
                    (
                        e[0].saturating_sub(margin).max(full.x0),
                        e[1].saturating_add(margin).min(full.x1),
                    ),
                ),
            })
            .collect()
    }

    pub fn is_regular(&self) -> bool {
        are_regular(&self.window)
    }

    pub fn columns(&self) -> (u32, u32) {
        let rect = self.window.last().expect("a resolution").rect;
        (rect.x0, rect.x1)
    }
}

fn are_regular(resolutions: &[Resolution]) -> bool {
    resolutions.windows(2).all(|pair| match &pair[1].bands[..] {
        [hl, lh, hh] => {
            super::dwt::regular(pair[1].rect, [pair[0].rect, hl.rect, lh.rect, hh.rect])
        }
        _ => false,
    })
}

fn columns(resolutions: &[Resolution], (mut x0, mut x1): (u32, u32)) -> Vec<Resolution> {
    let mut out = resolutions.to_vec();
    for resolution in out.iter_mut().rev() {
        (resolution.rect.x0, resolution.rect.x1) = (x0, x1);
        let low = (x0.div_ceil(2), x1.div_ceil(2));
        let high = (x0 / 2, x1 / 2);
        if let [hl, lh, hh] = &mut resolution.bands[..] {
            (hl.rect.x0, hl.rect.x1) = high;
            (lh.rect.x0, lh.rect.x1) = low;
            (hh.rect.x0, hh.rect.x1) = high;
            (x0, x1) = low;
        } else {
            (resolution.bands[0].rect.x0, resolution.bands[0].rect.x1) = (x0, x1);
        }
    }
    out
}

struct Stage<T: Narrow> {
    levels: Vec<Stream<T>>,
    map: Vec<[usize; 3]>,
    strips: Vec<Strip<T>>,
    wrap: Wrap<T>,
}

impl<T: Narrow> Stage<T> {
    fn new(slab: &Slab, wrap: Wrap<T>) -> Stage<T> {
        let resolutions = &slab.window;
        let kept = slab.kept.iter().flat_map(|r| &r.bands);
        let mut strips: Vec<Strip<T>> = kept
            .zip(resolutions.iter().flat_map(|r| &r.bands))
            .map(|(kept, window)| Strip::new(kept, window.rect))
            .collect();
        strips.sort_by_key(|s| s.band.index);
        let mut levels = Vec::new();
        let mut map = Vec::new();
        for r in (1..resolutions.len()).rev() {
            let b = &resolutions[r].bands;
            let rects = [resolutions[r - 1].rect, b[0].rect, b[1].rect, b[2].rect];
            levels.push(Stream::new(resolutions[r].rect, rects));
            map.push([b[0].index, b[1].index, b[2].index]);
        }
        Stage {
            levels,
            map,
            strips,
            wrap,
        }
    }

    fn scale(
        &mut self,
        quantiser: impl Fn(&Band) -> Option<Quantiser>,
        value_of_one: impl Fn(&Band) -> f64,
    ) {
        for s in &mut self.strips {
            s.quantiser = quantiser(&s.band);
            s.value_of_one = value_of_one(&s.band);
        }
    }
}

pub(super) struct Chain<T: Narrow> {
    own: Stage<T>,
    deeper: Option<Stage<T::Deep>>,
    low_rows: Vec<T::Deep>,
}

impl<T: Narrow> Chain<T> {
    pub fn new(slab: &Slab, wrap: Wrap<T>) -> Chain<T> {
        Chain {
            own: Stage::new(slab, wrap),
            deeper: None,
            low_rows: Vec::new(),
        }
    }

    pub fn split(
        slab: &Slab,
        wrap: Wrap<T>,
        deep_wrap: Wrap<T::Deep>,
        own_levels: usize,
    ) -> Chain<T> {
        let mut chain = Chain::new(slab, wrap);
        if own_levels < chain.own.levels.len() {
            let mut deeper = Stage::new(slab, deep_wrap);
            deeper.levels.drain(..own_levels);
            deeper.map.drain(..own_levels);
            chain.own.levels.truncate(own_levels);
            chain.own.map.truncate(own_levels);
            chain.deeper = Some(deeper);
        }
        chain
    }

    pub fn scale(
        &mut self,
        quantiser: impl Fn(&Band) -> Option<Quantiser>,
        value_of_one: impl Fn(&Band) -> f64,
    ) {
        self.own.scale(quantiser, value_of_one);
    }

    pub fn scale_deeper(
        &mut self,
        quantiser: impl Fn(&Band) -> Option<Quantiser>,
        value_of_one: impl Fn(&Band) -> f64,
    ) {
        if let Some(deeper) = &mut self.deeper {
            deeper.scale(quantiser, value_of_one);
        }
    }

    pub fn fill(
        &mut self,
        n: usize,
        w: usize,
        fill: impl Fn(&mut [T], usize) + Sync,
        (pool, deep_pool): (&Pool<T>, &Pool<T::Deep>),
        out: &mut Vec<BandData>,
    ) {
        let Stage {
            levels,
            map,
            strips,
            wrap,
        } = &mut self.own;
        let cx = Cx { wrap: *wrap, pool };
        let Some((level, rest)) = levels.split_first_mut() else {
            let mut rows = vec![T::default(); n * w];
            rows.chunks_mut(w).enumerate().for_each(|(i, r)| fill(r, i));
            strips[0].take(&rows, &cx, out);
            return;
        };
        let (deeper, low_rows) = (&mut self.deeper, &mut self.low_rows);
        let mut low = |strips: &mut [Strip<T>], rows: &[T], out: &mut Vec<BandData>| {
            let Some(deeper) = deeper else {
                return strips[0].take(rows, &cx, out);
            };
            low_rows.clear();
            low_rows.extend(rows.iter().map(|&v| T::deep(v)));
            let cx = Cx {
                wrap: deeper.wrap,
                pool: deep_pool,
            };
            let mut lowest =
                |strips: &mut [Strip<T::Deep>], rows: &[T::Deep], out: &mut Vec<BandData>| {
                    strips[0].take(rows, &cx, out);
                };
            let (levels, strips) = (&mut deeper.levels, &mut deeper.strips);
            feed(levels, &deeper.map, strips, &mut lowest, &cx, low_rows, out);
        };
        level.fill(n, fill, &mut |k, r: &[T]| match k {
            0 => feed(rest, &map[1..], strips, &mut low, &cx, r, out),
            _ => strips[map[0][k - 1]].take(r, &cx, out),
        });
    }
}

type Low<'a, T> = dyn FnMut(&mut [Strip<T>], &[T], &mut Vec<BandData>) + 'a;

fn feed<T: Narrow>(
    levels: &mut [Stream<T>],
    map: &[[usize; 3]],
    strips: &mut [Strip<T>],
    low: &mut Low<T>,
    cx: &Cx<T>,
    rows: &[T],
    out: &mut Vec<BandData>,
) {
    let Some((level, deeper)) = levels.split_first_mut() else {
        return low(strips, rows, out);
    };
    level.push(rows, &mut |k, r: &[T]| match k {
        0 => feed(deeper, &map[1..], strips, low, cx, r, out),
        _ => strips[map[0][k - 1]].take(r, cx, out),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_narrow_only_when_every_value_fits() {
        for (v, peak, fits) in [
            (&[0, 1, -1][..], 1.0, true),
            (&[32767, -32768], 32768.0, true),
            (&[5, 32768], 32768.0, false),
            (&[-32769, 0], 32769.0, false),
            (&[], 0.0, true),
        ] {
            assert_eq!(i32::scan(v), (peak, fits), "{v:?}");
        }
        assert_eq!(f32::scan(&[0.5, -2.0]), (2.0, false));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn narrow_and_avx2_floats_quantise_the_same() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let v: Vec<f32> = (0..160)
            .map(|i| (i * 7919 % 4001) as f32 - 2000.5)
            .collect();
        for factor in [16.0, 3.7, 0.01] {
            let mut quantised = [[0i16; 160]; 2];
            let [narrow_out, avx2_out] = &mut quantised;
            // SAFETY: processors with AVX2 have SSE4.1 and SSSE3.
            let (narrow, avx2) = unsafe {
                (
                    narrow::quant(&v, factor, narrow_out),
                    avx2::quant(&v, factor, avx2_out),
                )
            };
            assert_eq!((narrow, narrow.0), (avx2, 160), "{factor}");
            assert_eq!(quantised[0], quantised[1], "{factor}");
        }
    }

    #[test]
    fn float_rows_quantise_as_one_at_a_time() {
        let mut seed = 7u32;
        let v: Vec<f32> = (0..200)
            .map(|i| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                match i % 50 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => -0.001,
                    // Past what the 128-bit kernel takes, and not a number.
                    3 if i > 100 => 3e9,
                    4 if i > 150 => f32::NAN,
                    _ => ((seed >> 8) % 20001) as f32 * 0.37 - 3700.0,
                }
            })
            .collect();
        for inv in [1.0, 0.25, 3.7, 1e-3] {
            for n in [0, 3, 4, 17, 64, 120, 200] {
                let v = &v[..n];
                // A magnitude past 32 bits is as each unit cuts it off; none is quantised so.
                let fits = |x: &f32| x.is_nan() || (x.abs() as f64) * inv * 16.0 < 4294967296.0;
                let want: Vec<i16> = v
                    .iter()
                    .filter(|x| fits(x))
                    .map(|&x| {
                        let q = ((x.abs() as f64) * inv * 16.0) as u32 as i16;
                        if x < 0.0 { q.wrapping_neg() } else { q }
                    })
                    .collect();
                let mut got = vec![7];
                let peak = wide(|| f32::quant(v, 16.0 * inv, &mut got));
                let kept: Vec<i16> = v
                    .iter()
                    .zip(&got[1..])
                    .filter(|(x, _)| fits(x))
                    .map(|(_, &q)| q)
                    .collect();
                assert_eq!((got.len(), got[0]), (n + 1, 7), "{inv} {n}");
                assert_eq!(kept, want, "{inv} {n}");
                assert_eq!(peak, f32::scan(v).0, "{inv} {n}");
            }
        }
    }
}
