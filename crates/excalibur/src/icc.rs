use std::fmt;
use std::sync::Arc;

use moxcms::{
    ColorProfile, DataColorSpace, Layout, ToneReprCurve, TransformF32Executor, TransformOptions,
};
use rayon::prelude::*;

use crate::render::{Matrix, SRGB_D50, encode_srgb, icc_tag, inv3, matmul, mul};

pub(crate) const D50: [f64; 3] = [0.9642, 1.0, 0.8249];
const PERCEPTUAL_BLACK: [f64; 3] = [0.00336, 0.0034731, 0.00287];

#[derive(Clone)]
pub(crate) struct Transform {
    exec: Arc<TransformF32Executor>,
    pub(crate) inputs: usize,
    black: Option<(Matrix, [f64; 3])>,
}

impl fmt::Debug for Transform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Transform({} inputs)", self.inputs)
    }
}

fn inputs(space: DataColorSpace) -> Option<usize> {
    use DataColorSpace::*;
    Some(match space {
        Gray => 1,
        Color2 => 2,
        Xyz | Lab | Luv | YCbr | Yxy | Rgb | Hsv | Hls | Cmy | Color3 => 3,
        Cmyk | Color4 => 4,
        Color5 => 5,
        Color6 => 6,
        Color7 => 7,
        Color8 => 8,
        Color9 => 9,
        Color10 => 10,
        Color11 => 11,
        Color12 => 12,
        Color13 => 13,
        Color14 => 14,
        Color15 => 15,
    })
}

fn layout(n: usize) -> Option<Layout> {
    [
        Layout::Gray,
        Layout::GrayAlpha,
        Layout::Rgb,
        Layout::Rgba,
        Layout::Inks5,
        Layout::Inks6,
        Layout::Inks7,
        Layout::Inks8,
        Layout::Inks9,
        Layout::Inks10,
        Layout::Inks11,
        Layout::Inks12,
        Layout::Inks13,
        Layout::Inks14,
        Layout::Inks15,
    ]
    .get(n.checked_sub(1)?)
    .copied()
}

impl Transform {
    pub(crate) fn new(profile: &[u8]) -> Option<Transform> {
        let src = ColorProfile::new_from_slice(profile).ok()?;
        let n = inputs(src.color_space)?;
        let lut = icc_tag(profile, b"A2B0").is_some();
        let is_v4 = profile.get(8).is_some_and(|&v| v >= 4);
        // moxcms compensates the black point of v4 RGB table profiles itself
        let black = (lut && is_v4 && src.color_space != DataColorSpace::Rgb).then(compensation);
        let mut output = ColorProfile::new_srgb();
        if black.is_some() {
            let unit = ToneReprCurve::Parametric(vec![1.0]);
            output.red_trc = Some(unit.clone());
            output.green_trc = Some(unit.clone());
            output.blue_trc = Some(unit);
            output.cicp = None;
        }
        let exec = src
            .create_transform_f32(
                layout(n)?,
                &output,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .ok()?;
        Some(Transform {
            exec,
            inputs: n,
            black,
        })
    }

    pub(crate) fn srgb(
        &self,
        n: usize,
        at: impl Fn(usize, usize) -> f64 + Sync,
        q: impl Fn(f64) -> i32 + Sync,
    ) -> Vec<Vec<i32>> {
        const CHUNK: usize = 4096;
        let k = self.inputs;
        let mut planes = [0; 3].map(|_| vec![0i32; n]);
        let [red, green, blue] = &mut planes;
        let chunks = red
            .par_chunks_mut(CHUNK)
            .zip(green.par_chunks_mut(CHUNK))
            .zip(blue.par_chunks_mut(CHUNK));
        chunks.enumerate().for_each(|(c, ((red, green), blue))| {
            let mut src = vec![0f32; red.len() * k];
            for (i, inks) in (c * CHUNK..).zip(src.chunks_exact_mut(k)) {
                for (ch, ink) in inks.iter_mut().enumerate() {
                    *ink = at(ch, i) as f32;
                }
            }
            let mut dst = vec![0f32; red.len() * 3];
            if self.exec.transform(&src, &mut dst).is_err() {
                return;
            }
            let out = red.iter_mut().zip(green).zip(blue);
            for (((red, green), blue), d) in out.zip(dst.as_chunks::<3>().0) {
                let mut v = d.map(f64::from);
                if let Some((m, c)) = &self.black {
                    let w = mul(m, v);
                    v = [0, 1, 2].map(|i| encode_srgb(w[i] + c[i]));
                }
                [*red, *green, *blue] = v.map(&q);
            }
        });
        planes.into()
    }
}

fn compensation() -> (Matrix, [f64; 3]) {
    let s = [0, 1, 2].map(|i| D50[i] / (D50[i] - PERCEPTUAL_BLACK[i]));
    let back = inv3(&SRGB_D50);
    let scaled = [0, 1, 2].map(|i| SRGB_D50[i].map(|v| v * s[i]));
    let shift = mul(&back, [0, 1, 2].map(|i| -s[i] * PERCEPTUAL_BLACK[i]));
    (matmul(&back, &scaled), shift)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moxcms::{LutDataType, LutStore, LutType, LutWarehouse, Matrix3d};

    #[test]
    fn matrix_profiles_agree_with_the_builtin_path() {
        let srgb = ColorProfile::new_srgb().encode().unwrap();
        let t = Transform::new(&srgb).unwrap();
        assert_eq!(t.inputs, 3);
        let values = [0.0, 0.1, 0.5, 0.73, 1.0];
        let at = |ch: usize, i: usize| values[(i + ch) % values.len()];
        let q = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
        let planes = t.srgb(values.len(), at, q);
        for (ch, plane) in planes.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                assert!((v - q(at(ch, i))).abs() <= 1, "{ch} {i}: {v}");
            }
        }
        let gray = ColorProfile::new_gray_with_gamma(2.2).encode().unwrap();
        assert_eq!(Transform::new(&gray).unwrap().inputs, 1);
        assert!(Transform::new(&srgb[..100]).is_none());
    }

    fn srgb_table_profile() -> Vec<u8> {
        const GRID: usize = 17;
        let lab16 = |rgb: [f64; 3]| {
            let linear = rgb.map(|v| match v <= 0.04045 {
                true => v / 12.92,
                false => ((v + 0.055) / 1.055).powf(2.4),
            });
            let xyz = mul(&SRGB_D50, linear);
            let [x, y, z] = [0, 1, 2].map(|i| {
                let t = (PERCEPTUAL_BLACK[i] + xyz[i] * (D50[i] - PERCEPTUAL_BLACK[i]) / D50[i])
                    / D50[i];
                match t > 216.0 / 24389.0 {
                    true => t.cbrt(),
                    false => (24389.0 / 27.0 * t + 16.0) / 116.0,
                }
            });
            // ICC 16-bit tables store L* 100 as 0xFF00 and a* or b* 0 as 0x8000
            [
                (116.0 * y - 16.0) * 652.8,
                (500.0 * (x - y) + 128.0) * 256.0,
                (200.0 * (y - z) + 128.0) * 256.0,
            ]
            .map(|v| v.round() as u16)
        };
        let grid = |i: usize| (i % GRID) as f64 / (GRID - 1) as f64;
        let colours = (0..GRID.pow(3))
            .flat_map(|i| lab16([grid(i / (GRID * GRID)), grid(i / GRID), grid(i)]))
            .collect();
        let ramps = LutStore::Store16([0, u16::MAX].repeat(3));
        let mut profile = ColorProfile::new_srgb();
        profile.pcs = DataColorSpace::Lab;
        profile.lut_a_to_b_perceptual = Some(LutWarehouse::Lut(LutDataType {
            num_input_channels: 3,
            num_output_channels: 3,
            num_clut_grid_points: GRID as u8,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 2,
            num_output_table_entries: 2,
            input_table: ramps.clone(),
            clut_table: LutStore::Store16(colours),
            output_table: ramps,
            lut_type: LutType::Lut16,
        }));
        profile.encode().unwrap()
    }

    #[test]
    fn dark_grays_of_v4_rgb_tables_keep_their_level() {
        let profile = srgb_table_profile();
        assert!(profile[8] >= 4 && icc_tag(&profile, b"A2B0").is_some());
        let t = Transform::new(&profile).unwrap();
        let levels = [0, 16, 32, 48, 128, 255];
        let q = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
        let planes = t.srgb(levels.len(), |_, i| levels[i] as f64 / 255.0, q);
        for plane in planes {
            for (got, want) in plane.iter().zip(levels) {
                assert!((got - want).abs() <= 2, "{want}: {plane:?}");
            }
        }
    }
}
