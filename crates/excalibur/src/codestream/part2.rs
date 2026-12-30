use crate::error::{Error, Result};
use crate::reader::Reader;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Part2 {
    pub dfs: Vec<Dfs>,
    pub ads: Vec<Ads>,
    pub atk: Vec<Atk>,
    pub cbd: Option<Cbd>,
    pub mct: Vec<MctSegment>,
    pub mcc: Vec<MccSegment>,
    pub mco: Option<Vec<u8>>,
    pub nlt: Vec<Nlt>,
    pub dco: Option<Vec<f64>>,
    pub vms: Vec<Vms>,
}

impl Part2 {
    pub fn is_empty(&self) -> bool {
        *self == Part2::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dfs {
    pub index: u16,
    pub splits: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ads {
    pub index: u8,
    pub sublevels: Vec<u8>,
    pub structure: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiftingStep {
    pub offset: Option<i8>,
    pub epsilon: u8,
    pub beta: f64,
    pub coeffs: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Atk {
    pub index: u8,
    pub reversible: bool,
    pub whole_sample: bool,
    pub odd_first: bool,
    pub symmetric_extension: bool,
    pub k: f64,
    pub steps: Vec<LiftingStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cbd {
    pub depths: Vec<(u8, bool)>,
    pub count: usize,
}

impl Cbd {
    pub fn depth(&self, i: usize) -> (u8, bool) {
        self.depths
            .get(i)
            .or(self.depths.last())
            .copied()
            .unwrap_or((8, false))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MctSegment {
    pub z: u16,
    pub last: Option<u16>,
    pub imct: u16,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MccSegment {
    pub z: u16,
    pub last: Option<u16>,
    pub index: u8,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum NltKind {
    None,
    Gamma {
        e: f64,
        s: f64,
        t: f64,
        a: f64,
        b: f64,
    },
    Lut {
        dmin: f64,
        dmax: f64,
        bits: u8,
        values: Vec<u32>,
    },
    SignMagnitude,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Nlt {
    pub component: u16,
    pub precision: u8,
    pub signed: bool,
    pub kind: NltKind,
    pub complement: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vms {
    pub component: u16,
    pub min_level: u8,
    pub respect_blocks: bool,
    pub window: u8,
    pub bits_retained: u8,
    pub alpha: u8,
    pub beta: u8,
}

fn two_bit_string(r: &mut Reader, count: usize) -> Result<Vec<u8>> {
    let bytes = r.bytes(count.div_ceil(4))?;
    Ok((0..count)
        .map(|i| (bytes[i / 4] >> (6 - 2 * (i % 4))) & 3)
        .collect())
}

fn f128_to_f64(b: &[u8]) -> f64 {
    let sign = if b[0] & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (((b[0] & 0x7F) as i32) << 8) | b[1] as i32;
    let mut mant = 0u64;
    for &x in &b[2..9] {
        mant = (mant << 8) | x as u64;
    }
    let frac = mant as f64 / 2f64.powi(56);
    if exp == 0 {
        return sign * frac * 2f64.powi(-16382);
    }
    sign * (1.0 + frac) * 2f64.powi(exp - 16383)
}

fn finite(value: f64, what: &'static str) -> Result<f64> {
    match value.is_finite() {
        true => Ok(value),
        false => Err(Error::invalid(what, format!("value {value}"))),
    }
}

pub(crate) fn number(r: &mut Reader, kind: u8) -> Result<f64> {
    let value = match kind {
        0 => r.u8()? as i8 as f64,
        1 => r.u16()? as i16 as f64,
        2 => f32::from_bits(r.u32()?) as f64,
        3 => f64::from_bits(r.u64()?),
        4 => f128_to_f64(r.bytes(16)?),
        _ => return Err(Error::invalid("number type", kind.to_string())),
    };
    finite(value, "number")
}

pub(crate) fn parse_dfs(r: &mut Reader) -> Result<Dfs> {
    let index = r.u16()?;
    let n = r.u8()? as usize;
    // COD and COC have 7 bits for a DFS index
    if !(1..=127).contains(&index) || n > 32 {
        return Err(Error::invalid("DFS", format!("index {index}, {n} levels")));
    }
    let splits = two_bit_string(r, n)?;
    if splits.contains(&0) {
        return Err(Error::invalid(
            "DFS",
            format!("a level of index {index} splits neither way"),
        ));
    }
    Ok(Dfs { index, splits })
}

pub(crate) fn parse_ads(r: &mut Reader) -> Result<Ads> {
    let index = r.u8()?;
    let n = r.u8()? as usize;
    let sublevels = two_bit_string(r, n)?;
    let n = if r.is_empty() { 0 } else { r.u8()? as usize };
    Ok(Ads {
        index,
        sublevels,
        structure: two_bit_string(r, n)?,
    })
}

// lifting sums are 64-bit
const MAX_LIFTING_SHIFT: u8 = 62;

pub(crate) fn parse_atk(r: &mut Reader) -> Result<Atk> {
    let s = r.u16()?;
    let index = (s & 0xFF) as u8;
    if index < 2 {
        return Err(Error::invalid("ATK", format!("index {index}")));
    }
    let kind = ((s >> 8) & 7) as u8;
    let whole_sample = s & 0x0800 != 0;
    let reversible = s & 0x1000 != 0;
    if reversible && kind > 1 {
        return Err(Error::invalid(
            "ATK",
            format!("reversible kernel with number type {kind}"),
        ));
    }
    let odd_first = s & 0x2000 != 0;
    let symmetric_extension = s & 0x4000 != 0;
    let k = if reversible { 1.0 } else { number(r, kind)? };
    let n = r.u8()?;
    let mut steps = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let offset = if whole_sample {
            None
        } else {
            Some(r.u8()? as i8)
        };
        let (epsilon, beta) = if reversible {
            (r.u8()?, number(r, kind)?)
        } else {
            (0, 0.0)
        };
        if epsilon > MAX_LIFTING_SHIFT {
            return Err(Error::invalid("ATK", format!("shift of {epsilon}")));
        }
        let count = r.u8()?;
        let coeffs = (0..count)
            .map(|_| number(r, kind))
            .collect::<Result<Vec<_>>>()?;
        steps.push(LiftingStep {
            offset,
            epsilon,
            beta,
            coeffs,
        });
    }
    if k == 0.0 {
        return Err(Error::invalid("ATK", "scaling factor"));
    }
    Ok(Atk {
        index,
        reversible,
        whole_sample,
        odd_first,
        symmetric_extension: symmetric_extension || whole_sample,
        k,
        steps,
    })
}

fn bit_depth(b: u8, what: &'static str) -> Result<(u8, bool)> {
    let precision = (b & 0x7F) + 1;
    if precision > 38 {
        return Err(Error::invalid(what, format!("{precision} bits")));
    }
    Ok((precision, b & 0x80 != 0))
}

pub(crate) fn parse_cbd(r: &mut Reader) -> Result<Cbd> {
    let n = r.u16()?;
    let count = (n & 0x7FFF) as usize;
    if count == 0 || count > 16384 {
        return Err(Error::invalid("CBD", format!("{count} components")));
    }
    let stored = if n & 0x8000 != 0 { 1 } else { count };
    let depths = (0..stored)
        .map(|_| bit_depth(r.u8()?, "CBD"))
        .collect::<Result<Vec<_>>>()?;
    Ok(Cbd { depths, count })
}

pub(crate) fn parse_mct(r: &mut Reader) -> Result<MctSegment> {
    let z = r.u16()?;
    let imct = r.u16()?;
    Ok(MctSegment {
        z,
        last: (z == 0).then(|| r.u16()).transpose()?,
        imct,
        data: r.rest().to_vec(),
    })
}

pub(crate) fn parse_mcc(r: &mut Reader) -> Result<MccSegment> {
    let z = r.u16()?;
    let index = r.u8()?;
    Ok(MccSegment {
        z,
        last: (z == 0).then(|| r.u16()).transpose()?,
        index,
        data: r.rest().to_vec(),
    })
}

pub(crate) fn parse_mco(r: &mut Reader) -> Result<Vec<u8>> {
    let n = r.u8()?;
    Ok(r.bytes(n as usize)?.to_vec())
}

fn fixed_8_16(r: &mut Reader) -> Result<f64> {
    let b = r.bytes(3)?;
    Ok(b[0] as f64 + u16::from_be_bytes([b[1], b[2]]) as f64 / 65536.0)
}

pub(crate) fn parse_nlt(r: &mut Reader) -> Result<Nlt> {
    let component = r.u16()?;
    let (precision, signed) = bit_depth(r.u8()?, "NLT")?;
    let t = r.u8()?;
    let kind = match t {
        0 => NltKind::None,
        1 => {
            let e = fixed_8_16(r)?;
            let s = fixed_8_16(r)?;
            let t = fixed_8_16(r)?;
            let a = fixed_8_16(r)?;
            let b = fixed_8_16(r)?;
            if e == 0.0 || a == 0.0 || t > 0.0 && s == 0.0 {
                return Err(Error::invalid("NLT", "gamma curve has a zero divisor"));
            }
            NltKind::Gamma { e, s, t, a, b }
        }
        2 | 4 => {
            let points = r.u16()? as usize + 1;
            let dmin = r.u32()? as f64 / u32::MAX as f64;
            let dmax = r.u32()? as f64 / u32::MAX as f64;
            let bits = r.u8()?;
            if !(1..=32).contains(&bits) {
                return Err(Error::invalid("NLT", format!("{bits}-bit table values")));
            }
            if points < 2 || dmax <= dmin {
                return Err(Error::invalid(
                    "NLT",
                    format!("table of {points} points from {dmin} to {dmax}"),
                ));
            }
            let values = (0..points)
                .map(|_| match bits {
                    1..=8 => r.u8().map(u32::from),
                    9..=16 => r.u16().map(u32::from),
                    _ => r.u32(),
                })
                .collect::<Result<Vec<_>>>()?;
            NltKind::Lut {
                dmin,
                dmax,
                bits,
                values,
            }
        }
        3 => NltKind::SignMagnitude,
        t => return Err(Error::invalid("NLT", format!("type {t}"))),
    };
    Ok(Nlt {
        component,
        precision,
        signed,
        kind,
        complement: t == 4,
    })
}

pub(crate) fn parse_dco(r: &mut Reader, components: usize) -> Result<Vec<f64>> {
    let kind = r.u8()?;
    (0..components)
        .map(|_| {
            let offset = match kind {
                0 => f64::from(r.u8()?),
                1 => r.u16()? as i16 as f64,
                2 => f32::from_bits(r.u32()?) as f64,
                3 => f64::from_bits(r.u64()?),
                _ => return Err(Error::invalid("DCO", format!("offset type {kind}"))),
            };
            finite(offset, "DCO")
        })
        .collect()
}

pub(crate) fn parse_vms(r: &mut Reader) -> Result<Vms> {
    let component = r.u16()?;
    let s = r.u8()?;
    Ok(Vms {
        component,
        min_level: s & 0x7F,
        respect_blocks: s & 0x80 != 0,
        window: r.u8()?,
        bits_retained: r.u8()?,
        alpha: r.u8()?,
        beta: r.u8()?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MctArray {
    Dependency,
    Decorrelation,
    Offset,
}

fn check_series(
    what: &'static str,
    series: impl ExactSizeIterator<Item = (u16, Option<u16>)>,
) -> Result<()> {
    let count = series.len();
    for (i, (z, last)) in series.enumerate() {
        if z as usize != i || last.is_some_and(|last| last as usize + 1 != count) {
            return Err(Error::invalid(
                what,
                format!("segment {z} is number {i} of {count}"),
            ));
        }
    }
    Ok(())
}

pub fn mct_array(segments: &[&MctSegment], index: u8, kind: MctArray) -> Result<Option<Vec<f64>>> {
    if index == 0 {
        return Ok(None);
    }
    let want = match kind {
        MctArray::Dependency => 0,
        MctArray::Decorrelation => 1,
        MctArray::Offset => 2,
    };
    let mut parts: Vec<&&MctSegment> = segments
        .iter()
        .filter(|s| (s.imct & 0xFF) as u8 == index && (s.imct >> 8) & 3 == want)
        .collect();
    if parts.is_empty() {
        return Err(Error::invalid(
            "MCC",
            format!("refers to missing MCT array {index}"),
        ));
    }
    parts.sort_by_key(|s| s.z);
    check_series("MCT", parts.iter().map(|s| (s.z, s.last)))?;
    if parts.iter().any(|s| s.imct != parts[0].imct) {
        return Err(Error::invalid(
            "MCT",
            "segments of one array differ in type",
        ));
    }
    let ty = (parts[0].imct >> 10) & 3;
    let bytes: Vec<u8> = parts.iter().flat_map(|s| s.data.iter().copied()).collect();
    let mut r = Reader::new(&bytes, "MCT");
    let mut out = Vec::new();
    while !r.is_empty() {
        let value = match ty {
            0 => r.u16()? as i16 as f64,
            1 => r.u32()? as i32 as f64,
            2 => f32::from_bits(r.u32()?) as f64,
            _ => f64::from_bits(r.u64()?),
        };
        out.push(finite(value, "MCT")?);
    }
    Ok(Some(out))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collection {
    pub kind: u8,
    pub inputs: Vec<u16>,
    pub outputs: Vec<u16>,
    pub t: u32,
    pub offset: u32,
}

pub fn mcc_collections(segments: &[&MccSegment]) -> Result<Vec<Collection>> {
    let mut parts: Vec<&&MccSegment> = segments.iter().collect();
    parts.sort_by_key(|s| s.z);
    check_series("MCC", parts.iter().map(|s| (s.z, s.last)))?;
    let bytes: Vec<u8> = parts.iter().flat_map(|s| s.data.iter().copied()).collect();
    let mut r = Reader::new(&bytes, "MCC");
    let count = r.u16()?;
    let mut out = Vec::new();
    let indices = |r: &mut Reader| -> Result<Vec<u16>> {
        let n = r.u16()?;
        let wide = n & 0x8000 != 0;
        (0..n & 0x7FFF)
            .map(|_| if wide { r.u16() } else { r.u8().map(u16::from) })
            .collect()
    };
    for _ in 0..count {
        let kind = r.u8()? & 3;
        let inputs = indices(&mut r)?;
        let outputs = indices(&mut r)?;
        let t = r.bytes(3)?;
        let t = (t[0] as u32) << 16 | (t[1] as u32) << 8 | t[2] as u32;
        let offset = if kind == 3 { r.u32()? } else { 0 };
        out.push(Collection {
            kind,
            inputs,
            outputs,
            t,
            offset,
        });
    }
    if !r.is_empty() {
        return Err(Error::invalid(
            "MCC",
            format!("{} bytes past the last collection", r.remaining()),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_two_bit_strings() {
        let d = parse_dfs(&mut Reader::new(&[0, 1, 3, 0x6C], "t")).unwrap();
        assert_eq!(d.splits, vec![1, 2, 3]);
        let a = parse_ads(&mut Reader::new(&[1, 2, 0xE0, 8, 0x05, 0x56], "t")).unwrap();
        assert_eq!(a.sublevels, vec![3, 2]);
        assert_eq!(a.structure, vec![0, 0, 1, 1, 1, 1, 1, 2]);
    }

    #[test]
    fn reads_quad_floats() {
        let mut b = [0u8; 16];
        b[0] = 0x3F;
        b[1] = 0xFF;
        b[2] = 0x80;
        assert_eq!(f128_to_f64(&b), 1.5);
    }

    fn mct(z: u16, last: Option<u16>, imct: u16, value: f32) -> MctSegment {
        MctSegment {
            z,
            last,
            imct,
            data: value.to_be_bytes().to_vec(),
        }
    }

    #[test]
    fn mct_segments_of_one_array_are_checked() {
        // T.801 Imct: 32-bit floats, a decorrelation array, index 1
        const FLOATS: u16 = 0x0901;
        const INTEGERS: u16 = 0x0501;
        let read = |segments: &[MctSegment]| {
            let segments: Vec<_> = segments.iter().collect();
            mct_array(&segments, 1, MctArray::Decorrelation)
        };
        let first = mct(0, Some(1), FLOATS, 1.5);
        let joined = read(&[mct(1, None, FLOATS, 2.5), first.clone()]).unwrap();
        assert_eq!(joined, Some(vec![1.5, 2.5]));
        for (segments, expected) in [
            (vec![first.clone()], "segment 0 is number 0 of 1"),
            (
                vec![first.clone(), mct(2, None, FLOATS, 2.5)],
                "segment 2 is number 1 of 2",
            ),
            (vec![first, mct(1, None, INTEGERS, 2.5)], "differ in type"),
            (vec![mct(0, Some(0), FLOATS, f32::NAN)], "value NaN"),
        ] {
            let error = read(&segments).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn bytes_past_the_last_collection_are_an_error() {
        let collections = |data: &[u8]| {
            let segment = MccSegment {
                z: 0,
                last: Some(0),
                index: 1,
                data: data.to_vec(),
            };
            mcc_collections(&[&segment])
        };
        assert_eq!(collections(&[0, 0]).unwrap(), []);
        let error = collections(&[0, 0, 9]).unwrap_err().to_string();
        assert!(
            error.contains("1 bytes past the last collection"),
            "{error}"
        );
    }
}
