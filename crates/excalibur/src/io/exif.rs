use super::Tag;
use super::tiff::{Layout, Order, directory, entries_at, header, tag_of, write_directory};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Exif {
    pub image: Vec<Tag>,
    pub photo: Vec<Tag>,
    pub gps: Vec<Tag>,
    pub interoperability: Vec<Tag>,
}

pub(super) const PHOTO_DIRECTORY: u16 = 34665;
pub(super) const GPS_DIRECTORY: u16 = 34853;
const INTEROPERABILITY_DIRECTORY: u16 = 40965;

// description, make, model, orientation, software, date, artist, copyright
const IMAGE_TAGS: [u16; 8] = [270, 271, 272, 274, 305, 306, 315, 33432];

fn linked(
    data: &[u8],
    (order, layout): (Order, Layout),
    tags: &mut Vec<Tag>,
    pointer: u16,
) -> Result<Vec<Tag>> {
    let Some(at) = tags.iter().position(|t| t.tag == pointer) else {
        return Ok(Vec::new());
    };
    let link = tags.remove(at);
    // 4 and 13 are 32-bit offsets, 16 and 18 the BigTIFF ones
    if link.count != 1 || !matches!(link.kind, 4 | 13 | 16 | 18) {
        return Err(Error::invalid(
            "EXIF",
            format!("tag {pointer} is no directory offset"),
        ));
    }
    let offset = link.data.iter().rev().fold(0, |v, &b| (v << 8) | b as u64);
    let list = entries_at(data, order, layout, offset)?;
    Ok(list.iter().map(|e| tag_of(order, e)).collect())
}

impl Exif {
    pub fn parse(data: &[u8]) -> Result<Exif> {
        let (order, layout, first) = header(data)?;
        Self::read(data, (order, layout), first)
    }

    pub(super) fn read(data: &[u8], format: (Order, Layout), first: u64) -> Result<Exif> {
        let list = entries_at(data, format.0, format.1, first)?;
        let mut image: Vec<Tag> = list.iter().map(|e| tag_of(format.0, e)).collect();
        let mut photo = linked(data, format, &mut image, PHOTO_DIRECTORY)?;
        let gps = linked(data, format, &mut image, GPS_DIRECTORY)?;
        let interoperability = linked(data, format, &mut photo, INTEROPERABILITY_DIRECTORY)?;
        image.retain(|t| IMAGE_TAGS.contains(&t.tag));
        Ok(Exif {
            image,
            photo,
            gps,
            interoperability,
        })
    }

    pub(super) fn write_directories(
        &self,
        out: &mut Vec<u8>,
        start: u64,
        layout: Layout,
    ) -> Result<Vec<Tag>> {
        let mut photo = self.photo.clone();
        if !self.interoperability.is_empty() {
            let at = write_directory(out, start, &self.interoperability, layout)?;
            photo.push(layout.pointer(INTEROPERABILITY_DIRECTORY, at));
        }
        let at = write_directory(out, start, &photo, layout)?;
        let mut image = self.image.clone();
        image.push(layout.pointer(PHOTO_DIRECTORY, at));
        if !self.gps.is_empty() {
            let at = write_directory(out, start, &self.gps, layout)?;
            image.push(layout.pointer(GPS_DIRECTORY, at));
        }
        Ok(image)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let layout = Layout { big: false };
        let mut out = b"II*\0\0\0\0\0".to_vec();
        let image = self.write_directories(&mut out, 0, layout)?;
        let first = out.len().next_multiple_of(2);
        out.resize(first, 0);
        out.extend(directory(image, first as u64, layout)?);
        out[4..8].copy_from_slice(&(first as u32).to_le_bytes());
        Ok(out)
    }
}

pub(crate) fn check_iptc(mut data: &[u8]) -> Result<()> {
    let bad = |detail: &str| Err(Error::invalid("IPTC", detail.to_string()));
    if data.first() != Some(&0x1C) {
        return bad("no dataset first");
    }
    while let Some(&marker) = data.first() {
        // TIFF writers pad IPTC with zeros to whole 32-bit words
        if data.len() < 4 && data.iter().all(|&b| b == 0) {
            return Ok(());
        }
        let Some(&[_, _, _, high, low]) = data.first_chunk::<5>() else {
            return bad("a dataset is cut short");
        };
        if marker != 0x1C {
            return bad("bytes between datasets");
        }
        let size = u16::from_be_bytes([high, low]) as usize;
        let (head, size) = match size {
            0..0x8000 => (5, size),
            // the low 15 bits of a long dataset count the bytes of its length
            _ => {
                let Some(length) = data.get(5..5 + (size & 0x7FFF)).filter(|l| l.len() <= 4) else {
                    return bad("a dataset length is too long");
                };
                let value = length.iter().fold(0, |v, &b| (v << 8) | b as usize);
                (5 + length.len(), value)
            }
        };
        let Some(rest) = data.get(head..).and_then(|rest| rest.get(size..)) else {
            return bad("a dataset is cut short");
        };
        data = rest;
    }
    Ok(())
}
