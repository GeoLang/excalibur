use std::ops::Range;

use crate::error::{Error, Result};
use crate::jp2::{FileType, JBox, Jp2, Stream, boxes_within, is_jp2, parse_boxes};
use crate::reader::Reader;
use crate::{Codestream, Document};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub sample: Range<usize>,
    pub duration: u32,
    description: usize,
}

#[derive(Debug, Clone)]
pub struct Movie {
    pub timescale: u32,
    pub frames: Vec<Frame>,
    descriptions: Vec<Jp2>,
}

pub fn is_movie(data: &[u8]) -> bool {
    is_jp2(data)
        && data.get(16..20) == Some(b"ftyp")
        && matches!(data.get(20..24), Some(b"mjp2" | b"mj2s"))
}

fn unsupported(detail: impl Into<String>) -> Error {
    Error::Unsupported {
        what: "Motion JPEG 2000 file",
        detail: detail.into(),
    }
}

fn only(mut found: Vec<JBox>, kind: &[u8; 4]) -> Result<JBox> {
    found.retain(|b| &b.kind == kind);
    match found.len() {
        1 => Ok(found.remove(0)),
        n => Err(Error::invalid(
            "Motion JPEG 2000 file",
            format!(
                "{n} '{}' boxes where there must be one",
                String::from_utf8_lossy(kind)
            ),
        )),
    }
}

fn only_child(data: &[u8], parent: &Range<usize>, kind: &[u8; 4]) -> Result<JBox> {
    only(boxes_within(data, parent)?, kind)
}

struct FullBox<'a> {
    version: u8,
    flags: u32,
    body: Reader<'a>,
}

fn full_box<'a>(data: &'a [u8], b: &JBox, what: &'static str) -> Result<FullBox<'a>> {
    let mut body = Reader::at(&data[b.payload.clone()], b.payload.start, what);
    let word = body.u32()?;
    Ok(FullBox {
        version: (word >> 24) as u8,
        flags: word & 0xFF_FFFF,
        body,
    })
}

fn table<'a>(data: &'a [u8], b: &JBox, what: &'static str) -> Result<Reader<'a>> {
    match full_box(data, b, what)? {
        FullBox {
            version: 0, body, ..
        } => Ok(body),
        FullBox { version, .. } => Err(unsupported(format!("{what} box of version {version}"))),
    }
}

fn is_video(data: &[u8], track: &JBox) -> Result<bool> {
    let media = only_child(data, &track.payload, b"mdia")?;
    let handler = only_child(data, &media.payload, b"hdlr")?;
    let mut fields = table(data, &handler, "hdlr")?;
    fields.u32()?;
    Ok(fields.bytes(4)? == b"vide")
}

fn timescale(data: &[u8], media: &JBox) -> Result<u32> {
    let header = only_child(data, &media.payload, b"mdhd")?;
    let mut header = full_box(data, &header, "mdhd")?;
    let times = match header.version {
        0 => 8,
        1 => 16,
        v => return Err(unsupported(format!("mdhd box of version {v}"))),
    };
    header.body.bytes(times)?;
    match header.body.u32()? {
        0 => Err(Error::invalid("mdhd", "timescale of 0")),
        timescale => Ok(timescale),
    }
}

fn check_media_is_inside(data: &[u8], information: &JBox) -> Result<()> {
    const SELF_CONTAINED: u32 = 1;
    let references = only_child(data, &information.payload, b"dinf")?;
    let references = only_child(data, &references.payload, b"dref")?;
    let mut fields = table(data, &references, "dref")?;
    fields.u32()?;
    for reference in boxes_within(data, &(fields.offset()..references.payload.end))? {
        if full_box(data, &reference, "dref")?.flags & SELF_CONTAINED == 0 {
            return Err(unsupported("frames are in another file"));
        }
    }
    Ok(())
}

fn descriptions(data: &[u8], samples: &JBox, file_type: &FileType) -> Result<Vec<Jp2>> {
    // ISO/IEC 14496-12 puts 78 bytes of fields before the boxes of a visual sample entry
    const VISUAL_FIELDS: usize = 78;
    let b = only_child(data, &samples.payload, b"stsd")?;
    let mut fields = table(data, &b, "stsd")?;
    fields.u32()?;
    boxes_within(data, &(fields.offset()..b.payload.end))?
        .iter()
        .map(|entry| {
            if &entry.kind != b"mjp2" {
                return Err(unsupported(format!(
                    "video coded as '{}'",
                    entry.kind_str()
                )));
            }
            if entry.payload.len() < VISUAL_FIELDS {
                return Err(Error::Truncated {
                    what: "mjp2",
                    offset: entry.offset,
                });
            }
            let boxes = entry.payload.start + VISUAL_FIELDS..entry.payload.end;
            let header = only_child(data, &boxes, b"jp2h")?;
            Jp2::from_boxes(data, vec![header], file_type.clone(), Vec::new())
        })
        .collect()
}

fn sample_sizes(data: &[u8], samples: &JBox) -> Result<Vec<u32>> {
    let b = only_child(data, &samples.payload, b"stsz")?;
    let mut fields = table(data, &b, "stsz")?;
    let (shared, count) = (fields.u32()?, fields.u32()?);
    if shared == 0 {
        return (0..count).map(|_| fields.u32()).collect();
    }
    if u64::from(shared) * u64::from(count) > data.len() as u64 {
        return Err(Error::invalid(
            "stsz",
            format!("{count} frames of {shared} bytes are more than the file"),
        ));
    }
    Ok(vec![shared; count as usize])
}

fn chunk_offsets(data: &[u8], samples: &JBox) -> Result<Vec<u64>> {
    let mut found = boxes_within(data, &samples.payload)?;
    found.retain(|b| matches!(&b.kind, b"stco" | b"co64"));
    let [b] = &found[..] else {
        return Err(Error::invalid(
            "stbl",
            format!("{} chunk offset boxes where there must be one", found.len()),
        ));
    };
    let mut fields = table(data, b, "chunk offsets")?;
    let count = fields.u32()?;
    (0..count)
        .map(|_| match &b.kind {
            b"co64" => fields.u64(),
            _ => fields.u32().map(u64::from),
        })
        .collect()
}

struct ChunkRun {
    first_chunk: u32,
    frames_per_chunk: u32,
    description: usize,
}

fn chunk_runs(data: &[u8], samples: &JBox, descriptions: usize) -> Result<Vec<ChunkRun>> {
    let b = only_child(data, &samples.payload, b"stsc")?;
    let mut fields = table(data, &b, "stsc")?;
    let count = fields.u32()?;
    let mut runs: Vec<ChunkRun> = Vec::new();
    for _ in 0..count {
        let first_chunk = fields.u32()?;
        let frames_per_chunk = fields.u32()?;
        let description = fields.u32()? as usize;
        let is_in_order = match runs.last() {
            None => first_chunk == 1,
            Some(last) => first_chunk > last.first_chunk,
        };
        if !is_in_order {
            return Err(Error::invalid(
                "stsc",
                format!("chunk {first_chunk} is out of order"),
            ));
        }
        if !(1..=descriptions).contains(&description) {
            return Err(Error::invalid(
                "stsc",
                format!("no sample description {description}"),
            ));
        }
        runs.push(ChunkRun {
            first_chunk,
            frames_per_chunk,
            description: description - 1,
        });
    }
    Ok(runs)
}

fn durations(data: &[u8], samples: &JBox, frames: usize) -> Result<Vec<u32>> {
    let b = only_child(data, &samples.payload, b"stts")?;
    let mut fields = table(data, &b, "stts")?;
    let count = fields.u32()?;
    let mut out = Vec::new();
    for _ in 0..count {
        let (repeats, duration) = (fields.u32()? as usize, fields.u32()?);
        if repeats > frames - out.len() {
            return Err(Error::invalid(
                "stts",
                format!("more durations than the {frames} frames"),
            ));
        }
        out.resize(out.len() + repeats, duration);
    }
    if out.len() < frames {
        return Err(Error::invalid(
            "stts",
            format!("{} durations for {frames} frames", out.len()),
        ));
    }
    Ok(out)
}

fn frames(data: &[u8], samples: &JBox, descriptions: usize) -> Result<Vec<Frame>> {
    let sizes = sample_sizes(data, samples)?;
    let durations = durations(data, samples, sizes.len())?;
    let runs = chunk_runs(data, samples, descriptions)?;
    let mut left = sizes.iter().zip(durations);
    let mut out = Vec::with_capacity(sizes.len());
    let mut later_runs = runs.iter().peekable();
    let mut run = None;
    for (chunk, offset) in (1u32..).zip(chunk_offsets(data, samples)?) {
        run = later_runs.next_if(|r| r.first_chunk == chunk).or(run);
        let run = run.ok_or_else(|| Error::invalid("stsc", "no entries"))?;
        let mut start = offset;
        for _ in 0..run.frames_per_chunk {
            let (&size, duration) = left.next().ok_or_else(|| {
                Error::invalid(
                    "stsc",
                    format!("chunks have more than the {} frames", sizes.len()),
                )
            })?;
            let end = start
                .checked_add(u64::from(size))
                .filter(|&end| end <= data.len() as u64)
                .ok_or_else(|| {
                    Error::invalid("stbl", format!("frame {} is outside the file", out.len()))
                })?;
            out.push(Frame {
                sample: start as usize..end as usize,
                duration,
                description: run.description,
            });
            start = end;
        }
    }
    if out.len() < sizes.len() {
        return Err(Error::invalid(
            "stsc",
            format!("chunks have {} of {} frames", out.len(), sizes.len()),
        ));
    }
    Ok(out)
}

impl Movie {
    pub fn parse(data: &[u8]) -> Result<Movie> {
        if !is_movie(data) {
            return Err(Error::invalid("Motion JPEG 2000 file", "no mjp2 brand"));
        }
        let boxes = parse_boxes(data)?;
        let file_type = FileType::parse(data, &only(boxes.clone(), b"ftyp")?)?;
        let movie = only(boxes, b"moov")?;
        let boxes = boxes_within(data, &movie.payload)?;
        if boxes.iter().any(|b| &b.kind == b"mvex") {
            return Err(unsupported("frames are in movie fragments"));
        }
        let mut tracks = Vec::new();
        for track in boxes.iter().filter(|b| &b.kind == b"trak") {
            if is_video(data, track)? {
                tracks.push(track);
            }
        }
        let [track] = tracks[..] else {
            return Err(unsupported(format!("{} video tracks", tracks.len())));
        };
        let media = only_child(data, &track.payload, b"mdia")?;
        let information = only_child(data, &media.payload, b"minf")?;
        check_media_is_inside(data, &information)?;
        let samples = only_child(data, &information.payload, b"stbl")?;
        let descriptions = descriptions(data, &samples, &file_type)?;
        Ok(Movie {
            timescale: timescale(data, &media)?,
            frames: frames(data, &samples, descriptions.len())?,
            descriptions,
        })
    }

    pub fn seconds(&self) -> f64 {
        let ticks: u64 = self.frames.iter().map(|f| u64::from(f.duration)).sum();
        ticks as f64 / f64::from(self.timescale)
    }

    pub fn frame(&self, data: &[u8], index: usize) -> Result<Document> {
        Document::with_file(
            data,
            self.frame_file(data, index)?,
            false,
            Codestream::parse_with,
        )
    }

    pub fn frame_strict(&self, data: &[u8], index: usize) -> Result<Document> {
        Document::with_file(
            data,
            self.frame_file(data, index)?,
            true,
            Codestream::parse_with,
        )
    }

    fn frame_file(&self, data: &[u8], index: usize) -> Result<Jp2> {
        let frame = self.frames.get(index).ok_or_else(|| {
            Error::invalid(
                "frame",
                format!("no frame {index} of {}", self.frames.len()),
            )
        })?;
        let mut codestreams = boxes_within(data, &frame.sample)?;
        codestreams.retain(|b| &b.kind == b"jp2c");
        let [codestream] = &codestreams[..] else {
            return Err(unsupported(format!(
                "frame {index} has {} codestreams, only one a frame is read",
                codestreams.len()
            )));
        };
        let mut file = self.descriptions[frame.description].clone();
        file.codestreams = vec![Stream::Fragments(vec![codestream.payload.clone()])];
        Ok(file)
    }
}
