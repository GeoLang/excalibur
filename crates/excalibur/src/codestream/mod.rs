pub mod markers;
pub mod params;
pub mod part2;

use std::collections::BTreeMap;
use std::ops::Range;

use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::io::source::{self, Download, Origin};
use crate::reader::Reader;
pub use params::*;
pub use part2::Part2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSegment {
    pub marker: u16,
    pub offset: usize,
    pub body: Range<usize>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeaderParams {
    pub cod: Option<Cod>,
    pub coc: BTreeMap<u16, Coc>,
    pub qcd: Option<Quantization>,
    pub qcc: BTreeMap<u16, Qcc>,
    pub rgn: BTreeMap<u16, Rgn>,
    pub poc: Vec<PocEntry>,
    pub comments: Vec<Comment>,
    pub part2: Part2,
    pub other: Vec<RawSegment>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TilePart {
    pub tile: u16,
    pub part: u8,
    pub parts: u8,
    pub offset: usize,
    pub header: HeaderParams,
    pub ppt: Vec<(u8, Range<usize>)>,
    pub plt: Vec<(u8, Range<usize>)>,
    pub data: Range<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Codestream {
    pub siz: Siz,
    pub cap: Option<Capabilities>,
    pub main: HeaderParams,
    pub tlm: Vec<(u8, Vec<TlmEntry>)>,
    pub plm: Vec<(u8, Range<usize>)>,
    pub ppm: Vec<(u8, Range<usize>)>,
    pub crg: Vec<(u16, u16)>,
    pub tile_parts: Vec<TilePart>,
    pub has_eoc: bool,
    pub length: usize,
    pub strict: bool,
    pub exact: bool,
    pub precise: bool,
    pub tolerance: f32,
    pub true_zero: bool,
    pub warnings: Vec<Error>,
    pub(crate) main_header_end: usize,
    by_tile: Vec<Vec<u32>>,
    indexed: usize,
    walk: SotWalk,
}

struct Move {
    from: Range<usize>,
    to: usize,
}

pub(crate) struct TileAlone {
    pub(crate) codestream: Codestream,
    moves: Vec<Move>,
}

impl TileAlone {
    pub(crate) fn place(&self, start: usize) -> usize {
        let moved = self.moves.iter().find(|m| m.from.contains(&start));
        let moved = moved.expect("only bytes of the main header and of this tile are placed");
        start - moved.from.start + moved.to
    }
}

struct Segment<'a> {
    marker: u16,
    offset: usize,
    body: Reader<'a>,
    range: Range<usize>,
}

impl Segment<'_> {
    fn check_read(&self) -> Result<()> {
        match self.body.remaining() {
            0 => Ok(()),
            n => Err(Error::invalid(
                markers::name(self.marker),
                format!("{n} bytes past the end of its fields"),
            )),
        }
    }
}

fn repeated(marker: u16) -> Error {
    Error::invalid(markers::name(marker), "appears twice in one header")
}

fn set_once<T>(slot: &mut Option<T>, marker: u16, value: T) -> Result<()> {
    match slot.replace(value) {
        None => Ok(()),
        Some(_) => Err(repeated(marker)),
    }
}

fn insert_once<T>(map: &mut BTreeMap<u16, T>, marker: u16, component: u16, value: T) -> Result<()> {
    match map.insert(component, value) {
        None => Ok(()),
        Some(_) => Err(repeated(marker)),
    }
}

fn push_packed_headers(list: &mut Vec<(u8, Range<usize>)>, seg: &mut Segment) -> Result<()> {
    let index = seg.body.u8()?;
    if list.iter().any(|&(z, _)| z == index) {
        return Err(Error::invalid(
            markers::name(seg.marker),
            format!("index {index} appears twice"),
        ));
    }
    list.push((index, seg.range.start + 1..seg.range.end));
    Ok(())
}

fn next_segment<'a>(r: &mut Reader<'a>) -> Result<Segment<'a>> {
    let offset = r.offset();
    let marker = r.u16()?;
    if marker < 0xFF01 {
        return Err(Error::BadMarker {
            expected: "a marker",
            found: marker,
            offset,
        });
    }
    if markers::has_no_segment(marker) {
        let body = r.sub(0, "marker")?;
        return Ok(Segment {
            marker,
            offset,
            body,
            range: r.offset()..r.offset(),
        });
    }
    let len = r.u16()? as usize;
    if len < 2 {
        return Err(Error::invalid(
            markers::name(marker),
            format!("segment length {len}"),
        ));
    }
    let start = r.offset();
    let body = r.sub(len - 2, markers::name(marker))?;
    Ok(Segment {
        marker,
        offset,
        body,
        range: start..start + len - 2,
    })
}

fn header_param(params: &mut HeaderParams, siz: &Siz, seg: &mut Segment) -> Result<bool> {
    let r = &mut seg.body;
    match seg.marker {
        markers::COD => set_once(&mut params.cod, seg.marker, Cod::parse(r, siz.rsiz)?)?,
        markers::COC => {
            let component = siz.component_index(r)?;
            let style = r.u8()?;
            let coding = ComponentCoding::parse(r, style, siz.rsiz)?;
            let coc = Coc {
                component,
                style,
                coding,
            };
            insert_once(&mut params.coc, seg.marker, component, coc)?;
        }
        markers::QCD => set_once(&mut params.qcd, seg.marker, Quantization::parse(r)?)?,
        markers::QCC => {
            let component = siz.component_index(r)?;
            let qcc = Qcc {
                component,
                quantization: Quantization::parse(r)?,
            };
            insert_once(&mut params.qcc, seg.marker, component, qcc)?;
        }
        markers::RGN => {
            let component = siz.component_index(r)?;
            let rgn = Rgn::parse(r, component)?;
            insert_once(&mut params.rgn, seg.marker, component, rgn)?;
        }
        markers::POC => params.poc.extend(parse_poc(r, siz.components.len())?),
        markers::DFS => {
            let dfs = part2::parse_dfs(r)?;
            if params.part2.dfs.iter().any(|d| d.index == dfs.index) {
                return Err(repeated(seg.marker));
            }
            params.part2.dfs.push(dfs);
        }
        markers::ADS => {
            let ads = part2::parse_ads(r)?;
            if params.part2.ads.iter().any(|a| a.index == ads.index) {
                return Err(repeated(seg.marker));
            }
            params.part2.ads.push(ads);
        }
        markers::ATK => {
            let atk = part2::parse_atk(r)?;
            if params.part2.atk.iter().any(|a| a.index == atk.index) {
                return Err(repeated(seg.marker));
            }
            params.part2.atk.push(atk);
        }
        markers::CBD => set_once(&mut params.part2.cbd, seg.marker, part2::parse_cbd(r)?)?,
        markers::MCT => params.part2.mct.push(part2::parse_mct(r)?),
        markers::MCC => params.part2.mcc.push(part2::parse_mcc(r)?),
        markers::MCO => set_once(&mut params.part2.mco, seg.marker, part2::parse_mco(r)?)?,
        markers::NLT => {
            let nlt = part2::parse_nlt(r)?;
            if params
                .part2
                .nlt
                .iter()
                .any(|n| n.component == nlt.component)
            {
                return Err(repeated(seg.marker));
            }
            params.part2.nlt.push(nlt);
        }
        markers::DCO => {
            let dco = part2::parse_dco(r, siz.components.len())?;
            set_once(&mut params.part2.dco, seg.marker, dco)?;
        }
        markers::VMS => params.part2.vms.push(part2::parse_vms(r)?),
        markers::COM => {
            let registration = r.u16()?;
            params.comments.push(Comment {
                registration,
                data: r.rest().to_vec(),
            });
        }
        _ => return Ok(false),
    }
    seg.check_read()?;
    Ok(true)
}

fn next_sot(data: &[u8], from: usize) -> Option<usize> {
    data.get(from..)?
        .windows(4)
        .position(|w| w == [0xFF, 0x90, 0x00, 0x0A])
        .map(|p| from + p)
}

// hercules: 12 byte reads take 0.4 to 1 us from the page cache and about 90 us from nvme
const SLOW_READ: Duration = Duration::from_micros(20);

// japan: one cached 12 byte ReadFile in a thousand takes over 20 us, never two in a row
const SLOW_READS_BEFORE_WINDOWS: u32 = 3;

// windows made TCI cold regions (43 KB tile-parts) 2.5x faster and 650 KB tile-parts slower
const WINDOW_BYTES: usize = 256 << 10;

const FIRST_READ_BYTES: usize = 4096;

// linux with the hpet clock takes 1.3 us for each clock read, as long as a cached header read
const CACHED_READS_PER_TIMING: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct ReadCounts {
    reads: usize,
    header_bytes: usize,
    consecutive_slow_reads: u32,
    parts: usize,
    part_bytes: usize,
}

#[derive(Debug, Clone)]
struct SotWalk {
    next_sot: usize,
    last_tile_start: usize,
    finished: bool,
    ends_with_eoc: bool,
    seeks_with_tlm: bool,
    damaged_tiles: Vec<u16>,
    counts: ReadCounts,
}

impl PartialEq for SotWalk {
    fn eq(&self, other: &Self) -> bool {
        // disk read times differ between two parses of the same file
        let SotWalk {
            next_sot,
            last_tile_start,
            finished,
            ends_with_eoc,
            seeks_with_tlm,
            damaged_tiles,
            counts: _,
        } = self;
        *next_sot == other.next_sot
            && *last_tile_start == other.last_tile_start
            && *finished == other.finished
            && *ends_with_eoc == other.ends_with_eoc
            && *seeks_with_tlm == other.seeks_with_tlm
            && *damaged_tiles == other.damaged_tiles
    }
}

struct HeaderReads<'d> {
    data: &'d [u8],
    origin: Option<(Origin, u64)>,
    download: Option<Download>,
    held: Vec<u8>,
    held_start: usize,
    counts: ReadCounts,
}

impl<'d> HeaderReads<'d> {
    fn new(data: &'d [u8], counts: ReadCounts) -> Self {
        HeaderReads {
            data,
            // linux reads megabytes around each page fault in a cold mapped file
            origin: source::origin_of(data),
            download: None,
            held: Vec::new(),
            held_start: 0,
            counts,
        }
    }

    fn header_read_bytes(&self) -> usize {
        match self.counts.header_bytes {
            0 => FIRST_READ_BYTES,
            longest => longest.next_multiple_of(256),
        }
    }

    #[cfg(feature = "remote")]
    fn read_ahead(&self, starts: impl Iterator<Item = usize>) -> Result<()> {
        let Some((Origin::Remote(remote), base)) = &self.origin else {
            return Ok(());
        };
        let (bytes, end) = (2 * self.header_read_bytes(), self.data.len());
        let spans = starts
            .map(|start| base + start.min(end) as u64..base + (start + bytes).min(end) as u64)
            .collect();
        Ok(remote.keep(spans)?)
    }

    fn bytes(&mut self, start: usize, len: usize) -> Result<&[u8]> {
        let len = len.min(self.data.len().saturating_sub(start));
        let Some((origin, base)) = &self.origin else {
            return Ok(&self.data[start..start + len]);
        };
        let held = start >= self.held_start && start + len <= self.held_start + self.held.len();
        if !held {
            let counts = &self.counts;
            let short_parts =
                counts.parts > 0 && counts.part_bytes / counts.parts < WINDOW_BYTES / 2;
            let window_len = WINDOW_BYTES.min(self.data.len() - start);
            let slow = counts.consecutive_slow_reads >= SLOW_READS_BEFORE_WINDOWS;
            let window = short_parts && slow && len <= window_len;
            self.held.resize(if window { window_len } else { len }, 0);
            #[cfg(feature = "remote")]
            if let (Origin::Remote(remote), Some(download)) = (origin, &mut self.download) {
                let from = base + start as u64;
                remote.wait_for(from..from + self.held.len() as u64, download)?;
            }
            let counts = &mut self.counts;
            let timed = !window
                && (counts.consecutive_slow_reads > 0
                    || counts.reads.is_multiple_of(CACHED_READS_PER_TIMING));
            counts.reads += 1;
            let started = timed.then(Instant::now);
            origin.read_exact_at(&mut self.held, base + start as u64)?;
            self.held_start = start;
            if let Some(started) = started {
                let slow_read = started.elapsed() > SLOW_READ;
                counts.consecutive_slow_reads = if slow_read {
                    counts.consecutive_slow_reads + 1
                } else {
                    0
                };
            }
        }
        let from = start - self.held_start;
        Ok(&self.held[from..from + len])
    }
}

#[cfg(feature = "remote")]
#[derive(Default)]
struct TlmHeaders {
    starts: Vec<usize>,
    at_once: usize,
    last_read: Option<usize>,
}

#[cfg(feature = "remote")]
impl TlmHeaders {
    fn read_from(&mut self, offset: usize, reads: &HeaderReads) -> Result<()> {
        let is_length_known = reads.counts.parts > 0;
        if !is_length_known || self.last_read.is_some_and(|last| offset <= last) {
            return Ok(());
        }
        let Ok(at) = self.starts.binary_search(&offset) else {
            return Ok(());
        };
        let next = &self.starts[at..];
        let next = &next[..next.len().min(self.at_once)];
        self.last_read = next.last().copied();
        reads.read_ahead(next.iter().copied())
    }
}

impl Codestream {
    pub fn parse(data: &[u8]) -> Result<Codestream> {
        Self::parse_with(data, false)
    }

    pub fn parse_strict(data: &[u8]) -> Result<Codestream> {
        Self::parse_with(data, true)
    }

    pub(crate) fn parse_with(data: &[u8], strict: bool) -> Result<Codestream> {
        let mut cs = Self::parse_main_header(data, strict)?;
        cs.walk_all(data)?;
        Ok(cs)
    }

    pub(crate) fn parse_main_header(data: &[u8], strict: bool) -> Result<Codestream> {
        let mut r = Reader::new(data, "codestream");
        let first = r.u16()?;
        if first != markers::SOC {
            return Err(Error::BadMarker {
                expected: "SOC",
                found: first,
                offset: 0,
            });
        }
        let mut seg = next_segment(&mut r)?;
        if seg.marker != markers::SIZ {
            return Err(Error::BadMarker {
                expected: "SIZ",
                found: seg.marker,
                offset: seg.offset,
            });
        }
        let siz = Siz::parse(&mut seg.body)?;
        seg.check_read()?;
        let mut warnings = Vec::new();
        match siz.check_profile() {
            Err(e) if !strict => warnings.push(e),
            checked => checked?,
        }
        let mut cs = Codestream {
            siz,
            cap: None,
            main: HeaderParams::default(),
            tlm: Vec::new(),
            plm: Vec::new(),
            ppm: Vec::new(),
            crg: Vec::new(),
            tile_parts: Vec::new(),
            has_eoc: false,
            length: data.len(),
            strict,
            exact: false,
            precise: false,
            tolerance: 0.0,
            true_zero: false,
            warnings,
            main_header_end: 0,
            by_tile: Vec::new(),
            indexed: 0,
            walk: SotWalk {
                next_sot: 0,
                last_tile_start: 0,
                finished: false,
                ends_with_eoc: false,
                seeks_with_tlm: false,
                damaged_tiles: Vec::new(),
                counts: ReadCounts::default(),
            },
        };

        loop {
            if r.is_empty() {
                // A codestream that stops after a main header with all a picture needs is a
                // picture with none of its tiles, as one cut anywhere later is one with some.
                if strict || cs.main.cod.is_none() || cs.main.qcd.is_none() {
                    return Err(Error::Truncated {
                        what: "main header",
                        offset: r.offset(),
                    });
                }
                break;
            }
            if r.peek_u16() == Some(markers::SOT) {
                break;
            }
            let mut seg = next_segment(&mut r)?;
            if header_param(&mut cs.main, &cs.siz, &mut seg)? {
                continue;
            }
            match seg.marker {
                markers::CAP => {
                    let cap = Capabilities::parse(&mut seg.body)?;
                    seg.check_read()?;
                    set_once(&mut cs.cap, seg.marker, cap)?;
                }
                markers::TLM => cs.tlm.push(parse_tlm(&mut seg.body)?),
                markers::PLM => {
                    let z = seg.body.u8()?;
                    cs.plm.push((z, seg.range.start + 1..seg.range.end));
                }
                markers::PPM => push_packed_headers(&mut cs.ppm, &mut seg)?,
                markers::CRG => {
                    if !cs.crg.is_empty() {
                        return Err(repeated(seg.marker));
                    }
                    for _ in 0..cs.siz.components.len() {
                        let x = seg.body.u16()?;
                        let y = seg.body.u16()?;
                        cs.crg.push((x, y));
                    }
                    seg.check_read()?;
                }
                markers::SOD
                | markers::EOC
                | markers::SOC
                | markers::SIZ
                | markers::PLT
                | markers::PPT
                | markers::SOP
                | markers::EPH => {
                    return Err(Error::BadMarker {
                        expected: "a main header marker",
                        found: seg.marker,
                        offset: seg.offset,
                    });
                }
                _ => cs.main.other.push(RawSegment {
                    marker: seg.marker,
                    offset: seg.offset,
                    body: seg.range.clone(),
                }),
            }
        }
        match &cs.main.cod {
            Some(cod) => cs.siz.take_overlap(cod.coding.sso)?,
            None => return Err(Error::invalid("main header", "COD is missing")),
        }
        if cs.main.qcd.is_none() {
            return Err(Error::invalid("main header", "QCD is missing"));
        }
        cs.check_components(&cs.main)?;

        let mut reads = HeaderReads::new(data, ReadCounts::default());
        cs.walk.ends_with_eoc = data.len() >= 2 && reads.bytes(data.len() - 2, 2)? == [0xFF, 0xD9];
        cs.main_header_end = r.offset();
        cs.walk.next_sot = r.offset();
        // PPM and PLM list packets by the order of all tile-parts in the file
        cs.walk.seeks_with_tlm = !cs.tlm.is_empty() && cs.ppm.is_empty() && cs.plm.is_empty();
        Ok(cs)
    }

    pub(crate) fn walk_all(&mut self, data: &[u8]) -> Result<()> {
        self.forget_tlm_tiles();
        self.walk_to_the_end(data, &mut None)
    }

    pub(crate) fn walk_to_the_end(
        &mut self,
        data: &[u8],
        download: &mut Option<Download>,
    ) -> Result<()> {
        self.walk_until(data, download, |_| false)
    }

    pub(crate) fn walked_bytes(&self) -> usize {
        self.walk.next_sot
    }

    pub(crate) fn seeks_with_tlm(&self) -> bool {
        self.walk.seeks_with_tlm
    }

    #[cfg(feature = "remote")]
    pub(crate) fn decodes_while_downloading(&self, data: &[u8]) -> bool {
        let reads = HeaderReads::new(data, self.walk.counts);
        // part 2 tile headers can change the type of the samples
        !self.siz.is_part2()
            && matches!(reads.origin, Some((Origin::Remote(_), _)))
            && self.tlm_headers(&reads).starts.is_empty()
    }

    #[cfg(not(feature = "remote"))]
    pub(crate) fn decodes_while_downloading(&self, _data: &[u8]) -> bool {
        false
    }

    pub(crate) fn forget_tlm_tiles(&mut self) {
        if self.walk.seeks_with_tlm {
            self.walk.seeks_with_tlm = false;
            self.tile_parts.clear();
            self.by_tile.clear();
            self.indexed = 0;
        }
    }

    pub(crate) fn walk_through(&mut self, data: &[u8], tiles: &[u32]) -> Result<()> {
        if !self.walk.seeks_with_tlm {
            return self.walk_sequentially(data, tiles, &mut None);
        }
        match self.tile_parts_from_tlm(data, tiles) {
            Ok(parts) => {
                parts.into_iter().for_each(|part| self.push_part(part));
                Ok(())
            }
            Err(e) if self.strict => Err(e),
            Err(e) => {
                self.warnings.push(e);
                let mut wanted: Vec<u32> = (0..self.by_tile.len() as u32)
                    .filter(|&t| self.tile_walked(t))
                    .chain(tiles.iter().copied())
                    .collect();
                wanted.sort_unstable();
                wanted.dedup();
                self.forget_tlm_tiles();
                self.walk_sequentially(data, &wanted, &mut None)
            }
        }
    }

    fn tlm_ranges(&self) -> Result<Vec<(u32, Range<usize>)>> {
        let mut segments: Vec<_> = self.tlm.iter().collect();
        segments.sort_by_key(|(index, _)| *index);
        if segments.windows(2).any(|s| s[0].0 == s[1].0) {
            return Err(Error::invalid("TLM", "an index appears twice"));
        }
        let mut end = self.main_header_end;
        let entries = segments.into_iter().flat_map(|(_, e)| e).enumerate();
        Ok(entries
            .map(|(i, entry)| {
                let start = end;
                end = start.saturating_add(entry.length as usize);
                (entry.tile.map_or(i as u32, u32::from), start..end)
            })
            .collect())
    }

    fn tile_parts_from_tlm(&self, data: &[u8], tiles: &[u32]) -> Result<Vec<TilePart>> {
        let mut wanted: BTreeMap<u32, Vec<Range<usize>>> = tiles
            .iter()
            .filter(|&&t| !self.tile_walked(t))
            .map(|&t| (t, Vec::new()))
            .collect();
        let mut end = self.main_header_end;
        for (tile, range) in self.tlm_ranges()? {
            end = range.end;
            if let Some(ranges) = wanted.get_mut(&tile) {
                ranges.push(range);
            }
        }
        let mut reads = HeaderReads::new(data, self.walk.counts);
        if end != data.len() && (end > data.len() || reads.bytes(end, 2)? != [0xFF, 0xD9]) {
            return Err(Error::invalid(
                "TLM",
                format!("tile-parts end at {end} of {} bytes", data.len()),
            ));
        }
        #[cfg(feature = "remote")]
        reads.read_ahead(wanted.values().flatten().map(|range| range.start))?;
        let tile_count = self.siz.tile_count();
        let mut parts = Vec::new();
        for (tile, ranges) in wanted {
            if ranges.is_empty() {
                return Err(Error::invalid(
                    "TLM",
                    format!("no tile-part of tile {tile}"),
                ));
            }
            for (k, range) in ranges.iter().enumerate() {
                let ends_with_eoc = self.walk.ends_with_eoc;
                let part = self
                    .tile_part_at(&mut reads, range.start, ends_with_eoc, tile_count)
                    .ok()
                    .filter(|p| {
                        p.tile as u32 == tile
                            && p.part as usize == k
                            && p.data.end == range.end
                            && (p.parts == 0 || p.parts as usize == ranges.len())
                    })
                    .ok_or_else(|| {
                        let at = range.start;
                        let what = format!("tile-part {k} of tile {tile} is not at {at}");
                        Error::invalid("TLM", what)
                    })?;
                parts.push(part);
            }
        }
        Ok(parts)
    }

    pub(crate) fn walk_sequentially(
        &mut self,
        data: &[u8],
        tiles: &[u32],
        download: &mut Option<Download>,
    ) -> Result<()> {
        let mut missing = tiles.iter().filter(|&&t| !self.tile_walked(t)).count();
        if missing == 0 {
            return Ok(());
        }
        let mut counted = self.tile_parts.len();
        let mut last_wanted_part = 0;
        self.walk_until(data, download, |cs| {
            for part in &cs.tile_parts[counted..] {
                if tiles.binary_search(&(part.tile as u32)).is_ok() {
                    last_wanted_part = part.offset;
                    let walked = cs.by_tile[part.tile as usize].len();
                    missing -= usize::from(walked == part.parts as usize);
                }
            }
            counted = cs.tile_parts.len();
            missing == 0 && cs.walk.last_tile_start > last_wanted_part
        })
    }

    pub(crate) fn tile_walked(&self, tile: u32) -> bool {
        if self.walk.finished {
            return true;
        }
        let Some(parts) = self.by_tile.get(tile as usize) else {
            return false;
        };
        if self.walk.seeks_with_tlm {
            return !parts.is_empty();
        }
        parts.last().is_some_and(|&i| {
            let last = &self.tile_parts[i as usize];
            // adobe encoders write a TNsot of 5 for 6 tile-parts
            let is_followed_by_tile = self.walk.last_tile_start > last.offset;
            last.parts != 0 && parts.len() >= last.parts as usize && is_followed_by_tile
        })
    }

    #[cfg(feature = "remote")]
    fn tlm_headers(&self, reads: &HeaderReads) -> TlmHeaders {
        const EOC_BYTES: usize = 2;
        let Some((Origin::Remote(remote), _)) = &reads.origin else {
            return TlmHeaders::default();
        };
        let ranges = self.tlm_ranges().unwrap_or_default();
        let end = ranges.last().map_or(0, |(_, range)| range.end);
        if end != reads.data.len() && end.saturating_add(EOC_BYTES) != reads.data.len() {
            return TlmHeaders::default();
        }
        TlmHeaders {
            starts: ranges.into_iter().map(|(_, range)| range.start).collect(),
            at_once: remote.headers_at_once(),
            last_read: None,
        }
    }

    fn walk_until(
        &mut self,
        data: &[u8],
        download: &mut Option<Download>,
        mut done: impl FnMut(&Codestream) -> bool,
    ) -> Result<()> {
        if self.walk.finished {
            return Ok(());
        }
        let tile_count = self.siz.tile_count();
        let ends_with_eoc = self.walk.ends_with_eoc;
        let mut reads = HeaderReads::new(data, self.walk.counts);
        reads.download = download.take();
        let mut offset = self.walk.next_sot;
        #[cfg(feature = "remote")]
        let mut tlm_headers = self.tlm_headers(&reads);
        #[cfg(feature = "remote")]
        if let Some((Origin::Remote(remote), base)) = &reads.origin
            && tlm_headers.starts.is_empty()
            && reads.download.is_none()
        {
            reads.download = Some(remote.download_from(base + offset as u64));
        }
        while offset < data.len() {
            #[cfg(feature = "remote")]
            tlm_headers.read_from(offset, &reads)?;
            let head = reads.bytes(offset, reads.header_read_bytes())?;
            let marker = head.get(..2).map(|m| u16::from_be_bytes([m[0], m[1]]));
            let tile = head.get(4..6).map(|t| u16::from_be_bytes([t[0], t[1]]));
            if marker == Some(markers::SOT) && head.get(10) == Some(&0) {
                self.walk.last_tile_start = offset;
            }
            if done(self) {
                break;
            }
            let part = match marker {
                Some(markers::EOC) => {
                    self.has_eoc = true;
                    offset = data.len();
                    break;
                }
                Some(markers::SOT) => self
                    .tile_part_at(&mut reads, offset, ends_with_eoc, tile_count)
                    .and_then(|part| match self.walk.damaged_tiles.contains(&part.tile) {
                        true => Ok(part),
                        false => self.check_sequence(&part).map(|()| part),
                    })
                    .and_then(|part| self.cut_to_length(part, data.len())),
                Some(found) => Err(Error::BadMarker {
                    expected: "SOT or EOC",
                    found,
                    offset,
                }),
                None => Err(Error::Truncated {
                    what: "codestream",
                    offset,
                }),
            };
            match part {
                Ok(part) if self.walk.damaged_tiles.contains(&part.tile) => {
                    self.warnings.push(Error::invalid(
                        "tile-part",
                        format!("{} of tile {} follows a damaged one", part.part, part.tile),
                    ));
                    offset = part.data.end;
                }
                Ok(part) => {
                    reads.counts.parts += 1;
                    reads.counts.header_bytes =
                        reads.counts.header_bytes.max(part.data.start - offset);
                    reads.counts.part_bytes += part.data.end - offset;
                    offset = part.data.end;
                    self.push_part(part);
                }
                Err(e) if self.strict => return Err(e),
                Err(e) => {
                    self.warnings.push(e);
                    if marker == Some(markers::SOT) {
                        self.walk.damaged_tiles.extend(tile);
                    }
                    let whole = source::whole_if_remote(data)?;
                    let bytes = whole.as_ref().map_or(data, |whole| whole.bytes());
                    let Some(sot) = next_sot(bytes, offset + 2) else {
                        offset = data.len();
                        break;
                    };
                    offset = sot;
                }
            }
        }
        #[cfg(feature = "remote")]
        if let (Some((Origin::Remote(remote), base)), Some(download)) =
            (&reads.origin, &mut reads.download)
        {
            let walked = base + self.walk.next_sot as u64..base + offset as u64;
            remote.wait_for(walked, download)?;
        }
        *download = reads.download;
        self.walk.next_sot = offset;
        self.walk.counts = reads.counts;
        if offset < data.len() {
            return Ok(());
        }
        self.walk.finished = true;
        if self.tile_parts.is_empty() {
            let none = Error::invalid("codestream", "no tile-parts");
            if self.strict {
                return Err(none);
            }
            self.warnings.push(none);
        }
        Ok(())
    }

    fn check_sequence(&self, part: &TilePart) -> Result<()> {
        let bad = |detail: String| Err(Error::invalid("SOT", detail));
        let TilePart {
            tile, part, parts, ..
        } = *part;
        let before = self.by_tile.get(tile as usize).map_or(&[][..], |v| v);
        if part as usize != before.len() {
            return bad(format!(
                "tile-part {part} of tile {tile} follows {} others",
                before.len()
            ));
        }
        // adobe encoders write a TNsot one lower than their tile-part count
        if parts != 0 && part > parts {
            return bad(format!("tile-part {part} of {parts} of tile {tile}"));
        }
        let stated = before
            .iter()
            .map(|&i| self.tile_parts[i as usize].parts)
            .find(|&n| n != 0);
        if let Some(stated) = stated.filter(|&n| parts != 0 && n != parts) {
            return bad(format!("tile {tile} has {stated} tile-parts, then {parts}"));
        }
        Ok(())
    }

    fn check_components(&self, header: &HeaderParams) -> Result<()> {
        let outputs = match self.main.part2.cbd.as_ref().filter(|_| self.siz.is_part2()) {
            Some(cbd) => cbd.count,
            None => self.siz.components.len(),
        };
        let part2 = &header.part2;
        // T.801 gives NLT component 65535 to every component
        let nlt = part2.nlt.iter().map(|n| n.component);
        if let Some(c) = nlt
            .filter(|&c| c != u16::MAX)
            .find(|&c| c as usize >= outputs)
        {
            return Err(Error::invalid("NLT", format!("component {c} of {outputs}")));
        }
        let count = self.siz.components.len();
        let vms = part2.vms.iter().map(|v| v.component);
        if let Some(c) = vms
            .filter(|&c| c != u16::MAX)
            .find(|&c| c as usize >= count)
        {
            return Err(Error::invalid("VMS", format!("component {c} of {count}")));
        }
        Ok(())
    }

    fn push_part(&mut self, part: TilePart) {
        let tile = part.tile as usize;
        if self.by_tile.len() <= tile {
            self.by_tile.resize(tile + 1, Vec::new());
        }
        self.by_tile[tile].push(self.tile_parts.len() as u32);
        self.tile_parts.push(part);
        self.indexed = self.tile_parts.len();
    }

    pub fn part_indices(&self, tile: u32) -> Vec<usize> {
        if self.indexed != self.tile_parts.len() {
            return (0..self.tile_parts.len())
                .filter(|&i| self.tile_parts[i].tile as u32 == tile)
                .collect();
        }
        self.by_tile
            .get(tile as usize)
            .map_or_else(Vec::new, |v| v.iter().map(|&i| i as usize).collect())
    }

    pub fn parts(&self, tile: u32) -> impl Iterator<Item = &TilePart> + '_ {
        self.part_indices(tile)
            .into_iter()
            .map(|i| &self.tile_parts[i])
    }

    pub(crate) fn tile_alone(&self, tile: u32) -> TileAlone {
        // PPM and PLM list packets by the order of all tile-parts in the file
        let needs_every_part = !self.ppm.is_empty() || !self.plm.is_empty();
        let mut alone = Codestream {
            siz: self.siz.clone(),
            cap: self.cap.clone(),
            main: self.main.clone(),
            tlm: Vec::new(),
            plm: self.plm.clone(),
            ppm: self.ppm.clone(),
            crg: self.crg.clone(),
            tile_parts: Vec::new(),
            warnings: Vec::new(),
            by_tile: Vec::new(),
            walk: self.walk.clone(),
            ..*self
        };
        let mut moves = vec![Move {
            from: 0..self.main_header_end,
            to: 0,
        }];
        let mut length = self.main_header_end;
        let parts: Vec<&TilePart> = match needs_every_part {
            true => self.tile_parts.iter().collect(),
            false => self.parts(tile).collect(),
        };
        for part in parts {
            let mut part = part.clone();
            if u32::from(part.tile) == tile {
                let (from, to) = (part.offset..part.data.end, length);
                length += from.len();
                let moved = |r: &Range<usize>| r.start - from.start + to..r.end - from.start + to;
                part.data = moved(&part.data);
                for (_, range) in part.ppt.iter_mut().chain(&mut part.plt) {
                    *range = moved(range);
                }
                part.offset = to;
                moves.push(Move { from, to });
            }
            alone.push_part(part);
        }
        alone.length = length;
        TileAlone {
            codestream: alone,
            moves,
        }
    }

    fn read_tile_part(
        &self,
        r: &mut Reader,
        total: usize,
        ends_with_eoc: bool,
        tile_count: u64,
    ) -> Result<TilePart> {
        let offset = r.offset();
        let mut sot = next_segment(r)?;
        if sot.marker != markers::SOT {
            return Err(Error::BadMarker {
                expected: "SOT",
                found: sot.marker,
                offset,
            });
        }
        if sot.range.len() != 8 {
            return Err(Error::invalid(
                "SOT",
                format!("segment length {}", sot.range.len() + 2),
            ));
        }
        let tile = sot.body.u16()?;
        let psot = sot.body.u32()? as usize;
        let part = sot.body.u8()?;
        let parts = sot.body.u8()?;
        if tile as u64 >= tile_count {
            return Err(Error::invalid(
                "SOT",
                format!("tile {tile} of {tile_count}"),
            ));
        }
        let mut tp = TilePart {
            tile,
            part,
            parts,
            offset,
            header: HeaderParams::default(),
            ppt: Vec::new(),
            plt: Vec::new(),
            data: 0..0,
        };
        loop {
            let mut seg = next_segment(r)?;
            if seg.marker == markers::SOD {
                break;
            }
            if header_param(&mut tp.header, &self.siz, &mut seg)? {
                continue;
            }
            match seg.marker {
                markers::PPT if !self.ppm.is_empty() => {
                    return Err(Error::invalid("PPT", "the main header has PPM segments"));
                }
                markers::PPT => push_packed_headers(&mut tp.ppt, &mut seg)?,
                markers::PLT => {
                    let z = seg.body.u8()?;
                    tp.plt.push((z, seg.range.start + 1..seg.range.end));
                }
                markers::SOT
                | markers::EOC
                | markers::SOC
                | markers::SIZ
                | markers::CAP
                | markers::TLM
                | markers::PLM
                | markers::PPM
                | markers::CRG
                | markers::SOP
                | markers::EPH => {
                    return Err(Error::BadMarker {
                        expected: "a tile-part header marker",
                        found: seg.marker,
                        offset: seg.offset,
                    });
                }
                _ => tp.header.other.push(RawSegment {
                    marker: seg.marker,
                    offset: seg.offset,
                    body: seg.range.clone(),
                }),
            }
        }
        self.check_tile_header(&tp)?;
        let start = r.offset();
        let end = if psot == 0 {
            match ends_with_eoc && total - 2 >= start {
                true => total - 2,
                false => total,
            }
        } else {
            offset
                .checked_add(psot)
                .filter(|&e| e >= start)
                .ok_or_else(|| {
                    Error::invalid(
                        "SOT",
                        format!("tile-part length {psot} is shorter than its header"),
                    )
                })?
        };
        tp.data = start..end;
        Ok(tp)
    }

    fn check_tile_header(&self, part: &TilePart) -> Result<()> {
        let header = &part.header;
        self.check_components(header)?;
        let first_part_only = [
            (markers::COD, header.cod.is_some()),
            (markers::COC, !header.coc.is_empty()),
            (markers::QCD, header.qcd.is_some()),
            (markers::QCC, !header.qcc.is_empty()),
        ];
        match first_part_only.iter().find(|&&(_, present)| present) {
            Some(&(marker, _)) if part.part != 0 => Err(Error::invalid(
                markers::name(marker),
                format!("in tile-part {} of tile {}", part.part, part.tile),
            )),
            _ => Ok(()),
        }
    }

    fn tile_part_at(
        &self,
        reads: &mut HeaderReads,
        offset: usize,
        ends_with_eoc: bool,
        tile_count: u64,
    ) -> Result<TilePart> {
        let total = reads.data.len();
        let mut len = reads.header_read_bytes();
        loop {
            let bytes = reads.bytes(offset, len)?;
            let short = offset + bytes.len() < total;
            let mut r = Reader::at(bytes, offset, "codestream");
            match self.read_tile_part(&mut r, total, ends_with_eoc, tile_count) {
                Err(Error::Truncated { .. }) if short => len *= 2,
                result => return result,
            }
        }
    }

    fn cut_to_length(&mut self, mut tp: TilePart, total: usize) -> Result<TilePart> {
        if tp.data.end > total {
            let cut = Error::Truncated {
                what: "tile-part data",
                offset: total,
            };
            if self.strict {
                return Err(cut);
            }
            self.warnings.push(cut);
            tp.data.end = total;
        }
        Ok(tp)
    }

    pub fn coding_for(&self, tile: Option<u16>, component: u16) -> &ComponentCoding {
        let headers: Vec<_> = tile
            .into_iter()
            .flat_map(|t| self.parts(t as u32))
            .map(|p| &p.header)
            .collect();
        for h in &headers {
            if let Some(c) = h.coc.get(&component) {
                return &c.coding;
            }
        }
        for h in headers {
            if let Some(c) = &h.cod {
                return &c.coding;
            }
        }
        if let Some(c) = self.main.coc.get(&component) {
            return &c.coding;
        }
        &self
            .main
            .cod
            .as_ref()
            .expect("COD checked during parse")
            .coding
    }

    pub fn tiles_seen(&self) -> usize {
        let mut seen: Vec<u16> = self.tile_parts.iter().map(|p| p.tile).collect();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Source;

    #[test]
    fn equality_ignores_read_times() {
        let image = crate::decode::Image {
            components: vec![crate::decode::Component {
                width: 8,
                height: 8,
                precision: 8,
                signed: false,
                data: vec![0; 64],
            }],
        };
        let bytes = crate::encode::encode(&image, &crate::encode::Options::default()).unwrap();
        let cs = Codestream::parse(&bytes).unwrap();
        let mut slow = cs.clone();
        slow.walk.counts.consecutive_slow_reads += 1;
        assert_eq!(slow, cs);
        slow.walk.next_sot += 1;
        assert_ne!(slow, cs);
    }

    #[test]
    fn header_reads_from_windows_match_the_mapped_bytes() {
        let bytes: Vec<u8> = (0..3 * WINDOW_BYTES + 100)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!("excalibur-windows-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let source = Source::open(&path).unwrap();
        let counts = ReadCounts {
            consecutive_slow_reads: SLOW_READS_BEFORE_WINDOWS,
            parts: 1,
            part_bytes: 1,
            ..ReadCounts::default()
        };
        let mut reads = HeaderReads::new(&source, counts);
        assert!(reads.origin.is_some());
        let ends = [WINDOW_BYTES - 6, WINDOW_BYTES + 100, 3 * WINDOW_BYTES + 90];
        for (start, len) in [
            (10, 12),
            (5000, 4096),
            (ends[0], 12),
            (ends[1], 4096),
            (ends[2], 4096),
        ] {
            let end = (start + len).min(bytes.len());
            assert_eq!(
                reads.bytes(start, len).unwrap(),
                &bytes[start..end],
                "{start}+{len}"
            );
        }
        drop(source);
        std::fs::remove_file(&path).unwrap();
    }
}
