use std::cell::RefCell;
use std::ffi::c_void;
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

use super::decode_plugin::*;
use super::plugin::{self, CodeBlock, Tile};
use super::{Device, device_error, each, take_warnings};
use crate::codestream::Codestream;
use crate::decode::image::band_steps;
use crate::decode::t2;
use crate::error::{Error, Result};

const TRANSFER_CODES: usize = 4096;
const OUTPUT_THRESHOLDS: usize = 3 * 256;
const MAX_COMPONENTS: usize = 3;
// the plugin's buffers have room for this many bit-planes over the precision
const EXTRA_PLANES: u32 = 7;

pub trait DecodeQueue: Send + Sync + 'static {
    type Frame: AsRef<[u8]> + Send;

    fn next(&self) -> Option<Self::Frame>;

    fn finished(&self, frame: Self::Frame, picture: Option<Picture>);
}

#[derive(Debug, Clone, Copy)]
pub enum DecodeColour<'a> {
    /// The samples the codestream has.
    Codestream,
    /// DCI X'Y'Z' turned into 8 bit sRGB.
    Srgb,
    /// 12 bit RGB turned into 8 bit RGB through these tables.
    Display {
        /// The light each of the 4096 codes stands for, 1.0 at the display's peak.
        transfer: &'a [f32],
        /// Row by row, from the source's linear RGB to the display's.
        matrix: Option<&'a [f32; 9]>,
        /// The light each 8 bit code starts at, 256 for each channel in turn.
        output_thresholds: Option<&'a [f32]>,
    },
}

#[derive(Debug)]
pub enum Picture<'a> {
    Planes {
        width: u32,
        height: u32,
        precision: u8,
        /// Rows of `width` samples, each starting `stride` after the last.
        planes: Vec<&'a [i32]>,
        stride: usize,
    },
    Rgb8 {
        width: u32,
        height: u32,
        data: &'a [u8],
        stride: usize,
    },
}

trait ErasedQueue: Send + Sync {
    fn pull(&self) -> Option<(*const u8, usize, *mut c_void)>;

    unsafe fn hand_back(&self, frame: *mut c_void, picture: Option<Picture>);
}

impl<Q: DecodeQueue> ErasedQueue for Q {
    fn pull(&self) -> Option<(*const u8, usize, *mut c_void)> {
        let frame = Box::new(self.next()?);
        let codestream: &[u8] = (*frame).as_ref();
        let (data, len) = (codestream.as_ptr(), codestream.len());
        Some((data, len, Box::into_raw(frame).cast()))
    }

    unsafe fn hand_back(&self, frame: *mut c_void, picture: Option<Picture>) {
        // SAFETY: as the caller promises.
        let frame = unsafe { Box::from_raw(frame.cast::<Q::Frame>()) };
        self.finished(*frame, picture);
    }
}

static DECODING: RwLock<Option<Arc<dyn ErasedQueue>>> = RwLock::new(None);

fn decoding() -> Option<Arc<dyn ErasedQueue>> {
    DECODING
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn set_decoding(decoding: Option<Arc<dyn ErasedQueue>>) {
    *DECODING.write().unwrap_or_else(PoisonError::into_inner) = decoding;
}

impl Device {
    pub fn begin_decode(
        &self,
        codestream: &[u8],
        colour: DecodeColour,
        queue: impl DecodeQueue,
    ) -> Result<Option<DecodeBatch>> {
        let parsed = Codestream::parse(codestream)?;
        let Some(header) = header_info(&parsed)? else {
            return Ok(None);
        };
        let tables = match colour {
            DecodeColour::Display {
                transfer,
                matrix,
                output_thresholds,
            } => {
                let rises = |light: &[f32]| {
                    light.len() == OUTPUT_THRESHOLDS
                        && light
                            .chunks(256)
                            .all(|c| c.windows(2).all(|w| w[1] >= w[0]))
                };
                if transfer.len() != TRANSFER_CODES || !output_thresholds.is_none_or(rises) {
                    return Err(Error::invalid(
                        "display tables",
                        "4096 transfer entries and 256 rising thresholds a channel are needed",
                    ));
                }
                Some(DisplayTables {
                    transfer: transfer.as_ptr(),
                    matrix: matrix.map_or(std::ptr::null(), |m| m.as_ptr()),
                    output_thresholds: output_thresholds.map_or(std::ptr::null(), <[f32]>::as_ptr),
                })
            }
            _ => None,
        };
        if decoding().is_some() {
            return Err(Error::invalid("GPU decode", "another batch is running"));
        }
        // the plugin's threads pull before the call below returns
        set_decoding(Some(Arc::new(queue)));
        // SAFETY: every field is a number, a flag, a null pointer or an array of numbers.
        let mut parameters: Box<DecompressParameters> = unsafe { Box::new(std::mem::zeroed()) };
        let image = HostImage::of(&parsed);
        let mut info = DecodeBatchInfo {
            parameters: &mut *parameters,
            header,
            image,
            pull: pull_codestream,
            pull_user: std::ptr::null_mut(),
            srgb_output: matches!(colour, DecodeColour::Srgb),
            display: tables.as_ref().map_or(std::ptr::null(), |t| t as *const _),
            rgb8_on_device: false,
        };
        take_warnings();
        // SAFETY: the plugin copies the parameters, the image and the tables before it returns.
        let code = unsafe { (self.plugin.decode_begin)(&mut info, frame_phase) };
        // SAFETY: `HostImage::of` made it and the plugin has let go of it.
        unsafe { HostImage::free(image) };
        if code != 0 {
            set_decoding(None);
            return match code {
                1 => Ok(None),
                _ => Err(device_error("the plugin could not start a decode batch")),
            };
        }
        Ok(Some(DecodeBatch {
            plugin: self.plugin,
            rgb8_on_device: info.rgb8_on_device,
            is_running: true,
        }))
    }
}

pub struct DecodeBatch {
    plugin: plugin::Plugin,
    rgb8_on_device: bool,
    is_running: bool,
}

impl fmt::Debug for DecodeBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeBatch")
            .field("rgb8_on_device", &self.rgb8_on_device)
            .finish_non_exhaustive()
    }
}

impl DecodeBatch {
    pub fn rgb8_on_device(&self) -> bool {
        self.rgb8_on_device
    }

    pub fn end(mut self) -> Result<()> {
        self.stop()
    }

    fn stop(&mut self) -> Result<()> {
        self.is_running = false;
        // SAFETY: this value stands for the one running decode batch.
        let is_drained = unsafe { (self.plugin.decode_end)() };
        set_decoding(None);
        match is_drained {
            true => Ok(()),
            false => Err(device_error("the device stopped returning frames")),
        }
    }
}

impl Drop for DecodeBatch {
    fn drop(&mut self) {
        if self.is_running {
            let _ = self.stop();
        }
    }
}

#[repr(C)]
struct HostImage {
    image: PluginImage,
    components: [ImageComponent; MAX_COMPONENTS],
}

impl HostImage {
    fn of(cs: &Codestream) -> *mut PluginImage {
        let siz = &cs.siz;
        let mut host = Box::new(HostImage {
            image: PluginImage {
                x0: siz.x0,
                y0: siz.y0,
                x1: siz.width,
                y1: siz.height,
                component_count: siz.components.len() as u16,
                colour_space: 0,
                components: std::ptr::null_mut(),
            },
            components: std::array::from_fn(|c| {
                let component = siz.components.get(c);
                ImageComponent {
                    x0: 0,
                    y0: 0,
                    width: siz.width - siz.x0,
                    stride: 0,
                    height: siz.height - siz.y0,
                    dx: component.map_or(1, |c| c.dx),
                    dy: component.map_or(1, |c| c.dy),
                    precision: component.map_or(0, |c| c.precision),
                    signed: component.is_some_and(|c| c.signed),
                    data: std::ptr::null_mut(),
                    owns_data: false,
                }
            }),
        });
        host.image.components = host.components.as_mut_ptr();
        Box::into_raw(host).cast()
    }

    unsafe fn free(image: *mut PluginImage) {
        if !image.is_null() {
            // SAFETY: `of` boxed the `HostImage` this is the first field of.
            drop(unsafe { Box::from_raw(image.cast::<HostImage>()) });
        }
    }
}

fn header_info(cs: &Codestream) -> Result<Option<HeaderInfo>> {
    let siz = &cs.siz;
    let codings = (0..siz.components.len())
        .map(|c| Ok(t2::tile_coding(cs, 0, c as u16)?.0))
        .collect::<Result<Vec<_>>>()?;
    let Some((first, rest)) = codings.split_first() else {
        return Ok(None);
    };
    let has_region = !cs.main.rgn.is_empty() || cs.parts(0).any(|part| !part.header.rgn.is_empty());
    let is_mapped = codings.len() <= MAX_COMPONENTS
        && siz.tile_count() == 1
        && !siz.is_part2()
        && (siz.x0, siz.y0, siz.tile_x0, siz.tile_y0) == (0, 0, 0, 0)
        && siz.components.iter().all(|c| (c.dx, c.dy) == (1, 1))
        && rest.iter().all(|coding| coding == first)
        && first.block_style.0 == 0
        && first.transform <= 1
        && !has_region;
    let cod = cs.parts(0).find_map(|part| part.header.cod.as_ref());
    let Some(cod) = cod.or(cs.main.cod.as_ref()).filter(|_| is_mapped) else {
        return Ok(None);
    };
    let mut header = HeaderInfo {
        block_width: 1 << first.block_width_exp,
        block_height: 1 << first.block_height_exp,
        irreversible: first.transform == 0,
        mct: cod.mct,
        rsiz: siz.rsiz,
        resolution_count: first.levels + 1,
        progression: 0,
        coding_style: plugin::CODING_STYLE_PRECINCTS,
        block_style: 0,
        precinct_widths: [0; MAX_RESOLUTIONS],
        precinct_heights: [0; MAX_RESOLUTIONS],
        tile_x0: 0,
        tile_y0: 0,
        tile_width: siz.width,
        tile_height: siz.height,
        tiles_wide: 1,
        tiles_high: 1,
        layer_count: cod.layers,
    };
    for (r, &(width, height)) in first.precincts.iter().enumerate() {
        header.precinct_widths[r] = 1 << width;
        header.precinct_heights[r] = 1 << height;
    }
    Ok(Some(header))
}

unsafe extern "C" fn pull_codestream(
    _: *mut c_void,
    codestream: *mut *const u8,
    len: *mut usize,
    frame_user: *mut *mut c_void,
) -> bool {
    let Some((data, data_len, frame)) = decoding().and_then(|queue| queue.pull()) else {
        return false;
    };
    // SAFETY: the plugin passes somewhere to write each of them.
    unsafe {
        *codestream = data;
        *len = data_len;
        *frame_user = frame;
    }
    true
}

thread_local! {
    // the plugin asks for a frame's header and packets on one thread, one after the other
    static PARSED: RefCell<Option<Codestream>> = const { RefCell::new(None) };
    static JOINED: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn frame_phase(frame: *mut DecodeFrame) -> i32 {
    // SAFETY: the plugin passes a frame it does not use until this returns.
    let frame = unsafe { &mut *frame };
    let done = match frame.phase {
        // SAFETY: the codestream is the frame's own, which is handed back only at the end.
        PHASE_HEADER => unsafe { read_header(frame) },
        // SAFETY: as above, and the tile is the plugin's to be filled.
        PHASE_PACKETS => unsafe { read_packets(frame) },
        PHASE_PICTURE => {
            // SAFETY: this phase comes once, last, with the samples the header asked for.
            unsafe { hand_back(frame) };
            Ok(())
        }
        PHASE_CLEAN => {
            // SAFETY: the header phase made the image.
            unsafe { HostImage::free(frame.image) };
            frame.image = std::ptr::null_mut();
            Ok(())
        }
        phase => Err(Error::Device {
            detail: format!("the plugin asked for unknown decode phase {phase}"),
        }),
    };
    match done {
        Ok(()) => 0,
        Err(e) => {
            super::report(
                super::LogLevel::Info,
                &format!("frame left to the CPU: {e}"),
            );
            -1
        }
    }
}

unsafe fn codestream_of<'a>(frame: &DecodeFrame) -> &'a [u8] {
    // SAFETY: `pull_codestream` gave the plugin this pointer and length.
    unsafe { std::slice::from_raw_parts(frame.codestream, frame.codestream_len) }
}

unsafe fn read_header(frame: &mut DecodeFrame) -> Result<()> {
    // SAFETY: as the caller promises.
    let cs = Codestream::parse(unsafe { codestream_of(frame) })?;
    frame.header = header_info(&cs)?.ok_or_else(|| Error::Unsupported {
        what: "codestream",
        detail: "the plugin does not decode its coding style".into(),
    })?;
    frame.image = HostImage::of(&cs);
    PARSED.set(Some(cs));
    Ok(())
}

unsafe fn read_packets(frame: &mut DecodeFrame) -> Result<()> {
    let cs = PARSED.take().expect("the header phase comes first");
    // SAFETY: as the caller promises.
    let (data, target) = unsafe { (codestream_of(frame), &*frame.tile) };
    let tile = crate::parallel_with(Some(1), || t2::read_tile_lazy(&cs, data, 0, 0, &|_| None))?;
    if let Some(warning) = tile.warnings.first() {
        return Err(warning.clone());
    }
    JOINED.with_borrow_mut(|joined| {
        joined.clear();
        // SAFETY: as the caller promises.
        unsafe { fill_tile(&cs, &tile, data, target, joined) }
    })
}

unsafe fn fill_tile(
    cs: &Codestream,
    tile: &t2::Tile,
    data: &[u8],
    target: &Tile,
    joined: &mut Vec<Vec<u8>>,
) -> Result<()> {
    let mismatch = || Error::Device {
        detail: "the plugin laid the tile out differently".into(),
    };
    if usize::from(target.component_count) != tile.components.len() {
        return Err(mismatch());
    }
    // SAFETY: the plugin fills every count to match its array.
    let components = unsafe { each(target.components, target.component_count.into()) };
    for (c, (component, to)) in tile.components.iter().zip(components).enumerate() {
        let precision = u32::from(cs.siz.components[c].precision);
        let most_passes = 3 * (precision + EXTRA_PLANES) - 2;
        let steps = band_steps(cs, tile, c);
        if usize::from(to.resolution_count) != component.resolutions.len() {
            return Err(mismatch());
        }
        // SAFETY: as above.
        let resolutions = unsafe { each(to.resolutions, to.resolution_count.into()) };
        for (r, to) in resolutions.enumerate() {
            let bands = &component.resolutions[r].bands;
            if usize::from(to.band_count) != bands.len() {
                return Err(mismatch());
            }
            // SAFETY: as above.
            for (b, to) in unsafe { each(to.bands, to.band_count.into()) }.enumerate() {
                let step = &steps[bands[b].index];
                let precincts = &component.precincts[r];
                if to.precinct_count as usize != precincts.len() {
                    return Err(mismatch());
                }
                // the inverse transform takes half steps without the gain T.800 counts in
                let plugin_step = step.delta / 2.0 / f64::from(1u32 << bands[b].gain);
                // SAFETY: the band is the plugin's, which waits for this to return.
                unsafe { (*std::ptr::from_ref(to).cast_mut()).step = plugin_step as f32 };
                // SAFETY: as above.
                let targets = unsafe { each(to.precincts, precincts.len()) };
                for (precinct, to) in precincts.iter().zip(targets) {
                    let Some(band) = precinct.bands.get(b) else {
                        continue;
                    };
                    if to.block_count as usize != band.block_count() {
                        return Err(mismatch());
                    }
                    for (at, block) in band.blocks.iter().enumerate() {
                        if block.passes == 0 {
                            continue;
                        }
                        let planes = step.planes.saturating_sub(block.zero_bitplanes);
                        if block.passes > most_passes || planes > u32::from(u8::MAX) {
                            return Err(Error::Unsupported {
                                what: "code-block",
                                detail: format!("{} passes", block.passes),
                            });
                        }
                        let (bytes, len) = block_bytes(block, data, joined);
                        // SAFETY: as above.
                        let to =
                            unsafe { &mut *(*to.blocks.add(band.block_number(at))).cast_mut() };
                        fill_block(to, (bytes, len), planes as u8, block.passes as u8);
                    }
                }
            }
        }
    }
    Ok(())
}

fn fill_block(to: &mut CodeBlock, (data, len): (*const u8, u32), planes: u8, passes: u8) {
    to.data = data;
    to.data_len = len;
    to.planes = planes;
    to.pass_count = passes;
}

fn block_bytes(block: &t2::CodeBlock, data: &[u8], joined: &mut Vec<Vec<u8>>) -> (*const u8, u32) {
    let mut runs = (block.spans.iter())
        .map(|span| &data[span.range()])
        .chain(block.segments.iter().map(|segment| &segment.data[..]))
        .filter(|run| !run.is_empty());
    let (first, second) = (runs.next(), runs.next());
    let run = match (first, second) {
        (None, _) => return (std::ptr::null(), 0),
        // a segment's bytes go when the tile does, before the plugin reads them
        (Some(run), None) if block.segments.is_empty() => run,
        (Some(first), second) => {
            let mut whole = first.to_vec();
            whole.extend(second.into_iter().chain(runs).flatten());
            joined.push(whole);
            joined.last().expect("just pushed")
        }
    };
    (run.as_ptr(), run.len() as u32)
}

unsafe fn hand_back(frame: &mut DecodeFrame) {
    let queue = decoding().expect("frames finish while their batch runs");
    // SAFETY: the image is null or the one the header phase made, its samples the plugin's.
    unsafe {
        let picture = frame.image.as_ref().map(|image| picture_of(image));
        queue.hand_back(frame.frame_user, picture);
        HostImage::free(frame.image);
    }
    frame.image = std::ptr::null_mut();
}

unsafe fn picture_of(image: &PluginImage) -> Picture<'_> {
    // SAFETY: as the caller promises.
    let components =
        unsafe { std::slice::from_raw_parts(image.components, image.component_count.into()) };
    let first = &components[0];
    let (width, height) = (first.width as usize, first.height as usize);
    // a batch that packs RGB leaves the other components empty
    if components.len() > 1 && components[1].data.is_null() {
        let stride = match first.stride {
            0 => width * 3,
            stride => stride as usize,
        };
        let len = stride * (height - 1) + width * 3;
        return Picture::Rgb8 {
            width: first.width,
            height: first.height,
            // SAFETY: the plugin packs `height` rows of three bytes a sample.
            data: unsafe { std::slice::from_raw_parts(first.data.cast(), len) },
            stride,
        };
    }
    let stride = match first.stride {
        0 => width,
        stride => stride as usize,
    };
    Picture::Planes {
        width: first.width,
        height: first.height,
        precision: first.precision,
        planes: components
            .iter()
            // SAFETY: the plugin unpacks every component at the first one's stride.
            .map(|c| unsafe { std::slice::from_raw_parts(c.data, stride * (height - 1) + width) })
            .collect(),
        stride,
    }
}
