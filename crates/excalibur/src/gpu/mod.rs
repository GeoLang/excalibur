mod decode;
mod decode_plugin;
mod plugin;

pub use decode::{DecodeBatch, DecodeColour, DecodeQueue, Picture};

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use crate::codestream::Progression;
use crate::decode::{Component, Image};
use crate::encode::t1::{CodedBlock, PassPoint};
use crate::encode::{self, HeaderEstimate, Layer, Options, ReadyBlock, ReadyFrame};
use crate::error::{Error, Result};
use crate::profile::{self, Profile};
use plugin::{BatchInfo, CompressParameters, FinishedFrame, InitInfo, LogHandlers, Plugin, Tile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warning,
    Error,
}

type Log = dyn Fn(LogLevel, &str) + Send + Sync;

#[derive(Debug, Clone, Copy, Default)]
pub struct Settings<'a> {
    pub license: Option<&'a str>,
    pub registration_url: Option<&'a str>,
    pub threads: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YuvMatrix {
    Bt601,
    Bt709,
    Bt2020,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Interleaved little endian samples of 16 bits, the value in the low bits.
    Rgb16,
    /// Planar, one byte a sample at 8 bits and two little endian ones above.
    Yuv {
        chroma_is_half_height: bool,
        matrix: YuvMatrix,
        full_range: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct FrameShape {
    pub width: u32,
    pub height: u32,
    pub source: Source,
    pub source_precision: u8,
    pub precision: u8,
    /// The exponent that linearises an RGB source the device turns into X'Y'Z'.
    pub xyz_source_gamma: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Plane<'a> {
    pub data: &'a [u8],
    pub stride: usize,
}

const COMPONENTS: usize = 3;

static LOG: RwLock<Option<Arc<Log>>> = RwLock::new(None);
static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static RUNNING: RwLock<Option<Arc<Running>>> = RwLock::new(None);

fn log(level: LogLevel, message: *const c_char) {
    // SAFETY: the plugin formats every message into a terminated buffer.
    let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    report(level, &message);
}

fn report(level: LogLevel, message: &str) {
    if level != LogLevel::Info {
        WARNINGS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(message.to_string());
    }
    let log = LOG.read().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(log) = log {
        log(level, message);
    }
}

unsafe extern "C" fn log_info(message: *const c_char, _: *mut c_void) {
    log(LogLevel::Info, message);
}

unsafe extern "C" fn log_warning(message: *const c_char, _: *mut c_void) {
    log(LogLevel::Warning, message);
}

unsafe extern "C" fn log_error(message: *const c_char, _: *mut c_void) {
    log(LogLevel::Error, message);
}

fn take_warnings() -> Vec<String> {
    std::mem::take(&mut WARNINGS.lock().unwrap_or_else(PoisonError::into_inner))
}

fn device_error(what: &str) -> Error {
    let warnings = take_warnings();
    Error::Device {
        detail: match warnings.is_empty() {
            true => what.to_string(),
            false => warnings.join(", "),
        },
    }
}

#[derive(Clone, Copy)]
pub struct Device {
    plugin: Plugin,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Device")
    }
}

impl Device {
    pub fn open(
        path: &Path,
        settings: Settings,
        log: impl Fn(LogLevel, &str) + Send + Sync + 'static,
    ) -> Result<Device> {
        let text = |value: Option<&str>| {
            value.map(CString::new).transpose().map_err(|_| {
                Error::invalid("GPU settings", "the licence or the address has a zero byte")
            })
        };
        let license = text(settings.license)?;
        let server = text(settings.registration_url)?;
        let pointer =
            |text: &Option<CString>| text.as_ref().map_or(std::ptr::null(), |t| t.as_ptr());

        let plugin = Plugin::load(path)?;
        *LOG.write().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(log));
        take_warnings();
        // SAFETY: the handlers are functions, and the strings outlive the call that copies them.
        let is_ready = unsafe {
            (plugin.set_log_handlers)(LogHandlers {
                info: log_info,
                warn: log_warning,
                error: log_error,
                client_data: std::ptr::null_mut(),
            });
            (plugin.init)(InitInfo {
                device: 0,
                verbose: false,
                license: pointer(&license),
                server: pointer(&server),
                threads: settings.threads,
            })
        };
        if !is_ready {
            return Err(device_error("the plugin did not initialise"));
        }
        Ok(Device { plugin })
    }

    pub fn begin_batch(
        &self,
        shape: FrameShape,
        options: &Options,
        profile: Option<&Profile>,
        finished: impl Fn(usize, Result<Vec<u8>>) + Send + Sync + 'static,
    ) -> Result<Option<Batch>> {
        let Some(mut parameters) = compress_parameters(&shape, options) else {
            return Ok(None);
        };
        let mut running = RUNNING.write().unwrap_or_else(PoisonError::into_inner);
        if running.is_some() {
            return Err(Error::invalid("GPU batch", "another batch is running"));
        }
        let (source_format, yuv_matrix, yuv_full_range) = source_codes(shape.source);
        let mut info = BatchInfo {
            parameters: &mut *parameters,
            width: shape.width,
            height: shape.height,
            components: COMPONENTS as u32,
            source_precision: u32::from(shape.source_precision),
            precision: u32::from(shape.precision),
            callback: frame_finished,
            xyz_on_device: false,
            source_format,
            yuv_matrix,
            yuv_full_range,
        };
        take_warnings();
        // SAFETY: the plugin copies the parameters before it returns.
        match unsafe { (self.plugin.batch_begin)(&mut info) } {
            0 => {}
            1 => return Ok(None),
            _ => return Err(device_error("the plugin could not start a batch")),
        }
        *running = Some(Arc::new(Running {
            shell: Image {
                components: (0..COMPONENTS)
                    .map(|_| Component {
                        width: shape.width,
                        height: shape.height,
                        precision: shape.precision,
                        signed: false,
                        data: Vec::new(),
                    })
                    .collect(),
            },
            options: Options {
                threads: Some(1),
                ..options.clone()
            },
            profile: profile.copied(),
            is_layout_checked: AtomicBool::new(false),
            header_estimate: HeaderEstimate::default(),
            finished: Box::new(finished),
        }));
        Ok(Some(Batch {
            plugin: self.plugin,
            shape,
            transforms_to_xyz: info.xyz_on_device,
            is_running: true,
        }))
    }
}

pub struct Batch {
    plugin: Plugin,
    shape: FrameShape,
    transforms_to_xyz: bool,
    is_running: bool,
}

impl fmt::Debug for Batch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Batch")
            .field("shape", &self.shape)
            .field("transforms_to_xyz", &self.transforms_to_xyz)
            .finish_non_exhaustive()
    }
}

impl Batch {
    pub fn transforms_to_xyz(&self) -> bool {
        self.transforms_to_xyz
    }

    pub fn submit(&self, frame: usize, planes: &[Plane]) -> Result<()> {
        let sizes = plane_sizes(&self.shape);
        let fits = planes.len() == sizes.len()
            && planes.iter().zip(&sizes).all(|(plane, &(row, rows))| {
                plane.stride >= row && plane.data.len() >= plane.stride * (rows - 1) + row
            });
        if !fits {
            return Err(Error::invalid(
                "GPU frame",
                format!("planes that do not fill {:?}", self.shape),
            ));
        }
        let mut data = [std::ptr::null(); COMPONENTS];
        let mut strides = [0; COMPONENTS];
        for (k, plane) in planes.iter().enumerate() {
            data[k] = plane.data.as_ptr();
            strides[k] = plane.stride;
        }
        // SAFETY: the planes cover the shape the batch was begun with.
        let is_queued = unsafe {
            (self.plugin.batch_submit)(data.as_ptr(), strides.as_ptr(), frame as *mut c_void)
        };
        match is_queued {
            true => Ok(()),
            false => Err(device_error("the plugin did not take the frame")),
        }
    }

    pub fn end(mut self) -> Result<()> {
        self.stop()
    }

    fn stop(&mut self) -> Result<()> {
        self.is_running = false;
        // SAFETY: this value stands for the one running batch.
        let is_drained = unsafe { (self.plugin.batch_end)() };
        *RUNNING.write().unwrap_or_else(PoisonError::into_inner) = None;
        match is_drained {
            true => Ok(()),
            false => Err(device_error("the plugin could not finish the batch")),
        }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        if self.is_running {
            let _ = self.stop();
        }
    }
}

struct Running {
    shell: Image,
    options: Options,
    profile: Option<Profile>,
    is_layout_checked: AtomicBool,
    header_estimate: HeaderEstimate,
    finished: Box<dyn Fn(usize, Result<Vec<u8>>) + Send + Sync>,
}

unsafe extern "C" fn frame_finished(frame: *mut FinishedFrame) -> u64 {
    let running = RUNNING
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
        .expect("frames finish while their batch runs");
    // SAFETY: the plugin keeps the frame and its tile until this returns.
    let (tile, number) = unsafe { ((*frame).tile.as_ref(), (*frame).host_data as usize) };
    let codestream = match tile {
        // SAFETY: as above.
        Some(tile) => unsafe { write_frame(&running, tile) },
        None => Err(device_error("the plugin returned no code-blocks")),
    };
    let length = codestream.as_ref().map_or(0, |bytes| bytes.len() as u64);
    (running.finished)(number, codestream);
    length
}

unsafe fn write_frame(running: &Running, tile: &Tile) -> Result<Vec<u8>> {
    let options = Options {
        // SAFETY: as the caller promises.
        steps: match running.options.reversible {
            true => None,
            false => Some(unsafe { steps(tile, running.shell.components[0].precision) }),
        },
        ..running.options.clone()
    };
    let write = |options: &Options| {
        // SAFETY: as the caller promises.
        let blocks = unsafe { ready_blocks(tile) };
        let ready = ReadyFrame {
            blocks,
            header_estimate: &running.header_estimate,
        };
        encode::encode_ready(&running.shell, ready, options)
    };
    match &running.profile {
        Some(profile) => {
            let checked = |codestream: &[u8]| {
                if running.is_layout_checked.load(Ordering::Relaxed) {
                    return profile::check_known_layout(codestream, *profile);
                }
                let report = profile::check_codestream(codestream, Some(*profile))?;
                if report.violations.is_empty() {
                    running.is_layout_checked.store(true, Ordering::Relaxed);
                }
                Ok(report)
            };
            profile::encode_within_limits(&options, profile, checked, write)
        }
        None => write(&options),
    }
}

unsafe fn each<'a, T: 'a>(items: *const *const T, count: usize) -> impl Iterator<Item = &'a T> {
    // SAFETY: as the caller promises.
    (0..count).map(move |i| unsafe { &**items.add(i) })
}

unsafe fn steps(tile: &Tile, precision: u8) -> Vec<(u8, u16)> {
    // SAFETY: the plugin fills every count to match its array.
    unsafe {
        let component = &**tile.components;
        each(component.resolutions, component.resolution_count.into())
            .flat_map(|resolution| each(resolution.bands, resolution.band_count.into()))
            .map(|band| step_bits(band.step, precision))
            .collect()
    }
}

fn step_bits(step: f32, precision: u8) -> (u8, u16) {
    let exponent = step.log2().floor() as i32;
    let mantissa = (step / 2f32.powi(exponent) - 1.0) * 2048.0;
    // the plugin's bands leave out the gain T.800 counts into a band's range, so it cancels here
    ((i32::from(precision) - exponent) as u8, mantissa as u16)
}

unsafe fn ready_blocks<'a>(tile: &'a Tile) -> Vec<ReadyBlock<'a>> {
    let mut blocks = Vec::new();
    // SAFETY: the plugin fills every count to match its array.
    unsafe {
        for component in each(tile.components, tile.component_count.into()) {
            for resolution in each(component.resolutions, component.resolution_count.into()) {
                let bands = || each(resolution.bands, resolution.band_count.into());
                let precincts = bands().map(|b| b.precinct_count).max().unwrap_or(0) as usize;
                for p in 0..precincts {
                    for band in bands() {
                        let precinct = &**band.precincts.add(p);
                        let coded = each(precinct.blocks, precinct.block_count as usize);
                        blocks.extend(coded.map(|block| ready_block(block)));
                    }
                }
            }
        }
    }
    blocks
}

unsafe fn ready_block<'a>(block: &'a plugin::CodeBlock) -> ReadyBlock<'a> {
    let (data, passes) = match block.pass_count {
        0 => (&[][..], &[][..]),
        // SAFETY: the plugin keeps both arrays as long as the block.
        count => unsafe {
            (
                std::slice::from_raw_parts(block.data, block.data_len as usize),
                std::slice::from_raw_parts(block.passes, count.into()),
            )
        },
    };
    ReadyBlock {
        samples: block.samples,
        coded: CodedBlock {
            planes: match passes.is_empty() {
                true => 0,
                false => block.planes.into(),
            },
            data: data.into(),
            passes: passes
                .iter()
                .map(|pass| PassPoint {
                    rate: pass.rate.into(),
                    dist: pass.distortion,
                })
                .collect(),
        },
    }
}

fn source_codes(source: Source) -> (c_int, c_int, bool) {
    match source {
        Source::Rgb16 => (3, 1, false),
        Source::Yuv {
            chroma_is_half_height,
            matrix,
            full_range,
        } => (
            match chroma_is_half_height {
                true => 1,
                false => 2,
            },
            match matrix {
                YuvMatrix::Bt601 => 0,
                YuvMatrix::Bt709 => 1,
                YuvMatrix::Bt2020 => 2,
            },
            full_range,
        ),
    }
}

fn plane_sizes(shape: &FrameShape) -> Vec<(usize, usize)> {
    let (width, height) = (shape.width as usize, shape.height as usize);
    match shape.source {
        Source::Rgb16 => vec![(width * COMPONENTS * 2, height)],
        Source::Yuv {
            chroma_is_half_height,
            ..
        } => {
            let sample = if shape.source_precision > 8 { 2 } else { 1 };
            let rows = if chroma_is_half_height {
                height.div_ceil(2)
            } else {
                height
            };
            let chroma = (width.div_ceil(2) * sample, rows);
            vec![(width * sample, height), chroma, chroma]
        }
    }
}

fn compress_parameters(shape: &FrameShape, options: &Options) -> Option<Box<CompressParameters>> {
    let plain = options.part2.is_empty()
        && options.overrides.is_empty()
        && options.roi.is_none()
        && options.tile_size.is_none()
        && options.target_bits.is_none()
        && options.steps.is_none()
        && options.quality.is_none()
        && options.qfactor.is_none()
        && options.modes.0 == 0
        && options.origin == (0, 0)
        && options.anchor == (false, false)
        && options.layers.len() == 1
        && options.subsampling.iter().all(|&s| s == (1, 1));
    if !plain {
        return None;
    }
    // SAFETY: every field is a number, a flag or an array of them, for which zero is valid.
    let mut parameters: Box<CompressParameters> = unsafe { Box::new(std::mem::zeroed()) };
    let raw = f64::from(shape.width)
        * f64::from(shape.height)
        * COMPONENTS as f64
        * f64::from(shape.precision)
        / 8.0;
    let ratio = match options.layers[0] {
        Layer::Bytes(bytes) => Some(raw / bytes as f64),
        Layer::Ratio(ratio) => Some(ratio),
        _ => options.max_bytes.map(|bytes| raw / bytes as f64),
    };
    if let Some(ratio) = ratio {
        parameters.allocates_by_rate = true;
        parameters.layer_rate[0] = ratio;
    }
    if let Layer::Psnr(db) = options.layers[0] {
        parameters.allocates_by_quality = true;
        parameters.layer_distortion[0] = db;
    }
    parameters.layer_count = 1;
    parameters.guard_bits = options.guard_bits;
    parameters.progression = match options.progression {
        Progression::Lrcp => 0,
        Progression::Rlcp => 1,
        Progression::Rpcl => 2,
        Progression::Pcrl => 3,
        Progression::Cprl => 4,
    };
    parameters.resolution_count = options.levels + 1;
    parameters.block_width = 1 << options.block.0;
    parameters.block_height = 1 << options.block.1;
    parameters.irreversible = !options.reversible;
    parameters.roi_component = plugin::NO_REGION;
    if !options.precincts.is_empty() {
        parameters.coding_style = plugin::CODING_STYLE_PRECINCTS;
        parameters.precinct_count = u32::from(options.levels) + 1;
        for resolution in 0..=usize::from(options.levels) {
            let from_top = usize::from(options.levels) - resolution;
            let (width, height) = *options
                .precincts
                .get(from_top)
                .or(options.precincts.last())
                .expect("not empty");
            parameters.precinct_widths[from_top] = 1 << width;
            parameters.precinct_heights[from_top] = 1 << height;
        }
    }
    parameters.subsampling_dx = 1;
    parameters.subsampling_dy = 1;
    parameters.mct = options.mct.unwrap_or(true).into();
    parameters.max_codestream_bytes = options.max_bytes.unwrap_or(0);
    parameters.rsiz = options.rsiz;
    if let Some(gamma) = shape.xyz_source_gamma {
        parameters.transforms_to_xyz = true;
        parameters.xyz_source_gamma = gamma;
    }
    Some(parameters)
}
