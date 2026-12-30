use std::ffi::{c_char, c_int, c_void};
use std::path::Path;

use super::decode_plugin::{DecodeBatchInfo, DecodeCallback};
use crate::error::{Error, Result};

const PATH_LEN: usize = 4096;
const MAX_LAYERS: usize = 256;
const MAX_RESOLUTIONS: usize = 33;

pub(super) const CODING_STYLE_PRECINCTS: u8 = 1;
pub(super) const NO_REGION: i32 = -1;

#[repr(C)]
pub(super) struct Pass {
    pub rate: u16,
    pub distortion: f64,
    pub length: u16,
    pub term: u8,
    pub slope: u16,
}

#[repr(C)]
pub(super) struct CodeBlock {
    debug_bounds: [u32; 4],
    context_stream: *mut u32,
    pub samples: u32,
    pub data: *const u8,
    pub data_len: u32,
    pub planes: u8,
    pub pass_count: u8,
    pub passes: *const Pass,
    sorted_index: u32,
    cleanup_len: u32,
    refinement_len: u32,
    missing_msbs: u8,
}

#[repr(C)]
pub(super) struct Precinct {
    pub block_count: u64,
    pub blocks: *const *const CodeBlock,
}

#[repr(C)]
pub(super) struct Band {
    orientation: u8,
    pub precinct_count: u64,
    pub precincts: *const *const Precinct,
    pub step: f32,
    planes: u8,
}

#[repr(C)]
pub(super) struct Resolution {
    level: u8,
    pub band_count: u8,
    pub bands: *const *const Band,
}

#[repr(C)]
pub(super) struct TileComponent {
    pub resolution_count: u8,
    pub resolutions: *const *const Resolution,
}

#[repr(C)]
pub(super) struct Tile {
    flags: u32,
    pub component_count: u16,
    pub components: *const *const TileComponent,
}

#[repr(C)]
pub(super) struct CompressParameters {
    pub tile_size_on: bool,
    pub tx0: u32,
    pub ty0: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub layer_count: u16,
    pub allocates_by_rate: bool,
    pub layer_rate: [f64; MAX_LAYERS],
    pub allocates_by_quality: bool,
    pub layer_distortion: [f64; MAX_LAYERS],
    pub coding_style: u8,
    pub guard_bits: u8,
    pub progression: c_int,
    pub poc_count: u32,
    pub resolution_count: u8,
    pub block_width: u32,
    pub block_height: u32,
    pub block_style: u8,
    pub irreversible: bool,
    pub roi_component: i32,
    pub roi_shift: u32,
    pub precinct_count: u32,
    pub precinct_widths: [u32; MAX_RESOLUTIONS],
    pub precinct_heights: [u32; MAX_RESOLUTIONS],
    input: [c_char; PATH_LEN],
    output: [c_char; PATH_LEN],
    pub image_x0: u32,
    pub image_y0: u32,
    pub subsampling_dx: u8,
    pub subsampling_dy: u8,
    input_format: c_int,
    output_format: c_int,
    tile_parts_on: bool,
    tile_part_divider: u8,
    pub mct: u8,
    pub max_codestream_bytes: u64,
    pub max_component_bytes: u64,
    pub rsiz: u16,
    frame_rate: u16,
    pub threads: u32,
    device: i32,
    duration: u32,
    kernel_build_options: u32,
    repeats: u32,
    verbose: bool,
    shared_memory: bool,
    pub transforms_to_xyz: bool,
    pub xyz_source_gamma: f32,
}

#[repr(C)]
struct StreamParameters {
    file: *const c_char,
    buffer: *mut u8,
    buffer_len: usize,
    compressed_len: usize,
}

#[repr(C)]
pub(super) struct FinishedFrame {
    input: *const c_char,
    output_is_relative: bool,
    output: *const c_char,
    parameters: *mut CompressParameters,
    image: *mut c_void,
    pub tile: *const Tile,
    stream: StreamParameters,
    error: u32,
    pub host_data: *mut c_void,
}

pub(super) type FrameCallback = unsafe extern "C" fn(*mut FinishedFrame) -> u64;

#[repr(C)]
pub(super) struct BatchInfo {
    pub parameters: *mut CompressParameters,
    pub width: u32,
    pub height: u32,
    pub components: u32,
    pub source_precision: u32,
    pub precision: u32,
    pub callback: FrameCallback,
    pub xyz_on_device: bool,
    pub source_format: c_int,
    pub yuv_matrix: c_int,
    pub yuv_full_range: bool,
}

#[repr(C)]
pub(super) struct InitInfo {
    pub device: i32,
    pub verbose: bool,
    pub license: *const c_char,
    pub server: *const c_char,
    pub threads: u32,
}

pub(super) type LogCallback = unsafe extern "C" fn(*const c_char, *mut c_void);

#[repr(C)]
pub(super) struct LogHandlers {
    pub info: LogCallback,
    pub warn: LogCallback,
    pub error: LogCallback,
    pub client_data: *mut c_void,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<Pass>() == 24);
    assert!(offset_of!(Pass, slope) == 20);
    assert!(size_of::<CodeBlock>() == 72);
    assert!(offset_of!(CodeBlock, passes) == 48);
    assert!(size_of::<Band>() == 32);
    assert!(offset_of!(Band, step) == 24);
    assert!(size_of::<CompressParameters>() == 12696);
    assert!(offset_of!(CompressParameters, coding_style) == 4128);
    assert!(offset_of!(CompressParameters, precinct_widths) == 4168);
    assert!(offset_of!(CompressParameters, mct) == 12646);
    assert!(offset_of!(CompressParameters, transforms_to_xyz) == 12690);
    assert!(offset_of!(CompressParameters, xyz_source_gamma) == 12692);
    assert!(size_of::<FinishedFrame>() == 96);
    assert!(offset_of!(FinishedFrame, tile) == 40);
    assert!(offset_of!(FinishedFrame, host_data) == 88);
    assert!(size_of::<BatchInfo>() == 56);
    assert!(offset_of!(BatchInfo, yuv_full_range) == 52);
    assert!(size_of::<InitInfo>() == 32);
};

#[derive(Clone, Copy)]
pub(super) struct Plugin {
    pub set_log_handlers: unsafe extern "C" fn(LogHandlers),
    pub init: unsafe extern "C" fn(InitInfo) -> bool,
    pub batch_begin: unsafe extern "C" fn(*mut BatchInfo) -> i32,
    pub batch_submit: unsafe extern "C" fn(*const *const u8, *const usize, *mut c_void) -> bool,
    pub batch_end: unsafe extern "C" fn() -> bool,
    pub decode_begin: unsafe extern "C" fn(*mut DecodeBatchInfo, DecodeCallback) -> i32,
    pub decode_end: unsafe extern "C" fn() -> bool,
}

impl Plugin {
    pub fn load(path: &Path) -> Result<Plugin> {
        let failed = |e: libloading::Error| Error::Device {
            detail: format!("cannot load {}: {e}", path.display()),
        };
        // SAFETY: the caller names the plugin, whose constructors only set up its own globals.
        let library = unsafe { libloading::Library::new(path) }.map_err(failed)?;
        // SAFETY: the types are those the plugin's header declares.
        let plugin = unsafe {
            Plugin {
                set_log_handlers: *library.get(b"gpup_set_log_handlers").map_err(failed)?,
                init: *library.get(b"gpup_init").map_err(failed)?,
                batch_begin: *library.get(b"gpup_batch_memory_begin").map_err(failed)?,
                batch_submit: *library
                    .get(b"gpup_batch_memory_submit_planes")
                    .map_err(failed)?,
                batch_end: *library.get(b"gpup_batch_memory_end").map_err(failed)?,
                decode_begin: *library
                    .get(b"gpup_batch_decompress_memory_begin")
                    .map_err(failed)?,
                decode_end: *library
                    .get(b"gpup_batch_decompress_memory_end")
                    .map_err(failed)?,
            }
        };
        // cuda crashes at exit when its library's code is unmapped first
        std::mem::forget(library);
        Ok(plugin)
    }
}
