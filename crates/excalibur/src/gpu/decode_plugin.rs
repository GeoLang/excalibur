use std::ffi::{c_char, c_int, c_void};

use super::plugin::Tile;

const PATH_LEN: usize = 4096;
pub(super) const MAX_RESOLUTIONS: usize = 33;

pub(super) const PHASE_HEADER: u32 = 1;
pub(super) const PHASE_PACKETS: u32 = 2;
pub(super) const PHASE_PICTURE: u32 = 8;
pub(super) const PHASE_CLEAN: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HeaderInfo {
    pub block_width: u32,
    pub block_height: u32,
    pub irreversible: bool,
    pub mct: u8,
    pub rsiz: u16,
    pub resolution_count: u8,
    pub progression: c_int,
    pub coding_style: u8,
    pub block_style: u8,
    pub precinct_widths: [u32; MAX_RESOLUTIONS],
    pub precinct_heights: [u32; MAX_RESOLUTIONS],
    pub tile_x0: u32,
    pub tile_y0: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_wide: u16,
    pub tiles_high: u16,
    pub layer_count: u16,
}

#[repr(C)]
pub(super) struct ImageComponent {
    pub x0: u32,
    pub y0: u32,
    pub width: u32,
    pub stride: u32,
    pub height: u32,
    pub dx: u8,
    pub dy: u8,
    pub precision: u8,
    pub signed: bool,
    pub data: *mut i32,
    pub owns_data: bool,
}

#[repr(C)]
pub(super) struct PluginImage {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub component_count: u16,
    pub colour_space: c_int,
    pub components: *mut ImageComponent,
}

#[repr(C)]
pub(super) struct DecompressParameters {
    reduce: u8,
    layers: u16,
    input: [c_char; PATH_LEN],
    output: [c_char; PATH_LEN],
    input_format: c_int,
    output_format: c_int,
    window: [f64; 4],
    tile: u16,
    device: i32,
    kernel_build_options: u32,
    repeats: u32,
    threads: u32,
    verbose: bool,
    user_data: *mut c_void,
}

#[repr(C)]
pub(super) struct DisplayTables {
    pub transfer: *const f32,
    pub matrix: *const f32,
    pub output_thresholds: *const f32,
}

pub(super) type PullCallback =
    unsafe extern "C" fn(*mut c_void, *mut *const u8, *mut usize, *mut *mut c_void) -> bool;

#[repr(C)]
pub(super) struct DecodeBatchInfo {
    pub parameters: *mut DecompressParameters,
    pub header: HeaderInfo,
    pub image: *mut PluginImage,
    pub pull: PullCallback,
    pub pull_user: *mut c_void,
    pub srgb_output: bool,
    pub display: *const DisplayTables,
    pub rgb8_on_device: bool,
}

#[repr(C)]
pub(super) struct DecodeFrame {
    pub phase: u32,
    pub header: HeaderInfo,
    pub image: *mut PluginImage,
    pub tile: *mut Tile,
    pub codestream: *const u8,
    pub codestream_len: usize,
    pub frame_user: *mut c_void,
}

pub(super) type DecodeCallback = unsafe extern "C" fn(*mut DecodeFrame) -> i32;

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<HeaderInfo>() == 312);
    assert!(offset_of!(HeaderInfo, block_style) == 21);
    assert!(offset_of!(HeaderInfo, precinct_widths) == 24);
    assert!(offset_of!(HeaderInfo, layer_count) == 308);
    assert!(size_of::<ImageComponent>() == 40);
    assert!(offset_of!(ImageComponent, precision) == 22);
    assert!(offset_of!(ImageComponent, data) == 24);
    assert!(size_of::<PluginImage>() == 32);
    assert!(size_of::<DecompressParameters>() == 8272);
    assert!(offset_of!(DecompressParameters, window) == 8208);
    assert!(offset_of!(DecompressParameters, user_data) == 8264);
    assert!(size_of::<DecodeBatchInfo>() == 368);
    assert!(offset_of!(DecodeBatchInfo, image) == 320);
    assert!(offset_of!(DecodeBatchInfo, rgb8_on_device) == 360);
    assert!(size_of::<DecodeFrame>() == 360);
    assert!(offset_of!(DecodeFrame, image) == 320);
    assert!(offset_of!(DecodeFrame, frame_user) == 352);
};
