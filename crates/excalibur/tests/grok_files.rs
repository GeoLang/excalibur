use std::ops::Range;
use std::path::PathBuf;

use excalibur::codestream::{Codestream, Progression};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};
use excalibur::io::rows::RowSource;
use excalibur::io::{self, Metadata, Raster, Samples, Source, Tag, WriteOptions};
use excalibur::jp2::{self, Meta, MetaEdit, Resolution, Stream};
use excalibur::{Document, Space};
use rayon::prelude::*;

const WIDTH: u32 = 37;
const HEIGHT: u32 = 150;
const ROWS_PER_READ: u32 = 64;

fn component(
    (width, height): (u32, u32),
    precision: u8,
    signed: bool,
    sample: impl Fn(u32, u32) -> i32,
) -> Component {
    let positions = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    Component {
        width,
        height,
        precision,
        signed,
        data: positions.map(|(x, y)| sample(x, y)).collect(),
    }
}

fn hashed(x: u32, y: u32) -> u32 {
    x * 7919 + y * 104_729 + x * y
}

fn hashed_component(precision: u8, signed: bool, offset: u32) -> Component {
    let range = 1u32 << precision;
    let lowest = if signed { range as i32 / 2 } else { 0 };
    component((WIDTH, HEIGHT), precision, signed, |x, y| {
        ((hashed(x, y) + offset) % range) as i32 - lowest
    })
}

fn decode(bytes: &[u8]) -> Image {
    Document::parse(bytes).unwrap().decode(bytes).unwrap()
}

fn through_codestream(raster: &Raster) -> Image {
    let mut options = Options::default();
    let image = io::prepare(raster, None, &mut options).unwrap();
    decode(&encode::encode(&image, &options).unwrap())
}

fn read_in_stripes(source: &mut dyn RowSource) -> Vec<Vec<i32>> {
    let mut planes = vec![Vec::new(); source.layout().len()];
    let mut stripe = Vec::new();
    for _ in 0..source.layout()[0].height.div_ceil(ROWS_PER_READ) {
        for (index, plane) in planes.iter_mut().enumerate() {
            source.read(index, ROWS_PER_READ, &mut stripe).unwrap();
            plane.extend_from_slice(&stripe);
        }
    }
    planes
}

fn assert_stripes(source: &mut (dyn RowSource + Send), expected: &[Component], case: &str) {
    let planes = read_in_stripes(source);
    assert_eq!(planes.len(), expected.len(), "{case}: component count");
    for (index, (plane, component)) in planes.iter().zip(expected).enumerate() {
        assert!(*plane == component.data, "{case}: component {index} rows");
    }
    source.rewind().unwrap();
    let codestream = encode::encode_rows(source, &Options::default()).unwrap();
    let decoded = decode(&codestream).components;
    assert!(decoded == expected, "{case}: rows through a codestream");
}

fn assert_picture(raster: &Raster, expected: &[Component], case: &str) {
    let components = &raster.image.components;
    assert_eq!(components.len(), expected.len(), "{case}: component count");
    for (index, (found, wanted)) in components.iter().zip(expected).enumerate() {
        assert_eq!(found.precision, wanted.precision, "{case}: {index}");
        assert_eq!(found.signed, wanted.signed, "{case}: {index}");
        assert!(found == wanted, "{case}: component {index} samples");
    }
    let decoded = through_codestream(raster).components;
    assert!(decoded == expected, "{case}: through a codestream");
}

const UNCOMPRESSED: u32 = 0;
const RLE8: u32 = 1;
const RLE4: u32 = 2;
const BITFIELDS: u32 = 3;

#[derive(Clone, Copy)]
struct Bitmap {
    name: &'static str,
    size: (u32, u32),
    bits: u16,
    compression: u32,
    top_down: bool,
    precisions: &'static [u8],
    shifts: &'static [u8],
}

impl Bitmap {
    fn sample(&self, x: u32, y: u32, channel: usize) -> u32 {
        (hashed(x, y) + channel as u32 * 29) % (1 << self.precisions[channel])
    }

    fn packed_row(&self, y: u32) -> Vec<u8> {
        let (width, bits) = (self.size.0, u32::from(self.bits));
        let mut row = Vec::new();
        if bits <= 8 {
            row.resize((width * bits).div_ceil(8) as usize, 0);
            for x in 0..width {
                let bit = x * bits;
                row[bit as usize / 8] |= (self.sample(x, y, 0) << (8 - bits - bit % 8)) as u8;
            }
        } else {
            for x in 0..width {
                let pixel = (0..self.precisions.len()).fold(0, |pixel, channel| {
                    pixel | self.sample(x, y, channel) << self.shifts[channel]
                });
                row.extend(&pixel.to_le_bytes()[..self.bits as usize / 8]);
            }
        }
        row.resize(row.len().next_multiple_of(4), 0);
        row
    }

    fn run_length_row(&self, y: u32) -> Vec<u8> {
        let index_shift = if self.compression == RLE4 { 4 } else { 0 };
        let runs = (0..self.size.0).flat_map(|x| [1, (self.sample(x, y, 0) << index_shift) as u8]);
        runs.chain([0, 0]).collect()
    }

    fn bytes(&self) -> Vec<u8> {
        let (width, height) = self.size;
        let mut pixels = Vec::new();
        for file_row in 0..height {
            let y = if self.top_down {
                file_row
            } else {
                height - 1 - file_row
            };
            pixels.extend(match self.compression {
                RLE8 | RLE4 => self.run_length_row(y),
                _ => self.packed_row(y),
            });
        }
        let info_size: u32 = if self.compression == BITFIELDS {
            56
        } else {
            40
        };
        let palette_entries = if self.bits <= 8 { 1u32 << self.bits } else { 0 };
        let pixel_offset = 14 + info_size + palette_entries * 4;
        let stated_height = if self.top_down {
            height.wrapping_neg()
        } else {
            height
        };
        let mut file = b"BM".to_vec();
        let mut put = |values: &[u32]| file.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let pixel_bytes = pixels.len() as u32;
        put(&[pixel_offset + pixel_bytes, 0, pixel_offset]);
        put(&[info_size, width, stated_height]);
        put(&[1 | u32::from(self.bits) << 16, self.compression]);
        put(&[pixel_bytes, 2835, 2835, palette_entries, 0]);
        if self.compression == BITFIELDS {
            let masks = (0..4).map(|channel| match self.precisions.get(channel) {
                Some(precision) => ((1 << precision) - 1) << self.shifts[channel],
                None => 0,
            });
            put(&masks.collect::<Vec<u32>>());
        }
        for entry in 0..palette_entries {
            put(&[entry * 255 / (palette_entries - 1) * 0x01_0101]);
        }
        file.extend(pixels);
        file
    }
}

const BITMAPS: [Bitmap; 8] = {
    const fn bitmap(
        name: &'static str,
        bits: u16,
        compression: u32,
        precisions: &'static [u8],
        shifts: &'static [u8],
    ) -> Bitmap {
        Bitmap {
            name,
            size: (WIDTH, HEIGHT),
            bits,
            compression,
            top_down: false,
            precisions,
            shifts,
        }
    }
    [
        bitmap("1 bit", 1, UNCOMPRESSED, &[1], &[]),
        bitmap("4 bit", 4, UNCOMPRESSED, &[4], &[]),
        bitmap("8 bit", 8, UNCOMPRESSED, &[8], &[]),
        bitmap("16 bit", 16, UNCOMPRESSED, &[5, 5, 5], &[10, 5, 0]),
        bitmap("24 bit", 24, UNCOMPRESSED, &[8, 8, 8], &[16, 8, 0]),
        bitmap("32 bit", 32, UNCOMPRESSED, &[8, 8, 8], &[16, 8, 0]),
        bitmap("565 bit fields", 16, BITFIELDS, &[5, 6, 5], &[11, 5, 0]),
        bitmap(
            "10-10-10-2 bit fields",
            32,
            BITFIELDS,
            &[10, 10, 10, 2],
            &[20, 10, 0, 30],
        ),
    ]
};

fn assert_palette_survives(raster: &Raster, bitmap: &Bitmap, case: &str) {
    let palette = raster.meta.palette.clone().expect(case);
    let indices = component(bitmap.size, bitmap.precisions[0], false, |x, y| {
        bitmap.sample(x, y, 0) as i32
    });
    assert!(palette.indices == indices, "{case}: palette indices");
    let options = Options {
        palette: Some((palette.columns, palette.bits)),
        colour_space: Some(17),
        ..Options::default()
    };
    let image = Image {
        components: vec![palette.indices],
    };
    let file = encode::encode_jp2(&image, &options).unwrap();
    let document = Document::parse(&file).unwrap();
    assert!(document.decode(&file).unwrap() == image, "{case}: indices");
    let rendered = document.render(&file).unwrap().image;
    assert!(rendered == raster.image, "{case}: colours of the indices");
}

#[test]
fn bitmaps_of_every_depth_and_row_order_have_their_pixels() {
    let mut bitmaps = Vec::new();
    for top_down in [false, true] {
        bitmaps.extend(BITMAPS.map(|bitmap| Bitmap { top_down, ..bitmap }));
    }
    bitmaps.push(Bitmap {
        name: "run length 8 bit",
        compression: RLE8,
        ..BITMAPS[2]
    });
    bitmaps.push(Bitmap {
        name: "run length 4 bit",
        compression: RLE4,
        ..BITMAPS[1]
    });
    // the last 31 of the 64 bits in each stored row are padding
    bitmaps.push(Bitmap {
        name: "1 bit, 33 wide",
        size: (33, 3),
        ..BITMAPS[0]
    });
    bitmaps.par_iter().for_each(|bitmap| {
        let order = if bitmap.top_down { "down" } else { "up" };
        let case = format!("{}, rows going {order}", bitmap.name);
        let raster = io::read("x.bmp", &bitmap.bytes(), None).expect(&case);
        let highest = (1 << bitmap.precisions[0]) - 1;
        let expected: Vec<Component> = (0..bitmap.precisions.len())
            .map(|channel| match bitmap.bits {
                ..=8 => component(bitmap.size, 8, false, |x, y| {
                    (bitmap.sample(x, y, 0) * 255 / highest) as i32
                }),
                _ => component(bitmap.size, bitmap.precisions[channel], false, |x, y| {
                    bitmap.sample(x, y, channel) as i32
                }),
            })
            .collect();
        assert_picture(&raster, &expected, &case);
        if bitmap.bits < 8 {
            assert_palette_survives(&raster, bitmap, &case);
        }
    });
}

#[test]
fn a_cut_bitmap_is_refused() {
    let whole = BITMAPS[4].bytes();
    assert!(io::read("x.bmp", &whole, None).is_ok());
    let cut = &whole[..whole.len() - 100];
    assert!(io::read("x.bmp", cut, None).is_err());
}

struct Pnm {
    name: &'static str,
    magic: u8,
    tuple: &'static str,
    channels: u32,
    highest: u32,
}

impl Pnm {
    fn extension(&self) -> &'static str {
        if self.magic == 7 { "x.pam" } else { "x.pnm" }
    }

    fn sample(&self, x: u32, y: u32, channel: u32) -> u32 {
        (hashed(x, y) + channel * 1_299_709) % (self.highest + 1)
    }

    fn bytes(&self, replaced: Option<(usize, u32)>) -> Vec<u8> {
        let (channels, highest) = (self.channels, self.highest);
        let header = match self.magic {
            7 => format!(
                "P7\nWIDTH {WIDTH}\nHEIGHT {HEIGHT}\nDEPTH {channels}\nMAXVAL {highest}\n\
                 TUPLTYPE {}\nENDHDR\n",
                self.tuple
            ),
            magic => format!("P{magic}\n{WIDTH} {HEIGHT}\n{highest}\n"),
        };
        let mut samples = Vec::new();
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                samples.extend((0..channels).map(|channel| self.sample(x, y, channel)));
            }
        }
        if let Some((index, value)) = replaced {
            samples[index] = value;
        }
        let bytes = if highest > 255 { 2 } else { 1 };
        let body = samples
            .iter()
            .flat_map(|sample| sample.to_be_bytes().into_iter().skip(4 - bytes));
        header.into_bytes().into_iter().chain(body).collect()
    }
}

#[test]
fn portable_maps_of_every_depth_have_their_samples() {
    let map = |name, magic, tuple, channels, highest| Pnm {
        name,
        magic,
        tuple,
        channels,
        highest,
    };
    let maps = [
        map("P5 8 bit", 5, "", 1, 255),
        map("P5 up to 200", 5, "", 1, 200),
        map("P5 16 bit", 5, "", 1, 65535),
        map("P5 up to 1000", 5, "", 1, 1000),
        map("P6 8 bit", 6, "", 3, 255),
        map("P6 12 bit", 6, "", 3, 4095),
        map("P7 grey 8 bit", 7, "GRAYSCALE", 1, 255),
        map("P7 grey and alpha 8 bit", 7, "GRAYSCALE_ALPHA", 2, 255),
        map("P7 RGB 8 bit", 7, "RGB", 3, 255),
        map("P7 RGB and alpha 8 bit", 7, "RGB_ALPHA", 4, 255),
        map("P7 grey 16 bit", 7, "GRAYSCALE", 1, 65535),
        map("P7 grey and alpha 16 bit", 7, "GRAYSCALE_ALPHA", 2, 65535),
        map("P7 RGB 16 bit", 7, "RGB", 3, 65535),
        map("P7 RGB and alpha 16 bit", 7, "RGB_ALPHA", 4, 65535),
    ];
    maps.par_iter().for_each(|map| {
        let file = map.bytes(None);
        let precision = (32 - map.highest.leading_zeros()) as u8;
        let expected: Vec<Component> = (0..map.channels)
            .map(|channel| {
                component((WIDTH, HEIGHT), precision, false, |x, y| {
                    map.sample(x, y, channel) as i32
                })
            })
            .collect();
        let raster = io::read(map.extension(), &file, None).expect(map.name);
        assert_picture(&raster, &expected, map.name);
        assert_eq!(raster.alpha, map.tuple.ends_with("ALPHA"), "{}", map.name);
        if map.magic != 7 {
            let mut rows = io::pnm::Rows::new(Source::from(file)).expect(map.name);
            assert_stripes(&mut rows, &expected, map.name);
        }
    });
}

#[test]
fn a_portable_map_sample_above_the_highest_value_is_refused() {
    let mut accepted = Vec::new();
    for (magic, channels, highest) in [(5, 1, 200), (6, 3, 1000), (7, 3, 1000)] {
        let map = Pnm {
            name: "",
            magic,
            tuple: "RGB",
            channels,
            highest,
        };
        let index = (100 * WIDTH * channels + 5) as usize;
        for sample in [highest + 1, highest * 5 / 4] {
            let case = format!("P{magic} up to {highest} with a sample of {sample}");
            let file = map.bytes(Some((index, sample)));
            if io::read(map.extension(), &file, None).is_ok() {
                accepted.push(case.clone());
            }
            let encoded = io::pnm::Rows::new(Source::from(file))
                .and_then(|mut rows| encode::encode_rows(&mut rows, &Options::default()));
            if encoded.is_ok() {
                accepted.push(format!("{case}, by rows"));
            }
        }
    }
    assert!(accepted.is_empty(), "accepted:\n{}", accepted.join("\n"));
}

#[test]
fn bits_past_the_end_of_an_ascii_bitmap_are_left_out() {
    let mut file = b"P1\n3 2\n101\n011\n".to_vec();
    file.resize(file.len() + 200_000, b'0');
    let expected = [Component {
        width: 3,
        height: 2,
        precision: 1,
        signed: false,
        data: vec![0, 1, 0, 1, 0, 0],
    }];
    let raster = io::read("x.pbm", &file, None).unwrap();
    assert_picture(&raster, &expected, "P1");
    let mut rows = io::pnm::Rows::new(Source::from(file)).unwrap();
    assert_stripes(&mut rows, &expected, "P1");
}

fn sample_bytes(component: &Component, is_big_endian: bool) -> Vec<u8> {
    let size = usize::from(component.precision).div_ceil(8);
    let samples = component.data.iter();
    match is_big_endian {
        true => samples
            .flat_map(|v| v.to_be_bytes().into_iter().skip(4 - size))
            .collect(),
        false => samples
            .flat_map(|v| v.to_le_bytes().into_iter().take(size))
            .collect(),
    }
}

fn pgx(component: &Component, is_big_endian: bool) -> Vec<u8> {
    let order = if is_big_endian { "ML" } else { "LM" };
    let sign = if component.signed { '-' } else { '+' };
    let (precision, width, height) = (component.precision, component.width, component.height);
    let mut file = format!("PG {order} {sign}{precision} {width} {height}\n").into_bytes();
    file.extend(sample_bytes(component, is_big_endian));
    file
}

#[test]
fn pgx_files_of_every_depth_sign_and_byte_order_have_their_samples() {
    for (precision, signed, is_big_endian) in [
        (4, false, true),
        (4, true, true),
        (8, false, true),
        (8, true, true),
        (12, false, true),
        (12, true, false),
        (16, false, false),
        (16, true, true),
    ] {
        let case = format!("{precision} bit, signed {signed}, big endian {is_big_endian}");
        let expected = [hashed_component(precision, signed, 0)];
        let file = pgx(&expected[0], is_big_endian);
        let raster = io::read("x.pgx", &file, None).expect(&case);
        assert_picture(&raster, &expected, &case);
        let mut rows = io::pgx::Rows::new(Source::from(file)).expect(&case);
        assert_stripes(&mut rows, &expected, &case);
    }
}

#[test]
fn a_pgx_file_one_byte_short_is_refused() {
    let mut file = pgx(&hashed_component(12, false, 0), true);
    file.pop();
    assert!(io::read("x.pgx", &file, None).is_err());
    assert!(io::pgx::Rows::new(Source::from(file)).is_err());
}

#[test]
fn a_pgx_picture_keeps_its_place_on_the_grid() {
    let source = component((8, 6), 8, false, |x, y| ((x * 7 + y * 13) & 0xFF) as i32);
    let raster = io::read("x.pgx", &pgx(&source, true), None).unwrap();
    let options = Options {
        origin: (3, 5),
        ..Options::default()
    };
    let bytes = encode::encode(&raster.image, &options).unwrap();
    let siz = Document::parse(&bytes).unwrap().codestream.siz;
    assert_eq!((siz.x0, siz.y0, siz.width, siz.height), (3, 5, 11, 11));
    assert_eq!(decode(&bytes).components, [source]);
}

const GREY: u8 = 0;
const RGB: u8 = 2;
const PALETTE: u8 = 3;
const GREY_ALPHA: u8 = 4;
const RGB_ALPHA: u8 = 6;

struct Png {
    name: &'static str,
    colour_type: u8,
    depth: u32,
    is_interlaced: bool,
}

fn checked_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let checked = [&kind[..], body].concat();
    let remainder = checked.iter().fold(!0u32, |remainder, &byte| {
        (0..8).fold(remainder ^ u32::from(byte), |r, _| {
            (r >> 1) ^ (0xEDB8_8320 & (r & 1).wrapping_neg())
        })
    });
    [
        &(body.len() as u32).to_be_bytes()[..],
        &checked,
        &(!remainder).to_be_bytes(),
    ]
    .concat()
}

fn stored_zlib(body: &[u8]) -> Vec<u8> {
    let length = u16::try_from(body.len()).unwrap();
    let (low, high) = body.iter().fold((1u32, 0u32), |(low, high), &byte| {
        let low = (low + u32::from(byte)) % 65521;
        (low, (high + low) % 65521)
    });
    let mut out = vec![0x78, 0x01, 1];
    out.extend(length.to_le_bytes());
    out.extend((!length).to_le_bytes());
    out.extend(body);
    out.extend((high << 16 | low).to_be_bytes());
    out
}

fn filtered(row: &[u8], above: &[u8], pixel_bytes: usize, filter: u8) -> Vec<u8> {
    let predicted = |i: usize| -> u8 {
        let left = i.checked_sub(pixel_bytes);
        let a = left.map_or(0, |k| i32::from(row[k]));
        let b = i32::from(above[i]);
        let c = left.map_or(0, |k| i32::from(above[k]));
        let estimate = a + b - c;
        let nearest = [a, b, c].into_iter().min_by_key(|v| (estimate - v).abs());
        [0, a, b, (a + b) / 2, nearest.unwrap()][usize::from(filter)] as u8
    };
    let bytes = (0..row.len()).map(|i| row[i].wrapping_sub(predicted(i)));
    std::iter::once(filter).chain(bytes).collect()
}

impl Png {
    fn channels(&self) -> u32 {
        match self.colour_type {
            GREY | PALETTE => 1,
            GREY_ALPHA => 2,
            RGB => 3,
            _ => 4,
        }
    }

    fn stored(&self, x: u32, y: u32, channel: u32) -> u32 {
        (hashed(x, y) + channel * 15_485_863) % (1 << self.depth)
    }

    fn palette_value(index: u32, channel: u32) -> u8 {
        (index * 37 + channel * 101) as u8
    }

    fn packed_row(&self, columns: impl Iterator<Item = u32>, y: u32) -> Vec<u8> {
        let mut bits = Vec::new();
        for x in columns {
            for channel in 0..self.channels() {
                let value = self.stored(x, y, channel);
                bits.extend((0..self.depth).rev().map(|bit| value >> bit & 1));
            }
        }
        let byte = |eight: &[u32]| {
            let bits = eight.iter().enumerate();
            bits.fold(0, |byte, (place, bit)| byte | bit << (7 - place)) as u8
        };
        bits.chunks(8).map(byte).collect()
    }

    fn bytes(&self) -> Vec<u8> {
        const ADAM7: [(u32, u32, u32, u32); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let passes = if self.is_interlaced {
            &ADAM7[..]
        } else {
            &[(0, 0, 1, 1)]
        };
        let pixel_bytes = (self.channels() * self.depth).div_ceil(8) as usize;
        let mut rows = Vec::new();
        for &(left, top, across, down) in passes {
            let mut above = Vec::new();
            for y in (top..HEIGHT).step_by(down as usize) {
                let row = self.packed_row((left..WIDTH).step_by(across as usize), y);
                above.resize(row.len(), 0);
                rows.extend(filtered(&row, &above, pixel_bytes, (y / down % 5) as u8));
                above = row;
            }
        }
        let mut header = [WIDTH.to_be_bytes(), HEIGHT.to_be_bytes()].concat();
        let interlace = u8::from(self.is_interlaced);
        header.extend([self.depth as u8, self.colour_type, 0, 0, interlace]);
        let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
        file.extend(checked_chunk(b"IHDR", &header));
        if self.colour_type == PALETTE {
            let entries = (0..1u32 << self.depth)
                .flat_map(|index| (0..3).map(move |channel| Png::palette_value(index, channel)));
            file.extend(checked_chunk(b"PLTE", &entries.collect::<Vec<u8>>()));
        }
        file.extend(checked_chunk(b"IDAT", &stored_zlib(&rows)));
        file.extend(checked_chunk(b"IEND", &[]));
        file
    }

    fn expected(&self) -> Vec<Component> {
        let size = (WIDTH, HEIGHT);
        if self.colour_type == PALETTE {
            let colour = |channel| {
                component(size, 8, false, |x, y| {
                    i32::from(Png::palette_value(self.stored(x, y, 0), channel))
                })
            };
            return (0..3).map(colour).collect();
        }
        (0..self.channels())
            .map(|channel| {
                component(size, self.depth as u8, false, |x, y| {
                    self.stored(x, y, channel) as i32
                })
            })
            .collect()
    }
}

#[test]
fn png_files_of_every_kind_have_their_samples() {
    let png = |name, colour_type, depth, is_interlaced| Png {
        name,
        colour_type,
        depth,
        is_interlaced,
    };
    let files = [
        png("grey 1 bit", GREY, 1, false),
        png("grey 2 bit", GREY, 2, false),
        png("grey 4 bit interlaced", GREY, 4, true),
        png("grey 8 bit", GREY, 8, false),
        png("grey 16 bit interlaced", GREY, 16, true),
        png("grey and alpha 8 bit", GREY_ALPHA, 8, false),
        png("RGB 8 bit", RGB, 8, false),
        png("RGB 8 bit interlaced", RGB, 8, true),
        png("RGB and alpha 16 bit", RGB_ALPHA, 16, false),
        png("palette 4 bit", PALETTE, 4, false),
    ];
    files.par_iter().for_each(|png| {
        let raster = io::read("x.png", &png.bytes(), None).expect(png.name);
        assert_picture(&raster, &png.expected(), png.name);
        let has_alpha = matches!(png.colour_type, GREY_ALPHA | RGB_ALPHA);
        assert_eq!(raster.alpha, has_alpha, "{}", png.name);
    });
}

#[test]
fn a_cut_png_file_is_refused() {
    let whole = Png {
        name: "",
        colour_type: RGB,
        depth: 8,
        is_interlaced: false,
    }
    .bytes();
    assert!(io::read("x.png", &whole, None).is_ok());
    let cut = &whole[..whole.len() - 200];
    assert!(io::read("x.png", cut, None).is_err());
}

#[test]
fn raw_files_of_every_layout_have_their_samples() {
    for (channels, precision, signed, is_big_endian) in [
        (1, 10, false, true),
        (3, 8, false, true),
        (3, 8, true, false),
        (3, 12, false, false),
        (3, 16, true, true),
    ] {
        let sign = if signed { "s" } else { "u" };
        let order = if is_big_endian { "be" } else { "le" };
        let case = format!("{WIDTH},{HEIGHT},{channels},{precision},{sign},{order}");
        let layout = io::raw::Layout::parse(&case).unwrap();
        let expected: Vec<Component> = (0..channels)
            .map(|channel| hashed_component(precision, signed, channel * 15_485_863))
            .collect();
        let file: Vec<u8> = expected
            .iter()
            .flat_map(|component| sample_bytes(component, is_big_endian))
            .collect();
        let raster = io::raw::read(&file, &layout).expect(&case);
        assert_picture(&raster, &expected, &case);
        let mut rows = io::raw::Rows::new(Source::from(file.clone()), &layout, 0).expect(&case);
        assert_stripes(&mut rows, &expected, &case);
        let cut = file[..file.len() - 1].to_vec();
        assert!(io::raw::read(&cut, &layout).is_err(), "{case}: cut");
        let rows = io::raw::Rows::new(Source::from(cut), &layout, 0);
        assert!(rows.is_err(), "{case}: cut, by rows");
    }
}

const BLOCK: u32 = 8;

fn block_level(block_x: u32, block_y: u32, channel: u32) -> i32 {
    ((block_x * 56 + block_y * 104 + channel * 29) % 256) as i32
}

#[derive(Default)]
struct JpegBits {
    bytes: Vec<u8>,
    held: u32,
    held_bits: u32,
}

impl JpegBits {
    fn put(&mut self, value: u32, bits: u32) {
        for bit in (0..bits).rev() {
            self.held = self.held << 1 | (value >> bit & 1);
            self.held_bits += 1;
            if self.held_bits == 8 {
                self.bytes.push(self.held as u8);
                if self.held == 0xFF {
                    self.bytes.push(0);
                }
                (self.held, self.held_bits) = (0, 0);
            }
        }
    }
}

fn jpeg_of_flat_blocks(channels: u32, is_progressive: bool) -> Vec<u8> {
    const DC_CATEGORIES: u8 = 9;
    const DC_CODE_BITS: u32 = 4;
    let segment = |marker: u8, body: &[u8]| {
        let length = (body.len() as u16 + 2).to_be_bytes();
        [&[0xFF, marker][..], &length, body].concat()
    };
    let ids = 1..=channels as u8;
    let mut file = vec![0xFF, 0xD8];
    file.extend(segment(0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0"));
    // with every step at 8, the first coefficient of a flat block is its level less 128
    file.extend(segment(0xDB, &[&[0][..], &[8; 64]].concat()));
    let mut frame = vec![8, 0, HEIGHT as u8, 0, WIDTH as u8, channels as u8];
    frame.extend(ids.clone().flat_map(|id| [id, 0x11, 0]));
    let frame_marker = if is_progressive { 0xC2 } else { 0xC0 };
    file.extend(segment(frame_marker, &frame));
    let mut dc_table = vec![0, 0, 0, 0, DC_CATEGORIES];
    dc_table.resize(17, 0);
    dc_table.extend(0..DC_CATEGORIES);
    file.extend(segment(0xC4, &dc_table));
    let mut end_of_block_table = vec![0x10, 1];
    end_of_block_table.resize(18, 0);
    file.extend(segment(0xC4, &end_of_block_table));
    let mut scan = vec![channels as u8];
    scan.extend(ids.clone().flat_map(|id| [id, 0]));
    scan.extend([0, if is_progressive { 0 } else { 63 }, 0]);
    file.extend(segment(0xDA, &scan));
    let mut bits = JpegBits::default();
    let mut previous = vec![0; channels as usize];
    for block_y in 0..HEIGHT.div_ceil(BLOCK) {
        for block_x in 0..WIDTH.div_ceil(BLOCK) {
            for channel in 0..channels {
                let level = block_level(block_x, block_y, channel) - 128;
                let step = level - std::mem::replace(&mut previous[channel as usize], level);
                let category = 32 - step.unsigned_abs().leading_zeros();
                bits.put(category, DC_CODE_BITS);
                bits.put((step - i32::from(step < 0)) as u32, category);
                if !is_progressive {
                    bits.put(0, 1);
                }
            }
        }
    }
    bits.put(0x7F, 7);
    file.extend(bits.bytes);
    if is_progressive {
        // libjpeg and zune-jpeg smooth the blocks of progressive files without these scans
        for id in ids {
            file.extend(segment(0xDA, &[1, id, 0, 1, 63, 0]));
            let mut bits = JpegBits::default();
            for _ in 0..WIDTH.div_ceil(BLOCK) * HEIGHT.div_ceil(BLOCK) {
                bits.put(0, 1);
            }
            bits.put(0x7F, 7);
            file.extend(bits.bytes);
        }
    }
    file.extend([0xFF, 0xD9]);
    file
}

#[test]
fn jpeg_files_have_the_levels_of_their_blocks() {
    let size = (WIDTH, HEIGHT);
    for (case, channels, is_progressive) in [
        ("grey baseline", 1, false),
        ("colour baseline", 3, false),
        ("colour progressive", 3, true),
    ] {
        let file = jpeg_of_flat_blocks(channels, is_progressive);
        let raster = io::read("x.jpg", &file, None).expect(case);
        assert_eq!(raster.image.components.len(), channels as usize, "{case}");
        let level = |x: u32, y: u32, channel| f64::from(block_level(x / BLOCK, y / BLOCK, channel));
        for (index, found) in raster.image.components.iter().enumerate() {
            let expected = component(size, 8, false, |x, y| {
                let luma = level(x, y, 0);
                let value = match (channels, index) {
                    (1, _) => luma,
                    (_, 0) => luma + 1.402 * (level(x, y, 2) - 128.0),
                    (_, 2) => luma + 1.772 * (level(x, y, 1) - 128.0),
                    _ => {
                        let (blue, red) = (level(x, y, 1) - 128.0, level(x, y, 2) - 128.0);
                        luma - 0.344_136 * blue - 0.714_136 * red
                    }
                };
                value.round().clamp(0.0, 255.0) as i32
            });
            assert_eq!((found.width, found.height), size, "{case}");
            let pairs = found.data.iter().zip(&expected.data);
            let largest = pairs.map(|(a, b)| (a - b).abs()).max().unwrap();
            let allowed = if channels == 1 { 0 } else { 1 };
            assert!(
                largest <= allowed,
                "{case}: channel {index} is {largest} off"
            );
        }
        let decoded = through_codestream(&raster);
        assert!(decoded == raster.image, "{case}: through a codestream");
    }
}

const SHORT: u16 = 3;
const LONG: u16 = 4;

fn tiff(entries: &[(u16, u16, &[u32])], strip_byte_count: u32, pixels: &[u8]) -> Vec<u8> {
    let entry_count = entries.len() + 2;
    let values_at = 8 + 2 + entry_count * 12 + 4;
    let bytes = |kind: u16, values: &[u32]| -> Vec<u8> {
        let size = if kind == SHORT { 2 } else { 4 };
        let value = |v: &u32| v.to_le_bytes().into_iter().take(size);
        values.iter().flat_map(value).collect()
    };
    let long_values: usize = entries
        .iter()
        .map(|&(_, kind, values)| bytes(kind, values).len())
        .filter(|&length| length > 4)
        .sum();
    let pixels_at = [(values_at + long_values) as u32];
    let mut entries = entries.to_vec();
    let byte_count = [strip_byte_count];
    entries.extend([(273, LONG, &pixels_at[..]), (279, LONG, &byte_count)]);
    entries.sort_by_key(|entry| entry.0);
    let mut file = b"II*\0\x08\0\0\0".to_vec();
    file.extend((entry_count as u16).to_le_bytes());
    let mut values_after = Vec::new();
    for (tag, kind, values) in entries {
        file.extend(tag.to_le_bytes());
        file.extend(kind.to_le_bytes());
        file.extend((values.len() as u32).to_le_bytes());
        let mut field = bytes(kind, values);
        if field.len() > 4 {
            let at = (values_at + values_after.len()) as u32;
            values_after.extend(std::mem::replace(&mut field, at.to_le_bytes().to_vec()));
        }
        field.resize(4, 0);
        file.extend(field);
    }
    file.extend([0; 4]);
    file.extend(values_after);
    file.extend(pixels);
    file
}

fn read_tiff_both_ways(file: Vec<u8>) -> [Result<Vec<Vec<i32>>, excalibur::Error>; 2] {
    let whole = io::read("x.tif", &file, None)
        .map(|raster| raster.image.components.into_iter().map(|c| c.data));
    let by_rows = io::tiff::Rows::new(Source::from(file)).and_then(|rows| {
        let mut rows = rows.expect("a strip layout read by rows");
        let (count, height) = (rows.layout().len(), rows.layout()[0].height);
        let read = |index| {
            let mut plane = Vec::new();
            rows.read(index, height, &mut plane).map(|_| plane)
        };
        (0..count).map(read).collect()
    });
    [whole.map(Iterator::collect), by_rows]
}

#[test]
fn a_tiff_of_twenty_channels_has_every_sample() {
    const CHANNELS: u32 = 20;
    let (width, height) = (4, 2);
    let sample = |x: u32, y: u32, channel: u32| (channel * 13 + y * 4 + x * 3 + 7) % 256;
    let expected: Vec<Component> = (0..CHANNELS)
        .map(|channel| {
            component((width, height), 8, false, |x, y| {
                sample(x, y, channel) as i32
            })
        })
        .collect();
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            pixels.extend((0..CHANNELS).map(|channel| sample(x, y, channel) as u8));
        }
    }
    let entries: [(u16, u16, &[u32]); 9] = [
        (256, SHORT, &[width]),
        (257, SHORT, &[height]),
        (258, SHORT, &[8; CHANNELS as usize]),
        (259, SHORT, &[1]),
        (262, SHORT, &[1]),
        (277, SHORT, &[CHANNELS]),
        (278, SHORT, &[height]),
        (284, SHORT, &[1]),
        (338, SHORT, &[0; CHANNELS as usize - 1]),
    ];
    let file = tiff(&entries, pixels.len() as u32, &pixels);
    let raster = io::read("x.tif", &file, None).unwrap();
    assert_picture(&raster, &expected, "whole");
    let mut rows = io::tiff::Rows::new(Source::from(file)).unwrap().unwrap();
    assert_stripes(&mut rows, &expected, "by rows");
}

#[test]
fn a_tiff_strip_shorter_than_its_rows_is_refused() {
    let entries: [(u16, u16, &[u32]); 7] = [
        (256, SHORT, &[16]),
        (257, SHORT, &[16]),
        (258, SHORT, &[8]),
        (259, SHORT, &[1]),
        (262, SHORT, &[1]),
        (277, SHORT, &[1]),
        (278, SHORT, &[16]),
    ];
    let strip = 16 * 16;
    let whole = tiff(&entries, strip, &[0x80; 16 * 16]);
    for read in read_tiff_both_ways(whole) {
        assert_eq!(read.unwrap(), [vec![0x80; 16 * 16]]);
    }
    let mut accepted = Vec::new();
    for (case, stated, stored) in [
        ("half the rows stated and stored", strip / 2, strip / 2),
        ("half the rows stored", strip, strip / 2),
        ("one row less stated and stored", strip - 16, strip - 16),
    ] {
        let file = tiff(&entries, stated, &vec![0x80; stored as usize]);
        for (reader, read) in ["whole", "by rows"].iter().zip(read_tiff_both_ways(file)) {
            if let Ok(planes) = read {
                let last = planes[0].last().copied();
                accepted.push(format!("{case}, read {reader}: last sample {last:?}"));
            }
        }
    }
    assert!(accepted.is_empty(), "{}", accepted.join("\n"));
}

#[test]
fn a_tiff_row_of_4_gigabits_without_its_samples_is_refused() {
    // 2^28 samples of 16 bits are 2^32 bits, which is zero in 32-bit arithmetic
    let width = 1 << 28;
    for sample_format in [1, 2] {
        let entries: [(u16, u16, &[u32]); 9] = [
            (256, LONG, &[width]),
            (257, SHORT, &[1]),
            (258, SHORT, &[16]),
            (259, SHORT, &[1]),
            (262, SHORT, &[1]),
            (277, SHORT, &[1]),
            (278, SHORT, &[1]),
            (284, SHORT, &[1]),
            (339, SHORT, &[sample_format]),
        ];
        let file = tiff(&entries, 2 * width, &[0; 1024]);
        for read in read_tiff_both_ways(file) {
            assert!(read.is_err(), "sample format {sample_format}");
        }
    }
}

fn tiff_entry(file: &[u8], wanted: u16) -> Vec<u32> {
    let short = |at: usize| u16::from_le_bytes(file[at..at + 2].try_into().unwrap());
    let long = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
    let directory = long(4) as usize;
    let entries = (0..usize::from(short(directory))).map(|index| directory + 2 + index * 12);
    let entry = entries.into_iter().find(|&at| short(at) == wanted);
    let entry = entry.unwrap_or_else(|| panic!("no tag {wanted}"));
    let (kind, count) = (short(entry + 2), long(entry + 4) as usize);
    let size = if kind == SHORT { 2 } else { 4 };
    let at = match count * size {
        ..=4 => entry + 8,
        _ => long(entry + 8) as usize,
    };
    let value = |index: usize| match kind {
        SHORT => u32::from(short(at + index * size)),
        _ => long(at + index * size),
    };
    (0..count).map(value).collect()
}

#[test]
fn every_strip_of_a_written_tiff_has_the_rows_it_states() {
    let (width, height) = (3906, 2602);
    let image = Image {
        components: (0..3)
            .map(|channel| {
                component((width, height), 8, false, |x, y| {
                    ((x * 7 + y * 13 + channel * 29) % 256) as i32
                })
            })
            .collect(),
    };
    let stripe = |rows: Range<u32>| {
        let samples = (rows.start * width) as usize..(rows.end * width) as usize;
        let components = image.components.iter().map(|c| Component {
            height: rows.len() as u32,
            data: c.data[samples.clone()].to_vec(),
            ..*c
        });
        let image = Image {
            components: components.collect(),
        };
        Raster::new(image, 3, false, Samples::Int)
    };
    let out = std::io::Cursor::new(Vec::new());
    let first = stripe(0..ROWS_PER_READ);
    let mut writer = io::tiff::Writer::new(out, &first, height, false, false, false).unwrap();
    for top in (0..height).step_by(ROWS_PER_READ as usize) {
        let rows = top..(top + ROWS_PER_READ).min(height);
        writer.rows(&stripe(rows)).unwrap();
    }
    let file = writer.finish().unwrap().into_inner();
    let strip_rows = tiff_entry(&file, 278)[0];
    let byte_counts = tiff_entry(&file, 279);
    let offsets = tiff_entry(&file, 273);
    assert_eq!(tiff_entry(&file, 257), [height]);
    assert_eq!(byte_counts.len() as u32, height.div_ceil(strip_rows));
    assert_ne!(height % strip_rows, 0, "the last strip has all its rows");
    for (index, (&bytes, &offset)) in byte_counts.iter().zip(&offsets).enumerate() {
        let top = index as u32 * strip_rows;
        let rows = strip_rows.min(height - top);
        assert_eq!(bytes, rows * width * 3, "strip {index} of {rows} rows");
        let first_pixel = &file[offset as usize..][..3];
        let expected = [0, 1, 2].map(|c| ((top * 13 + c * 29) % 256) as u8);
        assert_eq!(first_pixel, expected, "strip {index}");
    }
    let read = io::read("x.tif", &file, None).unwrap();
    assert!(read.image == image, "samples read back");
}

fn grok_test_file(name: &str) -> Option<Vec<u8>> {
    let inputs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/input/nonregression");
    if !inputs.exists() {
        return None;
    }
    let path = inputs.join(name);
    Some(std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

fn rendered_raster(file: &[u8]) -> Raster {
    let document = Document::parse(file).unwrap();
    let rendered = document.render_native(file).unwrap();
    io::from_rendered(&document, file, rendered).unwrap()
}

#[test]
fn a_tiff_of_a_ycc_file_codes_back_to_the_same_tiff() {
    for name in [
        "issue142.j2k",
        "issue411-ycc420.jp2",
        "issue411-ycc444.jp2",
        "issue236-ESYCC-CDEF.jp2",
    ] {
        let Some(file) = grok_test_file(name) else {
            return;
        };
        let options = WriteOptions::default();
        let first = io::write("x.tif", &rendered_raster(&file), options).unwrap();
        let read = io::read("x.tif", &first, None).unwrap();
        let mut coding = Options::default();
        let image = io::prepare(&read, None, &mut coding).unwrap();
        let coded = encode::encode_jp2(&image, &coding).unwrap();
        let second = io::write("x.tif", &rendered_raster(&coded), options).unwrap();
        assert!(first == second, "{name}: the second TIFF is different");
    }
}

#[test]
fn rendered_channels_have_the_size_of_the_picture() {
    let (width, height) = (WIDTH, 29);
    let sample = |channel: u32, x: u32, y: u32| {
        ((x * 7 + y * 13 + (x * y) % 29 * 3 + channel * 61) & 0xFF) as i32
    };
    for (case, channels, chroma, space, colours) in [
        ("one component", 1, 1, Space::Grey, 1),
        ("two components", 2, 1, Space::Grey, 1),
        ("half-size chroma", 3, 2, Space::Srgb, 3),
    ] {
        let step = |channel: u32| if channel == 0 { 1 } else { chroma };
        let components = (0..channels).map(|channel| {
            let size = [width, height].map(|side| side.div_ceil(step(channel)));
            component(size.into(), 8, false, |x, y| sample(channel, x, y))
        });
        let image = Image {
            components: components.collect(),
        };
        let options = Options {
            levels: 2,
            mct: Some(false),
            subsampling: (0..channels).map(|c| [step(c) as u8; 2].into()).collect(),
            ..Options::default()
        };
        let bytes = encode::encode(&image, &options).unwrap();
        let document = Document::parse(&bytes).unwrap();
        let rendered = document.render_native(&bytes).unwrap();
        assert_eq!((rendered.width, rendered.height), (width, height), "{case}");
        assert_eq!(rendered.space, space, "{case}");
        assert_eq!(rendered.colour_channels, colours, "{case}");
        let planes: Vec<Component> = rendered
            .image
            .components
            .into_iter()
            .chain(rendered.extra)
            .collect();
        let expected: Vec<Component> = (0..channels)
            .map(|channel| {
                component((width, height), 8, false, |x, y| {
                    sample(channel, x / step(channel), y / step(channel))
                })
            })
            .collect();
        assert!(planes == expected, "{case}: samples");
    }
}

fn cell_means(component: &Component) -> [f64; 16] {
    let (width, height) = (component.width as usize, component.height as usize);
    let mut sums = [(0.0, 0.0); 16];
    for (index, &sample) in component.data.iter().enumerate() {
        let (x, y) = (index % width, index / width);
        let (sum, count) = &mut sums[y * 4 / height * 4 + x * 4 / width];
        *sum += f64::from(sample);
        *count += 1.0;
    }
    let highest = ((1u32 << component.precision) - 1) as f64;
    sums.map(|(sum, count)| sum / count / highest * 65535.0)
}

#[test]
fn cielab_files_render_as_srgb() {
    // the CIE formulas for a D65 white give the 16 bit file these means
    const MEANS: [[f64; 16]; 3] = [
        [
            13814.9, 19068.5, 19967.4, 11982.6, 24930.3, 40227.1, 33970.0, 17099.9, 21845.0,
            26174.5, 37335.5, 34293.3, 35987.1, 21062.9, 16719.3, 26813.5,
        ],
        [
            4411.3, 7562.3, 10929.8, 4855.0, 14628.8, 33495.9, 26887.6, 8928.9, 16459.8, 18220.5,
            27743.0, 24141.9, 32494.9, 11579.8, 8798.6, 17223.2,
        ],
        [
            32.3, 657.6, 5939.4, 783.5, 7434.3, 27390.1, 20748.5, 5654.3, 13757.4, 13847.8,
            19646.6, 18018.6, 29195.9, 6157.7, 6120.9, 9904.3,
        ],
    ];
    for (name, precision, tolerance) in [
        ("issue559-eci-090-CIELab.jp2", 16, 10.0),
        ("issue559-eci-091-CIELab.jp2", 8, 2.0 * 65535.0 / 255.0),
    ] {
        let Some(file) = grok_test_file(name) else {
            return;
        };
        let rendered = Document::parse(&file).unwrap().render(&file).unwrap();
        assert_eq!(rendered.space, Space::Srgb, "{name}");
        assert_eq!(rendered.image.components.len(), 3, "{name}");
        for (channel, component) in rendered.image.components.iter().enumerate() {
            assert_eq!(component.precision, precision, "{name}");
            for (found, expected) in cell_means(component).iter().zip(&MEANS[channel]) {
                assert!(
                    (found - expected).abs() <= tolerance,
                    "{name} channel {channel}: mean {found} for {expected}"
                );
            }
        }
    }
}

fn assert_ycc_rounds_to_nearest(precision: u8, width: u32, samples: &[[i32; 3]]) {
    let (highest, zero) = (((1i32 << precision) - 1) as f64, 1i32 << (precision - 1));
    let planes = [0, 1, 2].map(|channel| Component {
        width,
        height: samples.len() as u32 / width,
        precision,
        signed: false,
        data: samples.iter().map(|sample| sample[channel]).collect(),
    });
    let image = Image {
        components: planes.into(),
    };
    let options = Options {
        colour_space: Some(18),
        mct: Some(false),
        levels: 0,
        ..Options::default()
    };
    let file = encode::encode_jp2(&image, &options).unwrap();
    let rendered = Document::parse(&file).unwrap().render(&file).unwrap();
    let rgb = rendered.image.components;
    for (index, &[luma, blue, red]) in samples.iter().enumerate() {
        let [y, cb, cr] = [luma, blue - zero, red - zero].map(f64::from);
        let r = y + 1.402 * cr;
        let b = y + 1.772 * cb;
        let g = (y - 0.299 * r - 0.114 * b) / 0.587;
        for (channel, exact) in [r, g, b].into_iter().enumerate() {
            let found = f64::from(rgb[channel].data[index]);
            let difference = (found - exact.clamp(0.0, highest)).abs();
            // an exact half may round either way
            assert!(
                difference <= 0.5 + 1e-6,
                "{precision} bit ({luma},{blue},{red}) channel {channel}: {found} for {exact}"
            );
        }
    }
}

#[test]
fn every_8_bit_ycc_colour_rounds_to_the_nearest_rgb() {
    let lumas: Vec<i32> = (0..256).collect();
    lumas.par_chunks(16).for_each(|lumas| {
        let chroma = (0..256).flat_map(|blue| (0..256).map(move |red| (blue, red)));
        let samples: Vec<[i32; 3]> = lumas
            .iter()
            .flat_map(|&luma| chroma.clone().map(move |(blue, red)| [luma, blue, red]))
            .collect();
        assert_ycc_rounds_to_nearest(8, 256, &samples);
    });
}

#[test]
fn deep_ycc_colours_round_to_the_nearest_rgb() {
    const ODD_WIDTH: usize = 253;
    for (precision, step) in [(12, 37), (16, 601)] {
        let highest = (1i32 << precision) - 1;
        let half = highest / 2;
        let spread: Vec<i32> = (0..=highest).step_by(step).collect();
        let extremes = vec![0, 1, half, half + 1, highest - 1, highest];
        let mut samples = Vec::new();
        for levels in [spread, extremes] {
            for &luma in &levels {
                for &blue in &levels {
                    samples.extend(levels.iter().map(|&red| [luma, blue, red]));
                }
            }
        }
        samples.resize(samples.len().next_multiple_of(ODD_WIDTH), [half; 3]);
        assert_ycc_rounds_to_nearest(precision, ODD_WIDTH as u32, &samples);
    }
}

fn small_grey() -> Raster {
    let grey = component((16, 16), 8, false, |x, y| (y * 16 + x) as i32);
    let image = Image {
        components: vec![grey],
    };
    Raster::new(image, 1, false, Samples::Int)
}

fn ground_scale() -> Vec<Tag> {
    let scale = [30.0f64, 30.0, 0.0];
    vec![Tag {
        tag: 33550,
        kind: 12,
        count: 3,
        data: scale.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }]
}

fn described_grey() -> Raster {
    let mut raster = small_grey();
    raster.geo = ground_scale();
    raster.meta = Metadata {
        xmp: Some(b"<x:xmpmeta>first xmp</x:xmpmeta>".to_vec()),
        exif: Some(b"II*\0\x08\0\0\0\0\0\0\0\0\0".to_vec()),
        iptc: Some(vec![0x1C, 2, 5, 0, 3, b'a', b'b', b'c']),
        xml: vec!["<test>source_xml_box</test>".into()],
        associations: vec![jp2::gml_box("<gml>42</gml>", &[])],
        ..Metadata::default()
    };
    raster
}

fn jp2_with(raster: &Raster, more_boxes: &[u8]) -> Vec<u8> {
    let mut options = Options::default();
    let image = io::prepare(raster, None, &mut options).unwrap();
    options.boxes.extend(more_boxes);
    encode::encode_jp2(&image, &options).unwrap()
}

fn assert_described(file: &[u8], expected: &Raster, case: &str) {
    let found = rendered_raster(file);
    assert_eq!(found.meta, expected.meta, "{case}");
    assert_eq!(found.geo, expected.geo, "{case}");
    assert!(found == *expected, "{case}: picture");
}

fn parsed(file: &[u8]) -> jp2::Jp2 {
    Document::parse(file).unwrap().jp2.unwrap()
}

fn rights_box(rights: &[u8]) -> Vec<u8> {
    [jp2::box_header(b"jp2i", rights.len()), rights.to_vec()].concat()
}

#[test]
fn every_kind_of_metadata_survives_beside_the_others() {
    let raster = described_grey();
    let rights = b"<IPR>combined test</IPR>";
    let file = jp2_with(&raster, &rights_box(rights));
    let document = Document::parse_strict(&file).unwrap();
    let metadata = document.jp2.unwrap().metadata;
    let found = metadata.iter().find_map(|item| match item {
        Meta::IntellectualProperty(body) => Some(&file[body.clone()]),
        _ => None,
    });
    assert_eq!(found, Some(&rights[..]));
    assert_described(&file, &raster, "all kinds");
}

#[test]
fn only_the_chosen_metadata_is_written() {
    let all = described_grey();
    for (has_exif, has_iptc, has_xmp) in [
        (true, true, true),
        (true, false, false),
        (false, true, true),
        (false, false, false),
    ] {
        let mut chosen = all.clone();
        chosen.meta.exif = chosen.meta.exif.filter(|_| has_exif);
        chosen.meta.iptc = chosen.meta.iptc.filter(|_| has_iptc);
        chosen.meta.xmp = chosen.meta.xmp.filter(|_| has_xmp);
        let file = jp2_with(&chosen, &[]);
        let case = format!("exif {has_exif}, iptc {has_iptc}, xmp {has_xmp}");
        assert_described(&file, &chosen, &case);
        let uuids = parsed(&file).metadata;
        let uuids = uuids.iter().filter(|m| matches!(m, Meta::Uuid { .. }));
        let expected = 1 + [has_exif, has_iptc, has_xmp]
            .map(usize::from)
            .iter()
            .sum::<usize>();
        assert_eq!(uuids.count(), expected, "{case}: UUID boxes");
    }
}

#[test]
fn a_plain_file_has_no_metadata() {
    let file = jp2_with(&small_grey(), &[]);
    assert_eq!(parsed(&file).metadata, []);
    assert_eq!(rendered_raster(&file).meta, Metadata::default());
}

#[test]
fn xml_boxes_are_outside_the_header_box() {
    let file = parsed(&jp2_with(&described_grey(), &[]));
    let kinds: Vec<String> = file.boxes.iter().map(|b| b.kind_str()).collect();
    let place = |kind: &str| kinds.iter().position(|k| k == kind).expect(kind);
    assert!(
        place("jp2h") < place("xml ") && place("xml ") < place("jp2c"),
        "{kinds:?}"
    );
    let header = &file.boxes[place("jp2h")];
    assert!(header.find(b"xml ").is_none(), "{:?}", header.children);
}

#[test]
fn the_image_header_flags_a_rights_box() {
    let raster = small_grey();
    for (boxes, expected) in [(Vec::new(), false), (rights_box(b"<IPR>test</IPR>"), true)] {
        let file = jp2_with(&raster, &boxes);
        let header = parsed(&file).header.unwrap();
        assert_eq!(
            header.ipr,
            expected,
            "IPR flag of a file with {} bytes of jp2i box",
            boxes.len()
        );
    }
}

#[test]
fn both_resolutions_survive() {
    let resolution = Resolution::from_per_metre(3000.0, 3000.0);
    let options = Options {
        resolution: Some(resolution),
        display: Some(resolution),
        ..Options::default()
    };
    let file = encode::encode_jp2(&small_grey().image, &options).unwrap();
    let layer = &parsed(&file).layers[0];
    for (kind, found) in [("capture", layer.capture), ("display", layer.display)] {
        let (horizontal, vertical) = found.expect(kind).per_metre();
        assert!(
            (horizontal - 3000.0).abs() < 1.0 && (vertical - 3000.0).abs() < 1.0,
            "{kind}: {horizontal} by {vertical}"
        );
    }
}

fn coded_bytes(file: &[u8]) -> &[u8] {
    match &parsed(file).codestreams[..] {
        [Stream::Box(range)] => &file[range.clone()],
        streams => panic!("{streams:?}"),
    }
}

fn place_of_uuid(file: &[u8], wanted: [u8; 16]) -> usize {
    let is_wanted = |item: &Meta| matches!(item, Meta::Uuid { id, .. } if *id == wanted);
    parsed(file).metadata.iter().position(is_wanted).unwrap()
}

#[test]
fn edited_metadata_leaves_the_codestream_and_the_other_boxes() {
    let source = described_grey();
    let file = jp2_with(&source, &[]);
    let xmp = b"<x:xmpmeta>second xmp</x:xmpmeta>".to_vec();
    let xmp_body = [&io::XMP_UUID[..], &xmp].concat();
    let xmp_box = [jp2::box_header(b"uuid", xmp_body.len()), xmp_body].concat();
    let edits = [
        MetaEdit::Replace(place_of_uuid(&file, io::XMP_UUID), xmp_box),
        MetaEdit::Remove(place_of_uuid(&file, io::GEOJP2_UUID)),
        MetaEdit::Add(jp2::xml_box("<test>added</test>")),
    ];
    let edited = jp2::edit_metadata(&file, &edits).unwrap();
    assert!(coded_bytes(&edited) == coded_bytes(&file), "codestream");
    let mut expected = source;
    expected.geo.clear();
    expected.meta.xmp = Some(xmp);
    expected.meta.xml.push("<test>added</test>".into());
    assert_described(&edited, &expected, "edited");
}

#[test]
fn a_codestream_taken_out_of_its_file_decodes_the_same() {
    let raster = described_grey();
    let file = jp2_with(&raster, &[]);
    let codestream = coded_bytes(&file);
    assert!(jp2::is_jp2(&file) && !jp2::is_jp2(codestream));
    let document = Document::parse_strict(codestream).unwrap();
    assert_eq!(document.jp2, None);
    assert_eq!(document.decode(codestream).unwrap(), raster.image);
}

#[test]
fn each_marker_option_writes_only_its_markers() {
    const SOP_STYLE: u8 = 2;
    const EPH_STYLE: u8 = 4;
    let image = small_grey().image;
    let plain = Options::default();
    let every = Options {
        tlm: true,
        plt: true,
        sop: true,
        eph: true,
        progression: Progression::Rlcp,
        ..plain.clone()
    };
    let cases = [
        ("none", plain.clone()),
        (
            "TLM",
            Options {
                tlm: true,
                ..plain.clone()
            },
        ),
        (
            "TLM and PLT",
            Options {
                tlm: true,
                plt: true,
                ..plain.clone()
            },
        ),
        (
            "SOP",
            Options {
                sop: true,
                ..plain.clone()
            },
        ),
        (
            "EPH",
            Options {
                eph: true,
                ..plain.clone()
            },
        ),
        (
            "RLCP",
            Options {
                progression: Progression::Rlcp,
                ..plain
            },
        ),
        ("every one", every),
    ];
    for (case, options) in cases {
        let bytes = encode::encode(&image, &options).unwrap();
        let codestream = Codestream::parse_strict(&bytes).unwrap();
        let style = codestream.main.cod.as_ref().unwrap();
        assert_eq!(style.progression, options.progression, "{case}");
        assert_eq!(style.style & SOP_STYLE != 0, options.sop, "{case}");
        assert_eq!(style.style & EPH_STYLE != 0, options.eph, "{case}");
        let [part] = &codestream.tile_parts[..] else {
            panic!("{case}: {} tile-parts", codestream.tile_parts.len());
        };
        assert_eq!(!part.plt.is_empty(), options.plt, "{case}: PLT");
        let packets = &bytes[part.data.clone()];
        let count = |marker: &[u8]| {
            packets
                .windows(marker.len())
                .filter(|w| w == &marker)
                .count()
        };
        let packet_count = usize::from(options.levels) + 1;
        let expected = |is_written: bool| if is_written { packet_count } else { 0 };
        assert_eq!(count(&[0xFF, 0x91, 0, 4]), expected(options.sop), "{case}");
        assert_eq!(count(&[0xFF, 0x92]), expected(options.eph), "{case}");
        let lengths: Vec<u32> = codestream
            .tlm
            .iter()
            .flat_map(|(_, entries)| entries.iter().map(|entry| entry.length))
            .collect();
        let part_length = &bytes[part.offset + 6..part.offset + 10];
        let part_length = u32::from_be_bytes(part_length.try_into().unwrap());
        let expected = if options.tlm {
            vec![part_length]
        } else {
            Vec::new()
        };
        assert_eq!(lengths, expected, "{case}: TLM lengths");
        assert!(decode(&bytes) == image, "{case}: samples");
    }
}
