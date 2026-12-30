use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use excalibur::api::{Region, View};
use excalibur::codestream::BlockStyle;
use excalibur::decode::geom::Orientation;
use excalibur::decode::t1::decode_block;
use excalibur::decode::t2::{CodeBlock, Segment, read_tile};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Layer, Options, TilePartSplit};
use excalibur::{Codestream, Document, Error, Threads, io, with_threads};
use rayon::prelude::*;

type Sample = fn(u32, u32, u32) -> i32;

fn picture(width: u32, height: u32, components: u32, sample: Sample) -> Image {
    let component = |c| Component {
        width,
        height,
        precision: 8,
        signed: false,
        data: (0..height)
            .flat_map(|y| (0..width).map(move |x| sample(x, y, c)))
            .collect(),
    };
    Image {
        components: (0..components).map(component).collect(),
    }
}

fn noise(x: u32, y: u32, _: u32) -> i32 {
    let mut mixed = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663);
    mixed ^= mixed >> 13;
    mixed = mixed.wrapping_mul(1_274_126_177);
    mixed ^= mixed >> 16;
    (mixed & 255) as i32
}

fn slopes(x: u32, y: u32, _: u32) -> i32 {
    ((x * 7 + y * 13) & 255) as i32
}

fn rough_slopes(x: u32, y: u32, c: u32) -> i32 {
    ((x * 7 + y * 13 + c * 53 + ((x ^ y) & 31) * 3) & 255) as i32
}

fn curves(x: u32, y: u32, c: u32) -> i32 {
    ((x * 7 + y * 13 + c * 29 + ((x * y) >> 5)) & 255) as i32
}

fn square_tiles(side: u32) -> Options {
    Options {
        tile_size: Some((side, side)),
        ..Options::default()
    }
}

fn encoded(image: &Image, options: &Options) -> Vec<u8> {
    encode::encode(image, options).unwrap()
}

fn region(x: u32, y: u32, width: u32, height: u32) -> View {
    View {
        region: Some(Region {
            x,
            y,
            width,
            height,
        }),
        ..View::default()
    }
}

fn crop(
    image: &Image,
    Region {
        x,
        y,
        width,
        height,
    }: Region,
) -> Image {
    let cut = |c: &Component| {
        let rows = c.data.chunks_exact(c.width as usize);
        let rows = rows.skip(y as usize).take(height as usize);
        Component {
            width,
            height,
            precision: c.precision,
            signed: c.signed,
            data: rows
                .flat_map(|row| &row[x as usize..(x + width) as usize])
                .copied()
                .collect(),
        }
    };
    Image {
        components: image.components.iter().map(cut).collect(),
    }
}

fn conformance_inputs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/input")
}

fn grok_file(name: &str) -> Option<Vec<u8>> {
    let folder = conformance_inputs().join("nonregression");
    folder.exists().then(|| {
        let file = std::fs::read(folder.join(name));
        file.unwrap_or_else(|e| panic!("{name}: {e}, run scripts/fetch-conformance.sh"))
    })
}

fn fixture(name: &str) -> Vec<u8> {
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    std::fs::read(folder.join(name)).unwrap()
}

fn mapped(name: &str, bytes: &[u8]) -> io::Source {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("grok_streams");
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(name);
    std::fs::write(&path, bytes).unwrap();
    io::Source::open(&path).unwrap()
}

const TIME_LIMIT: Duration = Duration::from_secs(60);

fn within_time_limit<R: Send + 'static>(what: &str, run: impl FnOnce() -> R + Send + 'static) -> R {
    let (finished, result) = mpsc::channel();
    std::thread::spawn(move || finished.send(run()));
    match result.recv_timeout(TIME_LIMIT) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: not done in {TIME_LIMIT:?}"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: panicked"),
    }
}

#[test]
fn tiles_cut_short_decode_to_the_same_samples_every_time() {
    let Some(file) = grok_file("multi_tile_truncated_rgb.jp2") else {
        return;
    };
    let view = View {
        reduce: 3,
        ..View::default()
    };
    let decode = || Document::parse(&file)?.decode_view(&file, &view);
    let first = decode().unwrap();
    for run in 1..24 {
        assert!(decode().as_ref() == Ok(&first), "run {run} differs");
    }
}

#[test]
fn a_termall_pass_of_no_bytes_decodes_as_in_grok_and_kakadu() {
    let file = fixture("termall_zero_length_segment.j2k");
    let image = Document::parse(&file).unwrap().decode(&file).unwrap();
    let expected = [
        [55, 98, 159],
        [50, 89, 95],
        [45, 109, 46],
        [160, 81, 50],
        [157, 111, 125],
    ];
    assert_eq!(image.components[0].data, expected.concat());
}

fn in_stripes(doc: &Document, file: &[u8], view: &View) -> excalibur::Result<Image> {
    let mut whole: Option<Image> = None;
    doc.decode_view_stripes(file, view, &mut |stripe| {
        match &mut whole {
            None => whole = Some(stripe.clone()),
            Some(whole) => {
                for (all, rows) in whole.components.iter_mut().zip(&stripe.components) {
                    all.height += rows.height;
                    all.data.extend_from_slice(&rows.data);
                }
            }
        }
        Ok(())
    })?;
    whole.ok_or_else(|| Error::Io {
        detail: "no stripes".into(),
    })
}

fn steps_of_a_generator(width: u32, height: u32) -> Image {
    let mut state = 1u32;
    let mut image = picture(width, height, 1, |_, _, _| 0);
    for sample in &mut image.components[0].data {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *sample = (state >> 24) as i32;
    }
    image
}

#[test]
fn stripes_of_every_layout_are_the_rows_of_the_source() {
    let with_tlm = |side| Options {
        tlm: true,
        ..square_tiles(side)
    };
    let two_tile_rows = Options {
        tile_size: Some((512, 2048)),
        ..Options::default()
    };
    let small_blocks_in_tile_parts = Options {
        block: (4, 4),
        tile_parts: Some(TilePartSplit::Resolution),
        ..square_tiles(128)
    };
    let small = picture(512, 512, 1, slopes);
    let large = picture(2048, 2048, 1, noise);
    let parts = picture(600, 600, 1, noise);
    let cases = [
        ("tiles of 32", small.clone(), square_tiles(32)),
        ("tiles of 32 with TLM", small, with_tlm(32)),
        ("tiles of 512", large.clone(), square_tiles(512)),
        ("tiles of 512 with TLM", large.clone(), with_tlm(512)),
        ("one large tile", large, Options::default()),
        ("tile-parts", parts, small_blocks_in_tile_parts),
        (
            "two tile rows",
            steps_of_a_generator(512, 4096),
            two_tile_rows,
        ),
    ];
    cases.into_par_iter().for_each(|(what, source, options)| {
        let file = mapped(&format!("{what}.j2k"), &encoded(&source, &options));
        let decoded = within_time_limit(what, move || {
            let doc = Document::parse(&file).unwrap();
            with_threads(Threads::Count(4), || {
                in_stripes(&doc, &file, &View::default())
            })
        });
        assert!(decoded.unwrap() == source, "{what}");
    });
}

#[test]
fn a_tile_with_a_late_tile_part_is_in_its_stripes() {
    let Ok(file) = std::fs::read(conformance_inputs().join("conformance/p0_07.j2k")) else {
        return;
    };
    let (whole, stripes) = within_time_limit("p0_07", move || {
        let doc = Document::parse(&file).unwrap();
        let parts = &doc.codestream.tile_parts;
        assert_eq!(
            parts.last().unwrap().tile,
            0,
            "tile 0 has the last tile-part"
        );
        let stripes = in_stripes(&doc, &file, &View::default());
        (doc.decode(&file), stripes)
    });
    assert!(
        whole.unwrap() == stripes.unwrap(),
        "stripes differ from the whole decode"
    );
}

#[test]
fn a_sink_that_fails_ends_the_decode() {
    let source = picture(512, 512, 1, slopes);
    let with_tlm = Options {
        tlm: true,
        ..square_tiles(32)
    };
    for (what, options) in [
        ("tiles", square_tiles(32)),
        ("tiles with TLM", with_tlm),
        ("one tile", Options::default()),
    ] {
        let file = encoded(&source, &options);
        let (stripes, ended) = within_time_limit(what, move || {
            let doc = Document::parse(&file).unwrap();
            let mut stripes = 0;
            let ended = with_threads(Threads::Count(4), || {
                doc.decode_view_stripes(&file, &View::default(), &mut |_| {
                    stripes += 1;
                    Err(Error::Rewind)
                })
            });
            (stripes, ended)
        });
        assert_eq!(stripes, 1, "{what}: stripes after a failure");
        assert_eq!(ended, Err(Error::Rewind), "{what}");
    }
}

#[test]
fn a_region_of_one_large_tile_is_the_crop_of_the_source() {
    let source = picture(2048, 2048, 1, noise);
    let bytes = encoded(&source, &Options::default());
    let file = mapped("region of one large tile.j2k", &bytes);
    let view = region(1000, 1000, 256, 256);
    let mut doc = Document::parse_main_header(&file).unwrap();
    doc.walk_view(&file, &view).unwrap();
    let decoded = doc.decode_view(&file, &view).unwrap();
    assert!(decoded == crop(&source, view.region.unwrap()));
}

#[test]
fn a_file_at_an_offset_of_a_mapped_file_decodes() {
    let source = picture(300, 200, 3, rough_slopes);
    let jp2 = encode::encode_jp2(&source, &square_tiles(64)).unwrap();
    let signature = &jp2[..12];
    for offset in [1, 4096, 5000, (1 << 20) + 7] {
        let padding = vec![0xa5; offset];
        let file = mapped(&format!("{offset}.bin"), &[&padding, &jp2[..]].concat());
        let embedded = &file[offset..];
        let doc = Document::parse(embedded).unwrap();
        assert!(doc.decode(embedded).unwrap() == source, "offset {offset}");
        let view = region(100, 50, 120, 90);
        let mut walked = Document::parse_main_header(embedded).unwrap();
        walked.walk_view(embedded, &view).unwrap();
        let decoded = walked.decode_view(embedded, &view).unwrap();
        let expected = crop(&source, view.region.unwrap());
        assert!(decoded == expected, "a region at offset {offset}");

        let cut = mapped(
            &format!("{offset}-cut.bin"),
            &[&padding, signature].concat(),
        );
        assert!(Document::parse(&cut[offset..]).is_err(), "offset {offset}");
    }
}

fn decode_tile_by_tile(file: &[u8]) -> excalibur::Result<Vec<Image>> {
    let doc = Document::parse(file)?;
    let decode = |tile| {
        let view = View {
            region: Some(doc.tile_region(tile)?),
            ..View::default()
        };
        doc.decode_view(file, &view)
    };
    (0..doc.codestream.siz.tile_count() as u32)
        .map(decode)
        .collect()
}

#[test]
fn decodes_at_the_same_time_match_the_source() {
    let source = picture(256, 256, 1, slopes);
    let tiles: Vec<Image> = (0..16)
        .map(|t| {
            let (x, y) = (t % 4 * 64, t / 4 * 64);
            crop(&source, region(x, y, 64, 64).region.unwrap())
        })
        .collect();
    for tlm in [true, false] {
        let options = Options {
            tlm,
            levels: 2,
            ..square_tiles(64)
        };
        let file = encoded(&source, &options);
        let cut = &file[..file.len() / 2];
        let decode_cut = || Document::parse(cut).and_then(|doc| doc.decode(cut));
        let cut_alone = decode_cut();
        assert!(cut_alone.is_ok(), "{cut_alone:?}");
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..3 {
                        let doc = Document::parse(&file).unwrap();
                        let whole = doc.decode(&file).unwrap();
                        assert!(whole == source, "whole picture, TLM {tlm}");
                        let stripes = in_stripes(&doc, &file, &View::default()).unwrap();
                        assert!(stripes == source, "stripes, TLM {tlm}");
                        let by_tile = decode_tile_by_tile(&file).unwrap();
                        assert!(by_tile == tiles, "tile by tile, TLM {tlm}");
                        assert!(decode_cut() == cut_alone, "a cut file, TLM {tlm}");
                    }
                });
            }
        });
    }
}

#[test]
fn rows_of_many_tile_columns_stay_in_place() {
    let source = picture(1280, 128, 3, rough_slopes);
    let options = Options {
        tile_size: Some((14, 15)),
        ..Options::default()
    };
    let file = encoded(&source, &options);
    for run in 0..8 {
        let decoded = Document::parse(&file).unwrap().decode(&file).unwrap();
        for (c, (got, expected)) in decoded
            .components
            .iter()
            .zip(&source.components)
            .enumerate()
        {
            let rows = got.data.chunks(1280).zip(expected.data.chunks(1280));
            let wrong = rows.into_iter().position(|(a, b)| a != b);
            assert_eq!(wrong, None, "first wrong row of component {c}, run {run}");
        }
    }
}

struct Window {
    x: (f64, f64),
    y: (f64, f64),
}

impl Window {
    fn view(&self, width: u32, height: u32, reduce: u32) -> View {
        let span = |(from, to): (f64, f64), side: u32| {
            let start = (f64::from(side) * from).floor() as u32;
            (start, (f64::from(side) * to).ceil() as u32 - start)
        };
        let ((x, width), (y, height)) = (span(self.x, width), span(self.y, height));
        View {
            reduce,
            ..region(x, y, width, height)
        }
    }
}

const WINDOWS: [Window; 6] = [
    Window {
        x: (0.0, 0.25),
        y: (0.0, 0.25),
    },
    Window {
        x: (0.75, 1.0),
        y: (0.75, 1.0),
    },
    Window {
        x: (0.0, 0.25),
        y: (0.0, 0.25),
    },
    Window {
        x: (0.3, 0.7),
        y: (0.2, 0.6),
    },
    Window {
        x: (0.0, 1.0),
        y: (0.0, 1.0),
    },
    Window {
        x: (0.0, 1.0),
        y: (0.0, 1.0),
    },
];

#[test]
fn a_document_used_for_other_windows_decodes_like_a_new_one() {
    let source = picture(61, 69, 3, rough_slopes);
    let tiled = encoded(&source, &square_tiles(32));
    let split = Options {
        tile_parts: Some(TilePartSplit::Resolution),
        ..square_tiles(32)
    };
    let one_tile = picture(129, 97, 3, |x, y, c| {
        ((x * 7 + y * 13 + c * 41) & 255) as i32
    });
    let ppt = std::fs::read(conformance_inputs().join("conformance/p1_02.j2k")).ok();
    let streams = [
        ("tiles", Some(tiled.clone())),
        ("a cut file", Some(tiled[..tiled.len() * 2 / 5].to_vec())),
        ("tile-parts", Some(encoded(&source, &split))),
        ("one tile", Some(encoded(&one_tile, &Options::default()))),
        ("packed headers", ppt),
        ("a missing tile", grok_file("issue395.jp2")),
        (
            "a corrupt tile-part header",
            grok_file("2236.pdf.SIGSEGV.398.1376.jp2"),
        ),
    ];
    for (what, file) in streams {
        let Some(file) = file else {
            continue;
        };
        let new_document = || Document::parse_main_header(&file).unwrap();
        for reduce in [0, 1] {
            let mut used = new_document();
            let info = used.info();
            for (step, window) in WINDOWS.iter().enumerate() {
                let view = window.view(info.width, info.height, reduce);
                let decode = |doc: &mut Document| {
                    doc.walk_view(&file, &view)?;
                    let whole = doc.decode_view(&file, &view)?;
                    assert!(in_stripes(doc, &file, &view)? == whole, "{what} {view:?}");
                    Ok::<Image, Error>(whole)
                };
                let (again, new) = (decode(&mut used), decode(&mut new_document()));
                assert!(new.is_ok(), "{what} reduce {reduce} step {step}: {new:?}");
                assert!(again == new, "{what} reduce {reduce} step {step}");
            }
        }
    }
}

#[test]
fn more_layers_of_one_tile_are_the_crop_of_the_finer_picture() {
    let source = picture(61, 69, 3, rough_slopes);
    let options = Options {
        layers: [40.0, 31.0, 22.0, 13.0].map(Layer::Ratio).to_vec(),
        ..square_tiles(32)
    };
    let file = encoded(&source, &options);
    let doc = Document::parse(&file).unwrap();
    let with_layers = |layers, region| {
        let view = View {
            layers: Some(layers),
            region,
            ..View::default()
        };
        doc.decode_view(&file, &view).unwrap()
    };
    let tile = doc.tile_region(0).unwrap();
    let (coarse, fine) = (with_layers(1, None), with_layers(4, None));
    let refined = with_layers(4, Some(tile));
    assert!(refined == crop(&fine, tile), "tile 0 with 4 layers");
    assert!(
        refined != crop(&coarse, tile),
        "layers 2 to 4 change nothing"
    );
    assert!(with_layers(1, None) == coarse, "tile 0 changed other tiles");
}

fn main_header_segment(file: &[u8], marker: u16) -> std::ops::Range<usize> {
    let mut at = 2;
    loop {
        let length = u16::from_be_bytes([file[at + 2], file[at + 3]]) as usize;
        let segment = at..at + 2 + length;
        if u16::from_be_bytes([file[at], file[at + 1]]) == marker {
            return segment;
        }
        at = segment.end;
    }
}

#[test]
fn an_ht_band_of_33_bit_planes_decodes_at_its_own_scale() {
    let source = picture(64, 64, 1, |x, y, _| ((x * 3 + y * 5) & 7) as i32 + 124);
    let options = Options {
        reversible: false,
        step: Some(1.0 / 4096.0),
        modes: BlockStyle(0x40),
        ..Options::default()
    };
    let mut file = encoded(&source, &options);
    let qcd = main_header_segment(&file, 0xff5c);
    let (guard_bits, exponent) = (7, 27);
    let style = &mut file[qcd.start + 4];
    assert_eq!(*style, 2 << 5 | 2, "2 guard bits and a step size per band");
    *style = guard_bits << 5 | 2;
    let (steps, _) = file[qcd.start + 5..qcd.end].as_chunks_mut::<2>();
    for step in steps {
        step[0] = exponent << 3 | step[0] & 7;
    }
    let decoded = Document::parse(&file).unwrap().decode(&file).unwrap();
    let expected = source.components[0]
        .data
        .iter()
        .map(|v| (v - 128) * 32 + 128);
    let pairs = decoded.components[0].data.iter().zip(expected);
    let largest = pairs.map(|(got, expected)| (got - expected).abs()).max();
    assert!(largest <= Some(4), "off by {largest:?}");
}

const COMMENT: [u8; 6] = [0xff, 0x64, 0x00, 0x04, 0x00, 0x01];
const PACKED_HEADERS: [u8; 6] = [0xff, 0x60, 0x00, 0x04, 0x00, 0x00];

#[test]
fn a_segment_between_tile_parts_costs_no_samples() {
    let source = picture(512, 512, 1, rough_slopes);
    let options = Options {
        tile_parts: Some(TilePartSplit::Resolution),
        ..square_tiles(64)
    };
    let file = encoded(&source, &options);
    let parts = Codestream::parse(&file).unwrap().tile_parts;
    let split = parts.iter().find(|p| (p.tile, p.part) == (40, 2)).unwrap();
    let split = split.data.end;
    for (what, segment) in [("COM", COMMENT), ("PPM", PACKED_HEADERS)] {
        let mut damaged = file.clone();
        damaged.splice(split..split, segment);
        for run in 0..20 {
            let doc = Document::parse(&damaged).unwrap();
            let decoded = with_threads(Threads::Count(8), || doc.decode(&damaged)).unwrap();
            assert!(decoded == source, "{what}, run {run}");
        }
        let below = region(0, 384, 512, 128);
        let mut walked = Document::parse_main_header(&damaged).unwrap();
        walked.walk_view(&damaged, &below).unwrap();
        let decoded = walked.decode_view(&damaged, &below).unwrap();
        let expected = crop(&source, below.region.unwrap());
        assert!(decoded == expected, "{what}, the region below");
    }

    let cut = &file[..split];
    let doc = Document::parse(cut).unwrap();
    let decoded = in_stripes(&doc, cut, &View::default()).unwrap();
    for tile in (0..64).filter(|&tile| tile != 40) {
        let area = doc.tile_region(tile).unwrap();
        let got = crop(&decoded, area);
        if tile < 40 {
            assert!(got == crop(&source, area), "tile {tile} before the cut");
        } else {
            assert!(
                got.components[0].data.iter().all(|&v| v == 0),
                "tile {tile}"
            );
        }
    }
}

#[test]
fn a_last_tile_part_with_no_length_runs_to_the_end() {
    let check = |what: &str, file: Vec<u8>| {
        let parts = Codestream::parse(&file).unwrap().tile_parts;
        let last = parts.last().unwrap().offset;
        let end = file.windows(2).rposition(|w| w == [0xff, 0xd9]).unwrap();
        let mut stated = file.clone();
        stated[last + 6..last + 10].copy_from_slice(&((end - last) as u32).to_be_bytes());
        let mut unstated = file;
        unstated[last + 6..last + 10].fill(0);
        let decode = |file: &[u8]| Document::parse(file).unwrap().decode(file).unwrap();
        let decoded = decode(&unstated);
        assert!(decoded == decode(&stated), "{what}");
        decoded
    };
    let source = picture(256, 256, 1, slopes);
    for options in [Options::default(), square_tiles(64)] {
        let decoded = check("a new file", encoded(&source, &options));
        assert!(decoded == source, "{:?}", options.tile_size);
    }
    let files = [
        "Cannotreaddatawithnosizeknown.j2k",
        "illegalcolortransform.j2k",
        "MarkerIsNotCompliant.j2k",
        "123.j2c",
        "bug.j2c",
    ];
    files.into_par_iter().for_each(|name| {
        if let Some(file) = grok_file(name) {
            check(name, file);
        }
    });
}

#[test]
fn wrong_packet_lengths_in_the_main_header_cost_no_samples() {
    let source = picture(64, 64, 1, noise);
    let file = encoded(&source, &Options::default());
    let first_part = Codestream::parse(&file).unwrap().tile_parts[0].offset;
    for body_length in [2usize, 4096] {
        let mut segment = vec![0xff, 0x57];
        segment.extend((body_length as u16 + 2).to_be_bytes());
        segment.push(0);
        let mut left = body_length - 1;
        while left > 0 {
            let lengths = (left - 1).min(255);
            segment.push(lengths as u8);
            segment.extend(vec![1; lengths]);
            left -= lengths + 1;
        }
        let mut damaged = file.clone();
        damaged.splice(first_part..first_part, segment);
        let doc = Document::parse(&damaged).unwrap();
        assert_eq!(doc.codestream.plm.len(), 1);
        let decoded = doc.decode(&damaged).unwrap();
        assert!(decoded == source, "a PLM body of {body_length} bytes");
        let view = region(10, 20, 30, 25);
        let decoded = doc.decode_view(&damaged, &view).unwrap();
        let expected = crop(&source, view.region.unwrap());
        assert!(
            decoded == expected,
            "a region, PLM body of {body_length} bytes"
        );
    }
}

#[test]
fn a_tile_part_count_two_too_low_is_reported_on_every_decode() {
    let source = picture(512, 512, 3, rough_slopes);
    let options = Options {
        tile_parts: Some(TilePartSplit::Resolution),
        interleave: true,
        ..square_tiles(32)
    };
    let mut file = encoded(&source, &options);
    for part in Codestream::parse(&file).unwrap().tile_parts {
        assert!(part.parts >= 3, "{} tile-parts", part.parts);
        file[part.offset + 11] = part.parts - 2;
    }
    assert!(Document::parse_strict(&file).is_err());
    let decode = || {
        let doc = Document::parse(&file).unwrap();
        with_threads(Threads::Count(4), || doc.render_native(&file)).unwrap()
    };
    let first = decode();
    assert!(!first.warnings.is_empty());
    for run in 0..20 {
        let again = decode();
        assert_eq!(again.warnings.len(), first.warnings.len(), "run {run}");
        assert!(again.image == first.image, "run {run}");
    }
}

#[test]
fn packets_cut_from_a_flat_picture_leave_it_flat() {
    let source = picture(64, 48, 3, |_, _, c| [100, 60, 200][c as usize]);
    let options = Options {
        levels: 2,
        mct: Some(true),
        sop: true,
        ..Options::default()
    };
    let file = encoded(&source, &options);
    let markers = file.windows(2).enumerate();
    let packets: Vec<usize> = markers
        .filter(|(_, marker)| *marker == [0xff, 0x91])
        .map(|(at, _)| at)
        .collect();
    assert_eq!(packets.len(), 9);
    for (what, end) in [
        ("no packet", file.len() - 2),
        ("two packets", packets[7]),
        ("the top resolution", packets[6]),
    ] {
        let cut = &file[..end];
        let doc = Document::parse(cut).unwrap();
        assert!(doc.decode(cut).unwrap() == source, "{what} cut");
        let window = region(10, 6, 40, 34);
        let decoded = doc.decode_view(cut, &window).unwrap();
        let expected = crop(&source, window.region.unwrap());
        assert!(decoded == expected, "{what} cut, a window");
    }
}

#[test]
fn a_picture_with_no_whole_tile_row_is_reported() {
    for name in ["issue363-4740.jp2", "issue391.jp2"] {
        let Some(file) = grok_file(name) else {
            return;
        };
        let warnings = Document::parse(&file)
            .and_then(|doc| doc.render_native(&file))
            .map(|rendered| rendered.warnings);
        assert!(warnings.is_err() || !warnings.unwrap().is_empty(), "{name}");
        let strict = Document::parse_strict(&file).and_then(|doc| doc.decode(&file));
        assert!(strict.is_err(), "{name}");
    }
}

struct BlockShape {
    exponents: (u8, u8),
    scale: f64,
    zeros: f64,
}

struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn sample(&mut self, shape: &BlockShape) -> i32 {
        let magnitude = match self.unit() < shape.zeros {
            true => 0.0,
            false => -(1.0 - self.unit()).ln() * shape.scale,
        };
        let sign = if self.unit() < 0.5 { -1.0 } else { 1.0 };
        (magnitude * sign * 64.0).round() as i32
    }
}

fn coded_blocks(file: &[u8]) -> Vec<(Orientation, CodeBlock)> {
    let codestream = Codestream::parse(file).unwrap();
    let tile = read_tile(&codestream, file, 0).unwrap();
    let component = &tile.components[0];
    let mut blocks = Vec::new();
    for (resolution, precincts) in component.resolutions.iter().zip(&component.precincts) {
        for precinct in precincts {
            for (band, coded) in resolution.bands.iter().zip(precinct.bands.iter()) {
                blocks.extend(coded.blocks.iter().map(|b| (band.orientation, b.clone())));
            }
        }
    }
    blocks
}

struct CutBlock {
    orientation: Orientation,
    cut: CodeBlock,
    all_bytes: Vec<u8>,
}

impl CutBlock {
    fn bytes(&self) -> &[u8] {
        &self.cut.segments[0].data
    }

    fn decode(&self, bytes: &[u8]) -> (Vec<u64>, Vec<bool>) {
        let segment = Segment {
            passes: self.cut.passes,
            data: bytes.to_vec(),
        };
        let (width, height) = (self.cut.rect.width(), self.cut.rect.height());
        let (style, planes) = (BlockStyle(0), 24);
        let block = decode_block(
            width as usize,
            height as usize,
            self.orientation,
            style,
            planes,
            &[segment],
        );
        (block.magnitude, block.negative)
    }

    fn is_whole_with(&self, bytes: &[u8]) -> bool {
        self.decode(bytes) == self.decode(&self.all_bytes)
    }
}

fn cut_blocks() -> Vec<CutBlock> {
    let shape = |exponents, scale, zeros| BlockShape {
        exponents,
        scale,
        zeros,
    };
    let shapes = [
        shape((6, 6), 4.0, 0.2),
        shape((5, 5), 2.0, 0.5),
        shape((4, 4), 1.0, 0.7),
        shape((4, 4), 40.0, 0.0),
        shape((3, 6), 0.5, 0.9),
        shape((6, 2), 8.0, 0.3),
    ];
    let mut random = Random(20_261_121);
    let mut blocks = Vec::new();
    for shape in &shapes {
        let (width, height) = (10 << shape.exponents.0, 4 << shape.exponents.1);
        let samples = (0..width * height).map(|_| random.sample(shape));
        let source = Image {
            components: vec![Component {
                width,
                height,
                precision: 16,
                signed: true,
                data: samples.collect(),
            }],
        };
        let blocks_of = |layer| {
            let options = Options {
                block: shape.exponents,
                levels: 1,
                layers: vec![layer],
                ..Options::default()
            };
            coded_blocks(&encoded(&source, &options))
        };
        let whole = blocks_of(Layer::All);
        assert_eq!(whole.len(), 40);
        for quarters in 1..4 {
            let cut = blocks_of(Layer::Fraction(f64::from(quarters) / 4.0));
            for ((orientation, cut), (_, whole)) in cut.into_iter().zip(&whole) {
                if cut.included && cut.passes < whole.passes {
                    blocks.push(CutBlock {
                        orientation,
                        cut,
                        all_bytes: whole.segments[0].data.clone(),
                    });
                }
            }
        }
    }
    assert!(blocks.len() > 500, "{} cut blocks", blocks.len());
    blocks
}

#[test]
fn a_block_cut_after_a_pass_has_every_byte_the_pass_needs() {
    for block in cut_blocks() {
        let what = format!("{:?} cut after pass {}", block.cut.rect, block.cut.passes);
        assert!(block.is_whole_with(block.bytes()), "{what}");
    }
}

#[test]
fn most_blocks_cut_after_a_pass_end_at_the_last_byte_the_pass_needs() {
    let blocks = cut_blocks();
    let spare_bytes = |block: &CutBlock| {
        let bytes = block.bytes();
        let is_spare = |spare: &usize| block.is_whole_with(&bytes[..bytes.len() - spare]);
        (1..=bytes.len()).take_while(is_spare).count()
    };
    let spare: Vec<usize> = blocks.par_iter().map(spare_bytes).collect();
    let shortest = spare.iter().filter(|&&bytes| bytes == 0).count();
    let mean = spare.iter().sum::<usize>() as f64 / spare.len() as f64;
    assert!(
        shortest * 2 >= spare.len(),
        "{shortest} of {} cuts are the shortest, {mean:.2} spare bytes in each",
        spare.len()
    );
}

fn started_threads(run: impl FnOnce()) -> u64 {
    // rust numbers the threads of a process in the order they start
    let next_number = || {
        let id = std::thread::spawn(|| std::thread::current().id()).join();
        let digits = format!("{:?}", id.unwrap());
        let digits = digits.trim_start_matches("ThreadId(").trim_end_matches(')');
        digits.parse::<u64>().unwrap()
    };
    let before = next_number();
    run();
    next_number() - before - 1
}

fn with_tile_five_out_of_range(file: &[u8]) -> Vec<u8> {
    let parts = Codestream::parse(file).unwrap().tile_parts;
    let mut damaged = file.to_vec();
    damaged[parts[5].offset + 4..][..2].fill(0xff);
    damaged
}

fn use_one_thread() {
    let single = ("one tile", picture(512, 1536, 1, curves), None);
    let tiled = ("tiles", picture(512, 512, 3, curves), Some((128, 128)));
    for (what, source, tile_size) in [single, tiled] {
        let check = |step: &str, run: &mut dyn FnMut()| {
            assert_eq!(started_threads(run), 0, "{what}, {step}: threads started");
        };
        let options = Options {
            tile_size,
            ..Options::default()
        };
        let mut file = Vec::new();
        check("encode", &mut || file = encoded(&source, &options));
        let doc = Document::parse(&file).unwrap();
        check("decode", &mut || {
            assert!(doc.decode(&file).unwrap() == source, "{what}");
        });
        for reduce in [0, 2] {
            let view = |view| View { reduce, ..view };
            check("stripes", &mut || {
                let stripes = in_stripes(&doc, &file, &view(View::default())).unwrap();
                assert!(reduce > 0 || stripes == source, "{what}, stripes");
            });
            check("a region", &mut || {
                doc.decode_view(&file, &view(region(50, 150, 300, 300)))
                    .unwrap();
            });
        }
        check("a sink that fails", &mut || {
            let fail = &mut |_: &mut Image| Err(Error::Rewind);
            let ended = doc.decode_view_stripes(&file, &View::default(), fail);
            assert_eq!(ended, Err(Error::Rewind));
        });
        if tile_size.is_some() {
            let tile = region(0, 0, 128, 128);
            check("a tile", &mut || {
                doc.decode_view(&file, &tile).unwrap();
            });
            let damaged = with_tile_five_out_of_range(&file);
            check("a corrupt tile", &mut || {
                let doc = Document::parse(&damaged).unwrap();
                let warnings = doc.decode_view_stripes(&damaged, &View::default(), &mut |_| Ok(()));
                assert!(!warnings.unwrap().is_empty());
            });
        }
    }
}

const ONE_THREAD: &str = "EXCALIBUR_TEST_ONE_THREAD";

#[test]
fn one_thread_starts_no_others() {
    if std::env::var_os(ONE_THREAD).is_some() {
        excalibur::set_threads(1);
        return use_one_thread();
    }
    let run = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "one_thread_starts_no_others", "--nocapture"])
        .env(ONE_THREAD, "1")
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&run.stderr);
    let output = String::from_utf8_lossy(&run.stdout);
    assert!(output.contains("1 passed"), "{output}{error}");
}
