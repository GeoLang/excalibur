use std::path::PathBuf;

use excalibur::api::{Output, Region, View};
use excalibur::codestream::{BlockStyle, PocEntry, Progression, Siz, TilePart, markers};
use excalibur::decode::{Component, Image, t2};
use excalibur::encode::{self, Layer, Options, Roi, Shape, TilePartSplit};
use excalibur::{Codestream, Document};
use rayon::prelude::*;

type Pattern = fn(x: u32, y: u32, component: u32) -> u32;

const RAMPS: Pattern = |x, y, c| x * 7 + y * 13 + c * 53;
const BLOCKS: Pattern = |x, y, c| x * 7 + y * 13 + c * 53 + ((x ^ y) & 31) * 3;
const PRODUCTS: Pattern = |x, y, c| x * 7 + y * 13 + ((x * y) % 29) * 3 + c * 17;
const HIGH_FREQUENCIES: Pattern = |x, y, _| x * 37 + y * 11 + ((x * y) % 41) * 53;
const NOISE: Pattern = |x, y, c| {
    let mut mixed = (x + c * 256).wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663);
    mixed ^= mixed >> 13;
    mixed = mixed.wrapping_mul(1_274_126_177);
    mixed ^ mixed >> 16
};

#[derive(Clone)]
struct Picture {
    origin: (u32, u32),
    size: (u32, u32),
    sampling: Vec<(u8, u8)>,
    precision: u8,
    signed: bool,
    pattern: Pattern,
}

impl Picture {
    fn new(size: (u32, u32), components: usize, pattern: Pattern) -> Picture {
        Picture {
            origin: (0, 0),
            size,
            sampling: vec![(1, 1); components],
            precision: 8,
            signed: false,
            pattern,
        }
    }

    fn end(&self) -> (u32, u32) {
        (self.origin.0 + self.size.0, self.origin.1 + self.size.1)
    }

    fn range(&self) -> (i32, i32) {
        let lowest = if self.signed {
            -(1 << (self.precision - 1))
        } else {
            0
        };
        (lowest, lowest + (1 << self.precision) - 1)
    }

    fn image(&self) -> Image {
        let end = self.end();
        let plane = |(c, &(dx, dy)): (usize, &(u8, u8))| {
            let (dx, dy) = (u32::from(dx), u32::from(dy));
            let width = end.0.div_ceil(dx) - self.origin.0.div_ceil(dx);
            let height = end.1.div_ceil(dy) - self.origin.1.div_ceil(dy);
            let sample = |i| {
                let value = (self.pattern)(i % width, i / width, c as u32);
                (value & ((1 << self.precision) - 1)) as i32 + self.range().0
            };
            Component {
                width,
                height,
                precision: self.precision,
                signed: self.signed,
                data: (0..width * height).map(sample).collect(),
            }
        };
        Image {
            components: self.sampling.iter().enumerate().map(plane).collect(),
        }
    }

    fn encode(&self, options: &Options) -> Vec<u8> {
        let options = Options {
            origin: self.origin,
            extent: Some(self.end()),
            subsampling: self.sampling.clone(),
            ..options.clone()
        };
        encode::encode(&self.image(), &options).unwrap()
    }
}

struct Stream {
    name: String,
    picture: Picture,
    options: Options,
}

fn stream(name: impl Into<String>, picture: &Picture, options: Options) -> Stream {
    Stream {
        name: name.into(),
        picture: picture.clone(),
        options,
    }
}

type Window = (u32, u32, u32, u32);

fn region((x0, y0, x1, y1): Window) -> Region {
    Region {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

fn crop(whole: &Image, siz: &Siz, reduce: u32, area: Region) -> Image {
    let crop_component = |(c, component): (usize, &Component)| {
        let (dx, dy) = (siz.components[c].dx, siz.components[c].dy);
        let column = |x: u32| x.div_ceil(u32::from(dx)).div_ceil(1 << reduce);
        let row = |y: u32| y.div_ceil(u32::from(dy)).div_ceil(1 << reduce);
        let columns = column(siz.x0 + area.x) - column(siz.x0)
            ..column(siz.x0 + area.x + area.width) - column(siz.x0);
        let rows =
            row(siz.y0 + area.y) - row(siz.y0)..row(siz.y0 + area.y + area.height) - row(siz.y0);
        let samples = |y: u32| {
            let start = (y * component.width) as usize;
            &component.data[start + columns.start as usize..start + columns.end as usize]
        };
        Component {
            width: columns.end - columns.start,
            height: rows.end - rows.start,
            data: rows.flat_map(samples).copied().collect(),
            ..*component
        }
    };
    let components = whole.components.iter().enumerate();
    Image {
        components: components.map(crop_component).collect(),
    }
}

fn decode_in_stripes(document: &Document, file: &[u8], view: &View) -> Image {
    let mut components: Vec<Component> = Vec::new();
    let warnings = document.decode_view_stripes(file, view, &mut |stripe| {
        if components.is_empty() {
            components.clone_from(&stripe.components);
            return Ok(());
        }
        for (all, rows) in components.iter_mut().zip(&stripe.components) {
            all.data.extend_from_slice(&rows.data);
            all.height += rows.height;
        }
        Ok(())
    });
    assert_eq!(warnings.unwrap(), [], "{view:?}");
    Image { components }
}

fn difference(found: &Image, expected: &Image) -> Option<String> {
    if found.components.len() != expected.components.len() {
        return Some(format!("{} components", found.components.len()));
    }
    let pairs = found.components.iter().zip(&expected.components);
    pairs.enumerate().find_map(|(c, (a, b))| {
        if (a.width, a.height) != (b.width, b.height) {
            let (width, height) = (b.width, b.height);
            return Some(format!(
                "component {c} is {}x{} instead of {width}x{height}",
                a.width, a.height
            ));
        }
        let at = a.data.iter().zip(&b.data).position(|(a, b)| a != b)?;
        let (x, y) = (at as u32 % a.width, at as u32 / a.width);
        let (found, expected) = (a.data[at], b.data[at]);
        Some(format!(
            "component {c} sample {x},{y} is {found} instead of {expected}"
        ))
    })
}

fn header_problem(document: &Document, options: &Options) -> Option<String> {
    let codestream = &document.codestream;
    let info = document.info();
    let found = (info.progression, info.layers as usize, info.levels);
    let expected = (options.progression, options.layers.len(), options.levels);
    if found != expected {
        return Some(format!("header has {found:?} instead of {expected:?}"));
    }
    let parts = &codestream.tile_parts;
    let has_the_wrong_plt =
        |part: &TilePart| part.plt.is_empty() == options.plt && !part.data.is_empty();
    if parts.iter().any(has_the_wrong_plt) {
        return Some(format!(
            "PLT is wrong in a tile-part, wanted {}",
            options.plt
        ));
    }
    if codestream.tlm.is_empty() == options.tlm {
        return Some(format!(
            "TLM is wrong in the main header, wanted {}",
            options.tlm
        ));
    }
    if (parts.len() > codestream.tiles_seen()) != options.tile_parts.is_some() {
        return Some(format!("{} tile-parts", parts.len()));
    }
    None
}

fn region_problems(stream: &Stream, windows: &[Window]) -> Vec<String> {
    let (picture, options) = (&stream.picture, &stream.options);
    let file = picture.encode(options);
    let document = Document::parse(&file).unwrap();
    let siz = &document.codestream.siz;
    let mut problems: Vec<String> = header_problem(&document, options).into_iter().collect();
    let decoded = document.decode(&file).unwrap();
    if options.reversible {
        let wrong = difference(&decoded, &picture.image());
        problems.extend(wrong.map(|d| format!("whole picture: {d}")));
    }
    let tiles = 0..siz.tile_count() as u32;
    let mut regions: Vec<Region> = tiles.map(|t| document.tile_region(t).unwrap()).collect();
    regions.push(region((0, 0, picture.size.0, picture.size.1)));
    regions.extend(windows.iter().copied().map(region));

    let layer_count = options.layers.len() as u16;
    for reduce in (0..=2).filter(|&reduce| reduce <= options.levels) {
        for layers in (1..layer_count).map(Some).chain([None]) {
            let view = |region| View {
                reduce: u32::from(reduce),
                layers,
                region,
            };
            let whole = document.decode_view(&file, &view(None)).unwrap();
            problems.par_extend(regions.par_iter().flat_map_iter(|&area| {
                let view = view(Some(area));
                let expected = crop(&whole, siz, view.reduce, area);
                let mut walked = Document::parse_main_header(&file).unwrap();
                walked.walk_view(&file, &view).unwrap();
                let decodes = [
                    ("stripes", decode_in_stripes(&document, &file, &view)),
                    ("walked view", walked.decode_view(&file, &view).unwrap()),
                ];
                decodes.into_iter().filter_map(move |(kind, found)| {
                    let wrong = difference(&found, &expected);
                    wrong.map(|d| format!("{kind} {view:?}: {d}"))
                })
            }));
        }
    }
    let named = |problem| format!("{}: {problem}", stream.name);
    problems.into_iter().map(named).collect()
}

fn assert_regions_are_crops(streams: &[Stream], windows: &[Window]) {
    let problems: Vec<String> = streams
        .par_iter()
        .flat_map(|stream| region_problems(stream, windows))
        .collect();
    let first = problems[..problems.len().min(20)].join("\n");
    assert!(
        problems.is_empty(),
        "{} problems, first:\n{first}",
        problems.len()
    );
}

const ORDERS: [Progression; 5] = [
    Progression::Lrcp,
    Progression::Rlcp,
    Progression::Rpcl,
    Progression::Pcrl,
    Progression::Cprl,
];

fn three_layers() -> Vec<Layer> {
    vec![Layer::Ratio(20.0), Layer::Ratio(12.0), Layer::All]
}

const SMALL: (u32, u32) = (61, 69);
const SMALL_WINDOWS: [Window; 3] = [(5, 7, 53, 61), (0, 0, 20, 22), (7, 9, 47, 52)];

#[test]
fn regions_are_crops_in_every_packet_order() {
    let picture = Picture::new(SMALL, 3, BLOCKS);
    let on_precinct_grid = ((16, 16), 4);
    let off_precinct_grid = ((14, 15), 3);
    let mut streams = Vec::new();
    for (tile_size, levels) in [on_precinct_grid, off_precinct_grid] {
        for progression in ORDERS {
            let options = Options {
                progression,
                tile_size: Some(tile_size),
                levels,
                ..Options::default()
            };
            let split_and_layered = Options {
                tile_parts: Some(TilePartSplit::Resolution),
                layers: three_layers(),
                ..options.clone()
            };
            let name = format!("{progression:?} tiles {tile_size:?}");
            let split_name = format!("{name} split and layered");
            streams.push(stream(name, &picture, options));
            streams.push(stream(split_name, &picture, split_and_layered));
        }
    }
    assert_regions_are_crops(&streams, &SMALL_WINDOWS);
}

fn volume(
    resolution_end: u8,
    component_end: u16,
    layer_end: u16,
    progression: Progression,
) -> PocEntry {
    PocEntry {
        resolution_start: 0,
        component_start: 0,
        layer_end,
        resolution_end,
        component_end,
        progression,
    }
}

fn progression_changes() -> Options {
    Options {
        levels: 3,
        layers: three_layers(),
        poc: vec![
            volume(2, 3, 2, Progression::Rlcp),
            volume(4, 3, 3, Progression::Cprl),
        ],
        ..Options::default()
    }
}

fn odd_tiles_with_swapped_orders() -> Options {
    let swapped = vec![
        volume(2, 3, 2, Progression::Cprl),
        volume(4, 3, 3, Progression::Rlcp),
    ];
    Options {
        tile_size: Some((32, 32)),
        tile_poc: [1, 3, 5].map(|tile| (tile, swapped.clone())).to_vec(),
        ..progression_changes()
    }
}

#[test]
fn regions_are_crops_with_progression_changes() {
    let changes = progression_changes;
    let cases = [
        ("partial layers", changes()),
        (
            "partial layers in tiles",
            Options {
                tile_size: Some((32, 32)),
                ..changes()
            },
        ),
        (
            "low resolutions first",
            Options {
                poc: vec![
                    volume(2, 3, 3, Progression::Rlcp),
                    volume(4, 3, 3, Progression::Cprl),
                ],
                ..changes()
            },
        ),
        (
            "first change has every packet",
            Options {
                poc: vec![
                    volume(4, 3, 3, Progression::Cprl),
                    volume(2, 3, 3, Progression::Lrcp),
                ],
                ..changes()
            },
        ),
        (
            "first component first",
            Options {
                progression: Progression::Rlcp,
                poc: vec![
                    volume(4, 1, 3, Progression::Cprl),
                    volume(4, 3, 3, Progression::Lrcp),
                ],
                ..changes()
            },
        ),
        (
            "position orders with small precincts",
            Options {
                progression: Progression::Rlcp,
                precincts: vec![(4, 4)],
                poc: vec![
                    volume(2, 3, 3, Progression::Rpcl),
                    volume(4, 3, 3, Progression::Pcrl),
                ],
                ..changes()
            },
        ),
        ("odd tiles swapped", odd_tiles_with_swapped_orders()),
    ];
    let picture = Picture::new(SMALL, 3, BLOCKS);
    let streams = cases.map(|(name, options)| stream(name, &picture, options));
    assert_regions_are_crops(&streams, &SMALL_WINDOWS);
}

#[test]
fn a_progression_change_of_one_tile_is_in_its_first_tile_part() {
    let options = Options {
        tile_parts: Some(TilePartSplit::Resolution),
        ..odd_tiles_with_swapped_orders()
    };
    let file = Picture::new(SMALL, 3, BLOCKS).encode(&options);
    let codestream = Codestream::parse(&file).unwrap();
    assert_eq!(codestream.main.poc, options.poc);
    for part in &codestream.tile_parts {
        let expected: &[PocEntry] = match (part.tile % 2, part.part) {
            (1, 0) => &options.tile_poc[0].1,
            _ => &[],
        };
        let (tile, number) = (part.tile, part.part);
        assert_eq!(part.header.poc, expected, "tile {tile} part {number}");
    }
    assert!(codestream.tile_parts.len() > 6);
}

#[test]
fn regions_are_crops_with_precincts_smaller_than_blocks() {
    let picture = Picture::new(SMALL, 3, BLOCKS);
    let cases = [
        ("precincts of two blocks", vec![(7, 7)]),
        ("precincts of a quarter block", vec![(5, 5)]),
        (
            "one resolution with small precincts",
            vec![(7, 7), (7, 7), (7, 7), (5, 5), (7, 7), (7, 7)],
        ),
        ("narrow precincts", vec![(5, 7)]),
    ];
    let streams = cases.map(|(name, precincts)| {
        let options = Options {
            precincts,
            ..Options::default()
        };
        stream(name, &picture, options)
    });
    assert_regions_are_crops(&streams, &SMALL_WINDOWS);
}

#[test]
fn regions_are_crops_with_subsampled_components() {
    let with_sampling = |sampling: &[(u8, u8)]| Picture {
        sampling: sampling.to_vec(),
        ..Picture::new(SMALL, 0, BLOCKS)
    };
    let half_chroma = with_sampling(&[(1, 1), (2, 2), (2, 2)]);
    let tiled = Options {
        tile_size: Some((32, 32)),
        ..Options::default()
    };
    let colour_transform = Options {
        mct: Some(true),
        ..Options::default()
    };
    let streams = [
        stream("4:2:0", &half_chroma, Options::default()),
        stream("4:2:0 in tiles", &half_chroma, tiled),
        stream(
            "every component halved",
            &with_sampling(&[(2, 2); 3]),
            colour_transform,
        ),
        stream(
            "first component at a quarter width",
            &with_sampling(&[(4, 1), (1, 1)]),
            Options::default(),
        ),
    ];
    assert_regions_are_crops(&streams, &SMALL_WINDOWS);
}

#[test]
fn regions_are_crops_with_a_shifted_component() {
    let whole_picture = Shape::Rect {
        x: 0,
        y: 0,
        width: SMALL.0,
        height: SMALL.1,
    };
    let options = Options {
        roi: Some(Roi {
            shapes: vec![whole_picture],
            components: vec![1],
            shift: 8,
            ..Roi::default()
        }),
        ..Options::default()
    };
    let picture = Picture::new(SMALL, 3, BLOCKS);
    let codestream = Codestream::parse(&picture.encode(&options)).unwrap();
    let shifts = codestream.main.rgn.values();
    let shifts: Vec<(u16, u8)> = shifts.map(|r| (r.component, r.shift)).collect();
    assert_eq!(shifts, [(1, 8)]);
    assert_regions_are_crops(&[stream("shift", &picture, options)], &SMALL_WINDOWS);
}

#[test]
fn a_region_without_samples_of_one_component_has_the_others() {
    let picture = Picture {
        sampling: vec![(1, 1), (1, 1), (4, 1)],
        ..Picture::new((64, 64), 0, RAMPS)
    };
    let options = Options {
        tile_size: Some((32, 32)),
        ..Options::default()
    };
    let file = picture.encode(&options);
    let between_quarter_columns = (5, 0, 7, 64);
    let view = View {
        region: Some(region(between_quarter_columns)),
        ..View::default()
    };
    let document = Document::parse(&file).unwrap();
    let decoded = document.decode_view(&file, &view).unwrap();
    let widths: Vec<u32> = decoded.components.iter().map(|c| c.width).collect();
    assert_eq!(widths, [2, 2, 0]);
    let streams = [stream("quarter width", &picture, options)];
    assert_regions_are_crops(&streams, &[between_quarter_columns, (36, 40, 50, 60)]);
}

#[test]
fn every_offset_in_small_tiles_starts_a_region() {
    let (width, height) = (61, 67);
    let options = Options {
        tile_size: Some((14, 15)),
        levels: 3,
        mct: Some(true),
        ..Options::default()
    };
    let picture = Picture::new((width, height), 5, PRODUCTS);
    let file = picture.encode(&options);
    let document = Document::parse(&file).unwrap();
    let source = picture.image();
    assert_eq!(
        difference(&document.decode(&file).unwrap(), &source),
        None,
        "whole picture"
    );

    let rows = (0..height).flat_map(|y| [1, 2, 3, 5].map(|n| (0, y, width, y + n)));
    let columns = (0..width).flat_map(|x| [2, 3, 5].map(|n| (x, 0, x + n, height)));
    let corners = (0..=height - 7).step_by(3);
    let corners = corners.flat_map(|y| (0..=width - 9).step_by(4).map(move |x| (x, y)));
    let rectangles = corners.map(|(x, y)| (x, y, x + 9, y + 7));
    let inside = |&(_, _, x1, y1): &Window| x1 <= width && y1 <= height;
    let windows: Vec<Window> = rows
        .chain(columns)
        .filter(inside)
        .chain(rectangles)
        .collect();
    let problems: Vec<String> = windows
        .par_iter()
        .filter_map(|&window| {
            let area = region(window);
            let view = View {
                region: Some(area),
                ..View::default()
            };
            let found = document.decode_view(&file, &view).unwrap();
            let expected = crop(&source, &document.codestream.siz, 0, area);
            difference(&found, &expected).map(|d| format!("{window:?}: {d}"))
        })
        .collect();
    assert_eq!(problems, [""; 0]);
}

#[test]
fn regions_off_every_block_edge_are_crops_at_each_sample_depth() {
    let picture = |precision, signed, pattern| Picture {
        precision,
        signed,
        ..Picture::new((197, 143), 1, pattern)
    };
    let mut streams = Vec::new();
    for signed in [false, true] {
        for tile_size in [None, Some((64, 48))] {
            for (reversible, precision) in [(true, 12), (false, 8)] {
                let options = Options {
                    reversible,
                    tile_size,
                    ..Options::default()
                };
                let name = format!("{precision} bits signed {signed} tiles {tile_size:?}");
                let picture = picture(precision, signed, HIGH_FREQUENCIES);
                streams.push(stream(name, &picture, options));
            }
        }
    }
    let distinct_rows: Pattern = |x, y, _| x * 37 + y * 4111 + ((x * y) % 41) * 53;
    let high_throughput = Options {
        modes: BlockStyle(0x40),
        ..Options::default()
    };
    streams.push(stream(
        "14 bits HT",
        &picture(14, false, distinct_rows),
        high_throughput,
    ));
    let windows = [
        (37, 29, 133, 101),
        (0, 0, 65, 47),
        (130, 90, 197, 143),
        (96, 71, 97, 72),
        (150, 100, 197, 143),
        (64, 64, 197, 130),
        (20, 15, 90, 70),
        (32, 32, 160, 128),
    ];
    assert_regions_are_crops(&streams, &windows);
}

#[test]
fn regions_are_crops_with_tiles_precincts_and_packet_lengths() {
    let layered = |reversible| Options {
        reversible,
        layers: three_layers(),
        ..Options::default()
    };
    let tiled = |reversible| Options {
        tile_size: Some((64, 50)),
        ..layered(reversible)
    };
    let precincts = |reversible| Options {
        precincts: vec![(7, 7)],
        ..layered(reversible)
    };
    let with_lengths = |options| Options {
        plt: true,
        tlm: true,
        ..options
    };
    let precincts_in_tiles = Options {
        tile_size: Some((128, 100)),
        ..precincts(true)
    };
    let small_blocks = Options {
        block: (5, 5),
        ..precincts(true)
    };
    let picture = Picture::new((200, 150), 3, BLOCKS);
    let streams = [
        ("one tile", layered(true)),
        ("tiles", tiled(true)),
        ("tiles with lengths", with_lengths(tiled(true))),
        ("irreversible tiles", tiled(false)),
        ("precincts", precincts(true)),
        ("irreversible precincts", precincts(false)),
        ("precincts in tiles", with_lengths(precincts_in_tiles)),
        ("precincts of small blocks", small_blocks),
    ]
    .map(|(name, options)| stream(name, &picture, options));
    let windows = [
        (50, 40, 150, 110),
        (51, 41, 149, 109),
        (80, 60, 150, 120),
        (10, 10, 30, 30),
        (100, 100, 200, 150),
        (10, 60, 190, 90),
        (168, 120, 200, 150),
        (90, 70, 160, 130),
        (168, 136, 200, 150),
    ];
    assert_regions_are_crops(&streams, &windows);
}

#[test]
fn regions_skip_packets_by_their_lengths_in_every_packet_order() {
    let pattern: Pattern = |x, y, c| x * 5 + y * 11 + c * 71 + ((x * y) & 63);
    let picture = Picture::new((300, 220), 3, pattern);
    let mut streams = Vec::new();
    for progression in ORDERS {
        for plt in [true, false] {
            let options = Options {
                progression,
                plt,
                tile_size: Some((128, 96)),
                block: (4, 4),
                precincts: vec![(5, 5)],
                layers: three_layers(),
                ..Options::default()
            };
            streams.push(stream(
                format!("{progression:?} PLT {plt}"),
                &picture,
                options,
            ));
        }
    }
    let windows = [
        (10, 10, 30, 30),
        (140, 100, 250, 200),
        (64, 0, 300, 96),
        (200, 150, 300, 220),
        (130, 90, 260, 210),
        (40, 40, 41, 41),
        (20, 20, 200, 150),
    ];
    assert_regions_are_crops(&streams, &windows);
}

#[test]
fn regions_are_crops_with_marked_packets_and_an_unaligned_origin() {
    let picture = Picture {
        sampling: vec![(1, 1), (2, 2), (1, 1)],
        ..Picture::new((256, 256), 0, NOISE)
    };
    let options = Options {
        levels: 2,
        layers: vec![Layer::Ratio(8.0), Layer::Ratio(3.0), Layer::All],
        tile_size: Some((128, 128)),
        precincts: vec![(5, 5), (5, 5), (4, 4)],
        ..Options::default()
    };
    let lengths_in_tile_parts = Options {
        tile_parts: Some(TilePartSplit::Resolution),
        plt: true,
        ..options.clone()
    };
    let marked_packets = Options {
        sop: true,
        eph: true,
        ..options.clone()
    };
    let origin = (127, 62);
    let unaligned = Options {
        tile_origin: origin,
        ..options.clone()
    };
    let moved = Picture {
        origin,
        ..picture.clone()
    };
    let streams = [
        stream("plain", &picture, options),
        stream("tile-parts with PLT", &picture, lengths_in_tile_parts),
        stream("SOP and EPH", &picture, marked_packets),
        stream("unaligned origin", &moved, unaligned),
    ];
    assert_regions_are_crops(&streams, &[(20, 15, 90, 70), (100, 100, 200, 150)]);
}

#[test]
fn deep_tiles_are_crops_in_rows_and_as_bytes() {
    let picture = |precision, signed| Picture {
        precision,
        signed,
        ..Picture::new((600, 600), 1, NOISE)
    };
    let options = Options {
        tile_size: Some((256, 256)),
        ..Options::default()
    };
    let formats = [(16, false), (15, false), (16, true)];
    let streams = formats.map(|(precision, signed)| {
        let name = format!("{precision} bits signed {signed}");
        stream(name, &picture(precision, signed), options.clone())
    });
    let rows_of_tiles = [(0, 0, 600, 256), (0, 256, 600, 512), (0, 512, 600, 600)];
    assert_regions_are_crops(&streams, &rows_of_tiles);

    for precision in [16, 15] {
        let picture = picture(precision, false);
        let file = picture.encode(&options);
        let document = Document::parse(&file).unwrap();
        let mut bytes = Vec::new();
        let written = document.decode_view_bytes(&file, &View::default(), false, &mut |rows| {
            bytes.extend_from_slice(rows);
            Ok(())
        });
        assert_eq!(written.unwrap(), Some(Vec::new()), "{precision} bits");
        let samples = &picture.image().components[0].data;
        let expected: Vec<u8> = samples
            .iter()
            .flat_map(|&v| (v as u16).to_le_bytes())
            .collect();
        assert!(bytes == expected, "{precision} bits: bytes differ");
    }
}

#[test]
fn irreversible_tiles_are_crops_of_the_picture() {
    let pattern: Pattern = |x, y, c| x * 5 + y * 11 + c * 37 + ((x ^ y) & 15) * 9;
    let picture = Picture::new((97, 83), 3, pattern);
    let options = Options {
        reversible: false,
        tile_size: Some((32, 32)),
        ..Options::default()
    };
    assert_regions_are_crops(&[stream("tiles of 32", &picture, options)], &[]);
}

#[test]
fn a_reduced_region_of_grey_is_grey_in_every_colour() {
    let picture = Picture::new((256, 96), 1, PRODUCTS);
    let options = Options {
        levels: 4,
        ..Options::default()
    };
    let file = picture.encode(&options);
    let document = Document::parse(&file).unwrap();
    let area = region((100, 20, 160, 70));
    let view = |region| View {
        reduce: 1,
        region,
        ..View::default()
    };
    let whole = document.decode_view(&file, &view(None)).unwrap();
    let expected = &crop(&whole, &document.codestream.siz, 1, area).components[0];
    let colour = Output {
        components: None,
        bits: 8,
        interleaved: true,
        colour: true,
    };
    let pixels = document.pixels(&file, &view(Some(area)), &colour).unwrap();
    assert_eq!((pixels.width, pixels.height), (30, 25));
    let opaque_grey = |&v: &i32| [v as u8, v as u8, v as u8, 255];
    let expected: Vec<u8> = expected.data.iter().flat_map(opaque_grey).collect();
    assert_eq!(pixels.data, expected);
}

#[test]
fn a_reduced_region_ends_at_the_reduced_picture_edge() {
    let picture = Picture::new((100, 100), 1, RAMPS);
    let options = Options {
        tile_size: Some((50, 50)),
        ..Options::default()
    };
    let file = picture.encode(&options);
    let document = Document::parse(&file).unwrap();
    let view = |region| View {
        reduce: 3,
        region,
        ..View::default()
    };
    let whole = document.decode_view(&file, &view(None)).unwrap();
    assert_eq!(
        (whole.components[0].width, whole.components[0].height),
        (13, 13)
    );
    let reduced_edge_at_full_size = 13 << 3;
    for end in [100, reduced_edge_at_full_size, 15 << 3] {
        let view = view(Some(region((0, 0, end, end))));
        let found = decode_in_stripes(&document, &file, &view);
        assert_eq!(difference(&found, &whole), None, "region to {end}");
    }
}

#[test]
fn a_constant_picture_is_constant_at_every_size() {
    let picture = Picture::new((197, 143), 1, |_, _, _| 200);
    let options = Options {
        reversible: false,
        ..Options::default()
    };
    let file = picture.encode(&options);
    let document = Document::parse(&file).unwrap();
    for reduce in 0..=5 {
        for region in [None, Some(region((32, 32, 160, 128)))] {
            let view = View {
                reduce,
                region,
                ..View::default()
            };
            let samples = &document.decode_view(&file, &view).unwrap().components[0].data;
            let far = samples.iter().find(|&&v| (v - 200).abs() > 3);
            assert_eq!(far, None, "{view:?}");
            assert!(!samples.is_empty(), "{view:?}");
        }
    }
}

#[test]
fn decoded_samples_stay_in_the_declared_range() {
    for (reversible, precision) in [(true, 12), (false, 8)] {
        for signed in [false, true] {
            let checkerboard: Pattern = |x, y, _| if (x / 8 + y / 8) % 2 == 1 { !0 } else { 0 };
            let picture = Picture {
                precision,
                signed,
                ..Picture::new((2048, 64), 1, checkerboard)
            };
            let options = Options {
                reversible,
                ..Options::default()
            };
            let file = picture.encode(&options);
            let document = Document::parse(&file).unwrap();
            let (lowest, highest) = picture.range();
            for reduce in [0, 1] {
                let decoded = document.decode_reduced(&file, reduce).unwrap();
                let samples = &decoded.components[0].data;
                let outside = samples.iter().find(|&v| !(lowest..=highest).contains(v));
                let case = format!("{precision} bits signed {signed} reduce {reduce}");
                assert_eq!(outside, None, "{case}");
                assert_eq!(samples.len(), (2048 >> reduce) * (64 >> reduce), "{case}");
            }
        }
    }
}

fn without_layers_from(file: &[u8], layer: u16) -> Document {
    let document = Document::parse(file).unwrap();
    let codestream = &document.codestream;
    let spans = t2::packet_spans(codestream, file, 0).unwrap();
    let kept = spans.iter().take_while(|span| span.layer < layer);
    let end = codestream.tile_parts[0].data.start + kept.last().unwrap().end;
    document.truncated(file, end).unwrap()
}

fn assert_layer_limits_cut_layers(file: &[u8], name: &str) {
    let document = Document::parse(file).unwrap();
    let info = document.info();
    assert_eq!(info.progression, Progression::Lrcp, "{name}");
    let limited = |layers, reduce| {
        let view = View {
            layers: Some(layers),
            reduce,
            ..View::default()
        };
        document.decode_view(file, &view).unwrap()
    };
    for reduce in [0, u32::from(info.levels) - 1] {
        for layers in 1..=info.layers {
            let cut = without_layers_from(file, layers);
            let expected = cut.decode_reduced(file, reduce).unwrap();
            let wrong = difference(&limited(layers, reduce), &expected);
            assert_eq!(wrong, None, "{name} layers {layers} reduce {reduce}");
        }
    }
    let whole = document.decode(file).unwrap();
    assert!(
        limited(1, 0) != whole,
        "{name}: the first layer is the picture"
    );
    assert!(
        limited(info.layers + 1, 0) == whole,
        "{name}: a limit past the last layer"
    );
}

#[test]
fn a_layer_limit_decodes_like_a_file_cut_after_the_layer() {
    let every_pass_ends_a_segment = BlockStyle(0x04);
    for modes in [BlockStyle(0), every_pass_ends_a_segment] {
        for plt in [false, true] {
            let options = Options {
                modes,
                plt,
                layers: three_layers(),
                ..Options::default()
            };
            let file = Picture::new(SMALL, 3, BLOCKS).encode(&options);
            assert_layer_limits_cut_layers(&file, &format!("{modes:?} PLT {plt}"));
        }
    }
    let Ok(sixteen_layers) = std::fs::read(input("nonregression/pacs.ge.j2k")) else {
        return;
    };
    assert_layer_limits_cut_layers(&sixteen_layers, "pacs.ge.j2k");
}

fn input(file: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.join("../../tests/conformance/input").join(file)
}

#[test]
fn quadrants_and_corner_tiles_of_conformance_files_are_crops() {
    if !input("nonregression").exists() {
        return;
    }
    let files = [
        "p0_01.j2k",
        "p0_03.j2k",
        "p1_04.j2k",
        "p1_01.j2k",
        "b1_mono.j2c",
        "b2_mono.j2c",
    ];
    files.par_iter().for_each(|name| {
        let file = std::fs::read(input("conformance").join(name)).unwrap();
        let document = Document::parse(&file).unwrap();
        let siz = &document.codestream.siz;
        let (width, height) = (siz.width - siz.x0, siz.height - siz.y0);
        let quadrants = [
            (0, 0, width / 2, height / 2),
            (width / 2, 0, width, height / 2),
            (0, height / 2, width / 2, height),
            (width / 2, height / 2, width, height),
            (
                width / 4,
                height / 4,
                width - width / 4,
                height - height / 4,
            ),
        ];
        let (across, count) = (siz.tiles_across(), siz.tile_count() as u32);
        let corners = [0, across - 1, count - 1, count - across];
        let corners = corners.map(|tile| document.tile_region(tile).unwrap());
        let whole = document.decode(&file).unwrap();
        for area in quadrants.map(region).into_iter().chain(corners) {
            let view = View {
                region: Some(area),
                ..View::default()
            };
            let found = document.decode_view(&file, &view).unwrap();
            let wrong = difference(&found, &crop(&whole, siz, 0, area));
            assert_eq!(wrong, None, "{name} {area:?}");
        }
    });
}

#[test]
fn a_file_of_more_tiles_than_one_tlm_segment_lists_every_tile() {
    let tiles_across = 105;
    let side = tiles_across * 8;
    let picture = Picture::new((side, side), 1, NOISE);
    let options = Options {
        levels: 0,
        tile_size: Some((8, 8)),
        tlm: true,
        ..Options::default()
    };
    let codestream_bytes = picture.encode(&options);
    let source = picture.image();
    let jp2 = encode::wrap_jp2(&source, &codestream_bytes, &options).unwrap();
    for (name, file) in [("raw codestream", codestream_bytes), ("jp2", jp2)] {
        let document = Document::parse(&file).unwrap();
        let codestream = &document.codestream;
        assert!(codestream.tlm.len() >= 2, "{name}: one TLM segment");
        let indices: Vec<u8> = codestream.tlm.iter().map(|segment| segment.0).collect();
        let in_order: Vec<u8> = (0..indices.len() as u8).collect();
        assert_eq!(indices, in_order, "{name}");
        let listed = codestream.tlm.iter().flat_map(|segment| &segment.1);
        let listed: Vec<(Option<u16>, usize)> = listed
            .map(|entry| (entry.tile, entry.length as usize))
            .collect();
        let parts = codestream.tile_parts.iter();
        let present: Vec<(Option<u16>, usize)> = parts
            .map(|part| (Some(part.tile), part.data.end - part.offset))
            .collect();
        assert_eq!(
            present.len(),
            (tiles_across * tiles_across) as usize,
            "{name}"
        );
        assert!(
            listed == present,
            "{name}: TLM entries differ from the tile-parts"
        );
        assert!(
            codestream.has_eoc,
            "{name}: no EOC after the last tile-part"
        );
        let decoded = document.decode(&file).unwrap();
        assert_eq!(difference(&decoded, &source), None, "{name}");

        let last_tile = View {
            region: Some(region((side - 8, side - 8, side, side))),
            ..View::default()
        };
        let mut walked = Document::parse_main_header(&file).unwrap();
        walked.walk_view(&file, &last_tile).unwrap();
        assert_eq!(walked.codestream.tile_parts.len(), 1, "{name}");
        let found = walked.decode_view(&file, &last_tile).unwrap();
        let expected = crop(&source, &codestream.siz, 0, last_tile.region.unwrap());
        assert_eq!(difference(&found, &expected), None, "{name}: last tile");
    }
}

fn insert_irreversible_component(file: &[u8], tile_header: bool) -> Vec<u8> {
    let codestream = Codestream::parse(file).unwrap();
    let part = &codestream.tile_parts[0];
    let coding = &codestream.main.cod.as_ref().unwrap().coding;
    let mut segments = markers::COC.to_be_bytes().to_vec();
    segments.extend([0, 9, 1, 0, coding.levels]);
    segments.extend([
        coding.block_width_exp - 2,
        coding.block_height_exp - 2,
        0,
        0,
    ]);
    segments.extend(markers::QCC.to_be_bytes());
    segments.extend([0, 6, 1, 0x41, 0x40, 0]);
    let mut out = file.to_vec();
    if tile_header {
        let length = (part.data.end - part.offset + segments.len()) as u32;
        out[part.offset + 6..part.offset + 10].copy_from_slice(&length.to_be_bytes());
    }
    let at = part.offset + if tile_header { 12 } else { 0 };
    out.splice(at..at, segments);
    out
}

#[test]
fn a_colour_transform_of_two_wavelets_is_an_error() {
    let pattern: Pattern = |x, y, c| x * 7 + y * 3 + c * 50;
    let picture = Picture::new((32, 32), 3, pattern);
    let mixed = |mct, tile_header| {
        let options = Options {
            mct: Some(mct),
            ..Options::default()
        };
        insert_irreversible_component(&picture.encode(&options), tile_header)
    };
    let decode = |file: &[u8]| {
        let mut rows = |_: &mut Image| Ok(());
        Document::parse(file)?.decode_view_stripes(file, &View::default(), &mut rows)
    };
    for tile_header in [false, true] {
        let file = mixed(true, tile_header);
        let doc = Document::parse(&file).unwrap();
        for error in [decode(&file).unwrap_err(), doc.decode(&file).unwrap_err()] {
            assert!(error.to_string().contains("colour transform"), "{error}");
        }
    }
    for tile_header in [false, true] {
        let warnings = decode(&mixed(false, tile_header)).unwrap();
        assert_eq!(
            warnings,
            [],
            "tile header {tile_header} without a transform"
        );
    }
}
