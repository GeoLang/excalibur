use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use excalibur::api::View;
use excalibur::codestream::{BlockStyle, PocEntry, Progression, markers};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Coding, Layer, Options, Override, TilePartSplit};
use excalibur::io::Samples;
use excalibur::io::rows::{Loaded, RowSource};
use excalibur::jp2::Colour;
use excalibur::profile::{self, Profile};
use excalibur::{Codestream, Document};
use rayon::prelude::*;

const HT: BlockStyle = BlockStyle(0x40);

fn on_threads_of_their_own<T: Send>(items: Vec<T>, check: impl Fn(T) + Sync) {
    let items = Mutex::new(items.into_iter());
    let next = || items.lock().unwrap().next();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                while let Some(item) = next() {
                    check(item);
                }
            });
        }
    });
}

fn picture(
    (width, height): (u32, u32),
    count: u32,
    precision: u8,
    mut sample: impl FnMut(u32, u32, u32) -> i32,
) -> Image {
    let mut plane = |component| Component {
        width,
        height,
        precision,
        signed: false,
        data: (0..width * height)
            .map(|i| sample(component, i % width, i / width))
            .collect(),
    };
    Image {
        components: (0..count).map(&mut plane).collect(),
    }
}

fn signed(mut image: Image) -> Image {
    for component in &mut image.components {
        component.signed = true;
    }
    image
}

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn congruential(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

fn decode_layers(file: &[u8], layers: Option<u16>) -> Image {
    let view = View {
        layers,
        ..View::default()
    };
    let doc = Document::parse(file).unwrap();
    doc.decode_view(file, &view).unwrap()
}

fn decode(file: &[u8]) -> Image {
    decode_layers(file, None)
}

fn raw_bytes(image: &Image) -> f64 {
    let bits = |c: &Component| c.data.len() as f64 * f64::from(c.precision);
    image.components.iter().map(bits).sum::<f64>() / 8.0
}

fn largest_error(a: &Image, b: &Image) -> u32 {
    assert_eq!(a.components.len(), b.components.len());
    let pairs = a.components.iter().zip(&b.components);
    pairs
        .flat_map(|(a, b)| {
            assert_eq!((a.width, a.height), (b.width, b.height));
            a.data.iter().zip(&b.data).map(|(a, b)| a.abs_diff(*b))
        })
        .max()
        .unwrap()
}

fn signal_to_noise(a: &Image, b: &Image) -> f64 {
    let peak = ((1u64 << a.components[0].precision) - 1) as f64;
    let (mut squares, mut count) = (0.0, 0);
    for (a, b) in a.components.iter().zip(&b.components) {
        let errors = a.data.iter().zip(&b.data).map(|(a, b)| f64::from(a - b));
        squares += errors.map(|error| error * error).sum::<f64>();
        count += a.data.len();
    }
    10.0 * (peak * peak * f64::from(count as u32) / squares).log10()
}

fn one_sample_step(precision: u8) -> Option<f64> {
    Some(2f64.powi(-i32::from(precision)))
}

#[test]
fn noise_frames_stay_inside_the_byte_limit_of_their_profile() {
    const CINEMA_FRAME: u64 = 1_302_083;
    const IMF_FRAME: u64 = 1_000_000;
    let mut cases: Vec<(&str, u64, u32, Option<usize>)> = (0..16)
        .map(|frame| ("cinema2k", CINEMA_FRAME, frame, None))
        .collect();
    for threads in [1, 2] {
        cases.extend((0..2).map(|frame| ("imf2k", IMF_FRAME, frame, Some(threads))));
    }
    on_threads_of_their_own(cases, |(name, limit, frame, threads)| {
        let mut state = 0x9e37_79b9 + frame;
        let noise = picture((2048, 1080), 3, 12, |_, _, _| {
            (xorshift(&mut state) & 4095) as i32
        });
        let profile = Profile {
            fps: Some(24.0),
            ..Profile::parse(name).unwrap()
        };
        let mut options = Options::default();
        profile.apply(&mut options, &noise);
        options.layers = vec![Layer::Bytes(limit)];
        options.threads = threads;
        let what = format!("{name} frame {frame} at {threads:?} threads");
        let size = profile::encode(&noise, &options, &profile).unwrap().len() as u64;
        assert!(size <= limit, "{what}: {size} bytes");
        assert!(size >= limit * 97 / 100, "{what}: only {size} bytes");
    });
}

struct CinemaCase {
    name: &'static str,
    profile: &'static str,
    size: (u32, u32),
    noise: u64,
    ratio: Option<f64>,
    sop: bool,
    plt: bool,
}

impl CinemaCase {
    fn deep_frame(&self) -> Image {
        let (width, height) = self.size;
        let mut state = u64::from(width) * 7919 + u64::from(height);
        picture(self.size, 3, 16, |c, x, y| {
            let mut value = 8000 + x * 40000 / width + y * 15000 / height + c * 3000;
            if self.noise > 0 {
                let span = self.noise * u64::from(x + 1) / u64::from(width) + 1;
                value += (congruential(&mut state) % span) as u32;
            }
            value.min(65535) as i32
        })
    }
}

const PLAIN_CINEMA: CinemaCase = CinemaCase {
    name: "",
    profile: "cinema2k",
    size: (999, 317),
    noise: 30000,
    ratio: None,
    sop: false,
    plt: false,
};

#[test]
fn cinema_frames_of_any_size_are_the_same_from_rows_and_from_16_bit_samples() {
    let cases = vec![
        CinemaCase {
            name: "2k noisy",
            size: (1024, 540),
            noise: 20000,
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "2k smooth",
            size: (1024, 540),
            noise: 0,
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "2k odd size",
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "4k noisy",
            profile: "cinema4k",
            size: (1500, 800),
            noise: 20000,
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "4k odd size",
            profile: "cinema4k",
            size: (1283, 611),
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "2k ratio 10",
            size: (1024, 540),
            noise: 20000,
            ratio: Some(10.0),
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "4k ratio 10 under the limit",
            profile: "cinema4k",
            size: (1500, 800),
            noise: 20000,
            ratio: Some(10.0),
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "4k odd size sop",
            profile: "cinema4k",
            size: (1283, 611),
            sop: true,
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "2k odd size plt",
            plt: true,
            ..PLAIN_CINEMA
        },
        CinemaCase {
            name: "4k odd size plt",
            profile: "cinema4k",
            size: (1283, 611),
            plt: true,
            ..PLAIN_CINEMA
        },
    ];
    on_threads_of_their_own(cases, |case| {
        let name = case.name;
        let deep = case.deep_frame();
        let frame = picture(case.size, 3, 12, |c, x, y| {
            let sample = deep.components[c as usize].data[(y * case.size.0 + x) as usize];
            ((sample + 8) >> 4).min(4095)
        });
        let profile = Profile {
            fps: Some(24.0),
            ..Profile::parse(case.profile).unwrap()
        };
        let mut options = Options::default();
        profile.apply(&mut options, &frame);
        options.sop = case.sop;
        options.plt = case.plt;
        let limit = profile.frame_bytes().unwrap();
        if let Some(ratio) = case.ratio {
            options.layers = vec![Layer::Ratio(ratio)];
            options.max_bytes = Some(limit as u64);
        }
        let file = profile::encode(&frame, &options, &profile).unwrap();
        let limit = case
            .ratio
            .map_or(limit, |r| limit.min(raw_bytes(&frame) / r));
        assert!(file.len() as f64 <= limit, "{name}: {} bytes", file.len());
        let report = profile::check(&file, Some(profile)).unwrap();
        assert!(report.violations.is_empty(), "{name}: {report:?}");
        let quality = signal_to_noise(&frame, &decode(&file));
        assert!(quality > 30.0, "{name}: {quality} dB");

        let mut rows = Loaded::new(frame.clone(), Samples::Int);
        let mut from_rows = Vec::new();
        profile::encode_rows_to(&mut rows, &options, &profile, None, &mut from_rows).unwrap();
        assert!(from_rows == file, "{name}: rows give other bytes");
        options.target_bits = Some(12);
        let from_deep = profile::encode(&deep, &options, &profile).unwrap();
        assert!(from_deep == file, "{name}: 16-bit samples give other bytes");
    });
}

#[test]
fn a_ratio_the_whole_stream_fits_loses_no_sample() {
    let steps = [(37, 11, 0), (5, 71, 0), (13, 29, 7)];
    let image = picture((64, 48), 3, 12, |c, x, y| {
        let (across, down, first) = steps[c as usize];
        ((x * across + y * down + first) % 4096) as i32
    });
    for ratio in [1.0, 1.5, 3.0] {
        let options = Options {
            levels: 2,
            block: (5, 5),
            mct: Some(false),
            layers: vec![Layer::Ratio(ratio)],
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        assert_eq!(largest_error(&image, &decode(&file)), 0, "ratio {ratio}");
    }
}

#[test]
fn a_quality_target_is_met_on_a_noisy_texture() {
    let mut noise = 12345u32;
    let image = picture((256, 256), 1, 8, |_, x, y| {
        noise = noise.wrapping_mul(1_103_515_245).wrapping_add(12345);
        let wave = (f64::from(x) / 7.0).sin() * (f64::from(y) / 11.0).cos();
        let sample = 128.0 + 60.0 * wave + f64::from((noise >> 16) & 31) - 16.0;
        sample.clamp(0.0, 255.0).round() as i32
    });
    let options = Options {
        reversible: false,
        layers: vec![Layer::Psnr(40.0)],
        ..Options::default()
    };
    let quality = signal_to_noise(&image, &decode(&encode::encode(&image, &options).unwrap()));
    assert!((quality - 40.0).abs() <= 1.5, "{quality} dB");
}

#[test]
fn the_last_layer_reaches_its_ratio_however_close_the_layer_before_is() {
    let mut state = 0x9E37_79B9;
    let image = picture((1024, 1024), 3, 8, |c, x, y| {
        let (x, y, c) = (f64::from(x), f64::from(y), f64::from(c));
        let smooth = 60.0 * ((x + 40.0 * c) / 37.0).sin() * ((y - 25.0 * c) / 53.0).cos();
        let amplitude = 40.0 * x / 1024.0 * y / 1024.0;
        let noise = (f64::from(xorshift(&mut state) & 255) - 127.5) / 127.5;
        let sample = 128.0 + smooth + noise * amplitude;
        sample.round().clamp(0.0, 255.0) as i32
    });
    let every_octave = [
        362.0, 256.0, 181.0, 128.0, 90.0, 64.0, 45.0, 32.0, 22.0, 16.0, 11.0, 8.0,
    ];
    let ratios: [&[f64]; 5] = [
        &[8.0],
        &[16.0, 8.0],
        &[9.0, 8.0],
        &[11.0, 8.0],
        &every_octave,
    ];
    let target = raw_bytes(&image) / 8.0;
    for ratios in ratios {
        for tiled in [false, true] {
            let mut options = Options {
                reversible: false,
                layers: ratios.iter().map(|&r| Layer::Ratio(r)).collect(),
                ..Options::default()
            };
            if tiled {
                options.tile_size = Some((512, 512));
                options.progression = Progression::Rpcl;
            }
            let size = encode::encode(&image, &options).unwrap().len() as f64;
            let what = format!("{ratios:?}, tiled {tiled}: {size} bytes for {target}");
            assert!(size <= target, "{what}");
            assert!(size >= 0.97 * target, "{what}");
        }
    }
}

#[test]
fn blank_tiles_leave_their_bytes_to_the_others() {
    let mut noise = 12345u32;
    let image = picture((512, 512), 1, 8, |_, x, _| {
        noise = noise.wrapping_mul(1_103_515_245).wrapping_add(12345);
        if x < 256 {
            0
        } else {
            (noise >> 16 & 255) as i32
        }
    });
    let options = Options {
        reversible: false,
        tile_size: Some((128, 128)),
        layers: vec![Layer::Ratio(8.0)],
        ..Options::default()
    };
    let size = encode::encode(&image, &options).unwrap().len();
    assert!((31785..=32768).contains(&size), "{size} bytes for 32768");
}

#[test]
fn layers_of_a_flat_picture_do_not_search_forever() {
    let flat = signed(picture((256, 256), 10, 1, |_, _, _| 0));
    let options = Options {
        reversible: false,
        levels: 1,
        block: (2, 2),
        modes: BlockStyle(0x01 | 0x08 | 0x10 | 0x20),
        layers: (0..15)
            .map(|layer| Layer::Ratio(80.0 - 5.0 * f64::from(layer)))
            .collect(),
        ..Options::default()
    };
    let (sender, receiver) = std::sync::mpsc::channel();
    let source = flat.clone();
    std::thread::spawn(move || sender.send(encode::encode(&source, &options)));
    let file = receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("the encode ends within ten seconds")
        .unwrap();
    assert!(decode(&file) == flat, "the picture is no longer flat");
}

fn hash_noise() -> Image {
    picture((128, 128), 3, 8, |c, x, y| {
        let mut n = c.wrapping_mul(0x9E37_79B9)
            ^ x.wrapping_mul(747_796_405)
            ^ y.wrapping_mul(2_891_336_453);
        n ^= n >> 16;
        n = n.wrapping_mul(0x7FEB_352D);
        n ^= n >> 15;
        (n & 255) as i32
    })
}

fn sized_by(ratios: &[f64]) -> Options {
    let layer = |&ratio: &f64| match ratio {
        0.0 => Layer::All,
        _ => Layer::Ratio(ratio),
    };
    Options {
        levels: 3,
        block: (5, 5),
        layers: ratios.iter().map(layer).collect(),
        ..Options::default()
    }
}

#[test]
fn a_large_colour_profile_leaves_the_picture_its_ratio() {
    let image = hash_noise();
    let cases: [(&[f64], Option<u32>, usize); 5] = [
        (&[40.0, 4.0], None, 8000),
        (&[40.0, 4.0], Some(64), 8000),
        (&[80.0, 40.0, 20.0, 4.0], None, 8000),
        (&[8.0], None, 2500),
        (&[2.5], Some(64), 9000),
    ];
    for (ratios, tile, profile_bytes) in cases {
        let what = format!("{ratios:?}, tiles of {tile:?}, {profile_bytes} byte profile");
        let icc = vec![0x5A; profile_bytes];
        let options = Options {
            reversible: false,
            tile_size: tile.map(|side| (side, side)),
            icc: Some(icc.clone()),
            ..sized_by(ratios)
        };
        let file = encode::encode_jp2(&image, &options).unwrap();
        let doc = Document::parse(&file).unwrap();
        let size = doc.codestream_bytes(&file).len() as f64;
        let target = raw_bytes(&image) / ratios.last().unwrap();
        assert!(size <= target, "{what}: {size} bytes for {target}");
        assert!(size >= 0.9 * target, "{what}: {size} bytes for {target}");
        let colour = &doc.jp2.as_ref().unwrap().layers[0].colours[0];
        assert!(
            matches!(colour, Colour::Icc { profile, .. } if file[profile.clone()] == icc),
            "{what}: the profile is not stored"
        );
        let quality = signal_to_noise(&image, &decode(&file));
        assert!(quality > 12.0, "{what}: {quality} dB");
    }
    let lossless = Options {
        icc: Some(vec![0x5A; 8000]),
        ..sized_by(&[0.0])
    };
    let file = encode::encode_jp2(&image, &lossless).unwrap();
    assert!(decode(&file) == image, "lossless with a profile");
}

#[test]
fn layers_too_small_for_their_headers_are_empty() {
    let image = hash_noise();
    let small = [Layer::Bytes(1), Layer::Bytes(2), Layer::Bytes(3)];
    for (empty, last) in [(3, Layer::Ratio(4.0)), (1, Layer::All)] {
        let mut layers = small[..empty].to_vec();
        layers.push(last);
        let options = Options {
            reversible: false,
            layers,
            ..sized_by(&[])
        };
        let file = encode::encode(&image, &options).unwrap();
        let first = decode_layers(&file, Some(1));
        for layers in 2..=empty as u16 {
            let same = decode_layers(&file, Some(layers)) == first;
            assert!(same, "{last:?}: layer {layers} has data");
        }
        assert!(decode(&file) != first, "{last:?}: the last layer is empty");
    }
}

struct Shapes {
    gradient: Image,
    noise: u32,
}

impl Shapes {
    fn new() -> Shapes {
        Shapes {
            gradient: picture((1024, 1024), 3, 8, |c, x, y| {
                let gradient = (x * 255 / 1023 + y * 255 / 1023) / 2;
                (gradient + c * 16).min(255) as i32
            }),
            noise: 0x9e37_79b9,
        }
    }

    fn pixels(mut self, mut change: impl FnMut(&mut u32, u32, u32, i32) -> i32) -> Image {
        let highest = (1 << self.gradient.components[0].precision) - 1;
        for i in 0..1024 * 1024 {
            for component in &mut self.gradient.components {
                let sample = &mut component.data[i as usize];
                let changed = change(&mut self.noise, i % 1024, i / 1024, *sample);
                *sample = changed.clamp(0, highest);
            }
        }
        self.gradient
    }

    fn noise_rectangle() -> Image {
        Shapes::new().pixels(|noise, x, y, sample| match x >= 512 && y >= 512 {
            true => (xorshift(noise) & 255) as i32,
            false => sample,
        })
    }

    fn faint_noise() -> Image {
        Shapes::new().pixels(|noise, _, _, sample| sample + (xorshift(noise) % 5) as i32 - 2)
    }

    fn hard_edges() -> Image {
        let discs_and_bars = picture((1024, 1024), 3, 12, |c, x, y| {
            let (c, x, y) = (f64::from(c), f64::from(x), f64::from(y));
            let across = x - 1024.0 * (0.3 + 0.2 * c);
            let down = y - 1024.0 * (0.6 - 0.15 * c);
            let radius = 1024.0 * (0.18 + 0.05 * c);
            let background = (4095.0 * (0.15 + 0.1 * c)) as i32;
            let is_in_disc = across * across + down * down < radius * radius;
            let is_in_bar = y > 102.4 && y < 204.8 && x > 102.4 * (c + 1.0);
            match is_in_disc || is_in_bar {
                true => 4095 - background,
                false => background,
            }
        });
        let shapes = Shapes {
            gradient: discs_and_bars,
            ..Shapes::new()
        };
        shapes.pixels(|noise, _, _, sample| sample + (xorshift(noise) % 33) as i32 - 16)
    }
}

#[test]
fn coding_only_the_passes_a_ratio_needs_loses_no_quality() {
    let pictures = [
        ("noise rectangle", Shapes::noise_rectangle(), 40.0),
        ("faint noise", Shapes::faint_noise(), 20.0),
        ("hard edges", Shapes::hard_edges(), 60.0),
    ];
    for (name, image, ratio) in &pictures {
        let target = raw_bytes(image) / ratio;
        let rated = Options {
            reversible: false,
            layers: vec![Layer::Ratio(*ratio)],
            ..Options::default()
        };
        let every_pass = Options {
            layers: vec![Layer::Ratio(*ratio), Layer::All],
            ..rated.clone()
        };
        let whole = encode::encode(image, &every_pass).unwrap();
        let reference = signal_to_noise(image, &decode_layers(&whole, Some(1)));
        let ways = [
            ("one pass", rated.clone()),
            (
                "two passes",
                Options {
                    repeatable: true,
                    ..rated.clone()
                },
            ),
            (
                "2% tolerance",
                Options {
                    rate_tolerance: 0.02,
                    ..rated
                },
            ),
        ];
        for (way, options) in ways {
            let file = encode::encode(image, &options).unwrap();
            let size = file.len() as f64;
            assert!(size <= target, "{name}, {way}: {size} bytes for {target}");
            let quality = signal_to_noise(image, &decode(&file));
            assert!(
                quality > reference - 0.25,
                "{name}, {way}: {quality} dB, {reference} dB with every pass"
            );
        }
    }
}

#[test]
fn frames_coded_side_by_side_match_frames_coded_alone() {
    let options = Options {
        reversible: false,
        layers: vec![Layer::Ratio(30.0)],
        rate_tolerance: 0.3,
        ..Options::default()
    };
    let save = |image: &Image| encode::encode(image, &options).unwrap();
    let frames: Vec<(u32, Image, Vec<u8>)> = (0..8)
        .map(|number| {
            let frame = film_frame(3, number);
            let alone = save(&frame);
            (number, frame, alone)
        })
        .collect();
    on_threads_of_their_own(frames, |(number, frame, alone)| {
        assert!(save(&frame) == alone, "frame {number}");
    });
}

#[test]
fn small_pictures_coded_in_a_rayon_loop_do_not_nest_on_one_stack() {
    thread_local! {
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }
    let image = picture((9, 9), 1, 8, |_, x, y| (x * 7 + y * 31) as i32 % 256);
    let deepest = AtomicUsize::new(0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .stack_size(64 << 20)
        .build()
        .unwrap();
    pool.install(|| {
        (0..200).into_par_iter().for_each(|_| {
            let depth = DEPTH.get() + 1;
            deepest.fetch_max(depth, Ordering::Relaxed);
            DEPTH.set(depth);
            encode::encode(&image, &Options::default()).unwrap();
            DEPTH.set(depth - 1);
        });
    });
    assert_eq!(deepest.into_inner(), 1, "encodes under way on one stack");
}

fn film_frame(count: u32, frame: u32) -> Image {
    picture((512, 256), count, 12, |c, x, y| {
        ((x * 7 + y * 3 + c * 501 + frame * 37 + x * y % 97) & 4095) as i32
    })
}

#[test]
fn ht_frames_are_marked_and_come_back_exactly() {
    let mut frames = Vec::new();
    for count in [3, 1] {
        for frame in 0..8 {
            let what = format!("{count} components, frame {frame}");
            frames.push((what, film_frame(count, frame), Vec::new()));
        }
    }
    let mut halved = film_frame(3, 0);
    for component in &mut halved.components[1..] {
        *component = picture((256, 128), 1, 12, |_, x, y| {
            component.data[(y * 512 + x) as usize]
        })
        .components
        .remove(0);
    }
    frames.push(("4:2:0".into(), halved, vec![(1, 1), (2, 2), (2, 2)]));
    for (what, image, subsampling) in frames {
        let options = Options {
            modes: HT,
            subsampling,
            ..Options::default()
        };
        let file = encode::encode_jp2(&image, &options).unwrap();
        let doc = Document::parse(&file).unwrap();
        let info = doc.info();
        assert_eq!(info.format, "jph", "{what}");
        assert!(info.ht && info.rsiz & 0x4000 != 0, "{what}: {info:?}");
        assert!(doc.decode(&file).unwrap() == image, "{what}");
    }
}

fn segments(file: &[u8], wanted: u16) -> Vec<Vec<u8>> {
    let word = |at: usize| u16::from_be_bytes([file[at], file[at + 1]]);
    let (mut at, mut found) = (2, Vec::new());
    while word(at) != markers::SOT {
        let end = at + 2 + usize::from(word(at + 2));
        if word(at) == wanted {
            found.push(file[at..end].to_vec());
        }
        at = end;
    }
    found
}

#[test]
fn quality_factor_steps_match_the_reference_encoder() {
    // openhtj2k writes these for a quality factor of 90, five levels and one guard bit
    const DEFAULT_STEPS: [u8; 37] = [
        0xff, 0x5c, 0x00, 0x23, 0x22, 0x66, 0xff, 0x66, 0xd2, 0x66, 0xd2, 0x66, 0xa5, 0x5e, 0xe8,
        0x5e, 0xe8, 0x5e, 0xca, 0x57, 0x34, 0x57, 0x34, 0x57, 0x4b, 0x40, 0xaf, 0x40, 0xaf, 0x41,
        0xc7, 0x3e, 0xc7, 0x3e, 0xc7, 0x34, 0x6d,
    ];
    const BLUE_STEPS: [u8; 38] = [
        0xff, 0x5d, 0x00, 0x24, 0x01, 0x22, 0x66, 0x64, 0x58, 0x08, 0x58, 0x08, 0x58, 0x52, 0x50,
        0xd1, 0x50, 0xd1, 0x51, 0x8f, 0x4a, 0x92, 0x4a, 0x92, 0x4c, 0x8c, 0x46, 0xe3, 0x46, 0xe3,
        0x3a, 0x7a, 0x34, 0x88, 0x34, 0x88, 0x2a, 0xe7,
    ];
    const RED_STEPS: [u8; 38] = [
        0xff, 0x5d, 0x00, 0x24, 0x02, 0x22, 0x58, 0x41, 0x58, 0x66, 0x58, 0x66, 0x58, 0x98, 0x51,
        0x03, 0x51, 0x03, 0x51, 0x8d, 0x4a, 0x5d, 0x4a, 0x5d, 0x4b, 0xc7, 0x45, 0x85, 0x45, 0x85,
        0x38, 0xc2, 0x31, 0xef, 0x31, 0xef, 0x36, 0xbf,
    ];
    let image = picture((64, 64), 3, 8, |c, x, y| {
        ((x * 3 + y * 5 + c * 50) & 255) as i32
    });
    let options = Options {
        reversible: false,
        qfactor: Some(90.0),
        guard_bits: 1,
        ..Options::default()
    };
    let file = encode::encode(&image, &options).unwrap();
    assert_eq!(segments(&file, markers::QCD), [DEFAULT_STEPS]);
    assert_eq!(segments(&file, markers::QCC), [BLUE_STEPS, RED_STEPS]);
}

#[test]
fn lossless_pictures_of_any_depth_come_back_exactly() {
    struct Case {
        precision: u8,
        is_signed: bool,
        count: u32,
        tile_size: Option<(u32, u32)>,
        modes: BlockStyle,
    }
    let grey = Case {
        precision: 12,
        is_signed: false,
        count: 1,
        tile_size: None,
        modes: BlockStyle(0),
    };
    let tile_size = Some((31, 23));
    let cases = [
        Case { ..grey },
        Case {
            is_signed: true,
            ..grey
        },
        Case { tile_size, ..grey },
        Case {
            precision: 11,
            count: 3,
            ..grey
        },
        Case { modes: HT, ..grey },
        Case {
            precision: 15,
            tile_size,
            ..grey
        },
        Case {
            precision: 16,
            is_signed: true,
            ..grey
        },
        Case {
            precision: 16,
            ..grey
        },
    ];
    for case in cases {
        let range = 1u32 << case.precision;
        let middle = if case.is_signed { range / 2 } else { 0 };
        let mut image = picture((67, 49), case.count, case.precision, |c, x, y| {
            let hash = x
                .wrapping_mul(2_654_435_761)
                .wrapping_add(y.wrapping_mul(2_246_822_519))
                .wrapping_add(c.wrapping_mul(3_266_489_917));
            (hash % range) as i32 - middle as i32
        });
        if case.is_signed {
            image = signed(image);
        }
        let options = Options {
            tile_size: case.tile_size,
            modes: case.modes,
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        assert!(
            decode(&file) == image,
            "{} bits, signed {}, {} components, tiles {:?}, {:?}",
            case.precision,
            case.is_signed,
            case.count,
            case.tile_size,
            case.modes
        );
    }
}

fn analysis_53(line: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let half = line.len() / 2;
    let high: Vec<f64> = (0..half)
        .map(|k| line[2 * k + 1] - (line[2 * k] + line[2 * (k + 1).min(half - 1)]) / 2.0)
        .collect();
    let low = (0..half)
        .map(|k| line[2 * k] + (high[k.saturating_sub(1)] + high[k]) / 4.0)
        .collect();
    (low, high)
}

fn deepest_weights(size: usize, levels: u8, is_high: bool) -> Vec<Vec<f64>> {
    let responses: Vec<Vec<f64>> = (0..size)
        .map(|position| {
            let mut line = vec![0.0; size];
            line[position] = 1.0;
            for _ in 1..levels {
                line = analysis_53(&line).0;
            }
            let (low, high) = analysis_53(&line);
            if is_high { high } else { low }
        })
        .collect();
    (0..responses[0].len())
        .map(|coefficient| responses.iter().map(|r| r[coefficient]).collect())
        .collect()
}

fn signs(weights: &[f64]) -> Vec<bool> {
    weights.iter().map(|&weight| weight >= 0.0).collect()
}

fn largest_coefficient_signs(size: usize, levels: u8) -> Vec<bool> {
    let gain = |weights: &[f64]| weights.iter().map(|weight| weight.abs()).sum::<f64>();
    let weights = deepest_weights(size, levels, true);
    let largest = weights.iter().max_by(|a, b| gain(a).total_cmp(&gain(b)));
    signs(largest.unwrap())
}

fn largest_coefficients(precision: u8, count: u32, levels: u8) -> Image {
    let is_positive = largest_coefficient_signs(512, levels);
    let highest = (1 << precision) - 1;
    picture((512, 512), count, precision, |c, x, y| {
        let is_positive = is_positive[x as usize] == is_positive[y as usize];
        // the blue difference is largest where blue and green are at opposite ends
        let is_bright = match (count, c) {
            (3, 0) => return 1 << (precision - 1),
            (3, 1) => !is_positive,
            _ => is_positive,
        };
        if is_bright { highest } else { 0 }
    })
}

#[test]
fn the_largest_wavelet_coefficients_of_every_depth_come_back_exactly() {
    let cases = vec![
        (13, 1, 5),
        (14, 1, 5),
        (12, 3, 5),
        (13, 3, 5),
        (12, 1, 6),
        (13, 1, 6),
        (11, 3, 6),
        (12, 3, 6),
    ];
    on_threads_of_their_own(cases, |(precision, count, levels)| {
        let image = largest_coefficients(precision, count, levels);
        let options = Options {
            levels,
            guard_bits: 3,
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        let what = format!("{precision} bits, {count} components, {levels} levels");
        assert!(decode(&file) == image, "{what}");
    });
}

#[test]
fn a_tile_with_more_levels_than_the_main_header_comes_back_exactly() {
    for precision in [12, 13] {
        let image = largest_coefficients(precision, 1, 6);
        let options = Options {
            levels: 5,
            guard_bits: 3,
            overrides: vec![Override {
                tile: Some(0),
                component: None,
                coding: Coding {
                    levels: Some(6),
                    ..Coding::default()
                },
            }],
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        let parsed = Codestream::parse(&file).unwrap();
        let of_tile = parsed.tile_parts[0].header.cod.as_ref().unwrap();
        assert_eq!(parsed.main.cod.as_ref().unwrap().coding.levels, 5);
        assert_eq!(of_tile.coding.levels, 6);
        assert!(decode(&file) == image, "{precision} bits");
    }
}

#[test]
fn the_largest_colour_differences_of_12_bits_come_back_exactly() {
    const LEVELS: u8 = 5;
    let mut patterns = vec![vec![true; 128]];
    for levels in 1..=LEVELS {
        for is_high in [false, true] {
            let weights = deepest_weights(128, levels, is_high);
            patterns.push(signs(&weights[weights.len() / 2]));
        }
    }
    let count = patterns.len();
    let brightness = [
        [true, false, true],
        [true, true, true],
        [false, false, true],
    ];
    let pairs = (0..count * count).collect();
    on_threads_of_their_own(pairs, |pair: usize| {
        let (rows, columns) = (&patterns[pair / count], &patterns[pair % count]);
        for bright in brightness {
            let image = picture((128, 128), 3, 12, |c, x, y| {
                let is_positive = rows[y as usize] == columns[x as usize];
                if is_positive == bright[c as usize] {
                    4095
                } else {
                    0
                }
            });
            let options = Options {
                levels: LEVELS,
                ..Options::default()
            };
            let file = encode::encode(&image, &options).unwrap();
            let what = format!("rows {}, columns {}", pair / count, pair % count);
            assert!(decode(&file) == image, "{what}, {bright:?}");
        }
    });
}

#[test]
fn rows_of_every_length_come_back_exactly() {
    on_threads_of_their_own((2..=300u32).collect(), |width| {
        let image = picture((width, width.min(16)), 1, 8, |_, x, y| {
            let hash = x
                .wrapping_mul(2_654_435_761)
                .wrapping_add(y.wrapping_mul(40503));
            (hash >> 7 & 255) as i32
        });
        let options = Options {
            levels: 1,
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        assert!(decode(&file) == image, "{width} columns");
    });
}

#[test]
fn deep_signed_tiles_come_back_exactly_and_stay_in_range_when_reduced() {
    const LOWEST: i32 = -8192;
    const HIGHEST: i32 = 8191;
    let image = signed(picture((900, 300), 1, 14, |_, x, y| {
        if x < 450 {
            return match (x / 8 + y / 8) % 2 {
                0 => LOWEST,
                _ => HIGHEST,
            };
        }
        let noise = x
            .wrapping_mul(2_654_435_761)
            .wrapping_add(y.wrapping_mul(40503));
        LOWEST + ((noise >> 7) % 16384) as i32
    }));
    let options = Options {
        levels: 4,
        origin: (3, 5),
        tile_origin: (1, 3),
        tile_size: Some((320, 96)),
        ..Options::default()
    };
    let file = encode::encode(&image, &options).unwrap();
    let doc = Document::parse(&file).unwrap();
    for threads in [1, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let whole = pool.install(|| doc.decode(&file)).unwrap();
        assert!(whole == image, "{threads} threads");
        for reduce in 1..=4 {
            let small = pool.install(|| doc.decode_reduced(&file, reduce)).unwrap();
            let samples = &small.components[0].data;
            let (lowest, highest) = (samples.iter().min(), samples.iter().max());
            assert!(
                lowest >= Some(&LOWEST) && highest <= Some(&HIGHEST),
                "{threads} threads, reduced by {reduce}: {lowest:?} to {highest:?}"
            );
        }
    }
}

#[test]
fn stripes_and_checkerboards_survive_the_irreversible_wavelet() {
    type Pattern = fn(u32, u32) -> u32;
    let patterns: [(&str, Pattern); 4] = [
        ("one sample stripes", |x, _| x),
        ("vertical stripes", |x, _| x / 4),
        ("horizontal stripes", |_, y| y / 4),
        ("checkerboard", |x, y| x / 4 + y / 4),
    ];
    let sizes = [
        ((1024, 64), 1),
        ((1023, 63), 1),
        ((1024, 64), 5),
        ((1023, 63), 5),
        ((257, 3), 7),
        ((3, 257), 7),
    ];
    for (name, pattern) in patterns {
        for (precision, allowed) in [(8, 2), (10, 5), (12, 2), (16, 2)] {
            for (size, levels) in sizes {
                for count in [1, 3] {
                    let highest = (1 << precision) - 1;
                    let image = picture(size, count, precision, |c, x, y| {
                        match pattern(x + c, y) % 2 {
                            0 => highest / 4,
                            _ => highest * 3 / 4,
                        }
                    });
                    let options = Options {
                        reversible: false,
                        levels,
                        step: one_sample_step(precision),
                        ..Options::default()
                    };
                    let file = encode::encode(&image, &options).unwrap();
                    let error = largest_error(&image, &decode(&file));
                    let what = format!(
                        "{name}, {precision} bits, {size:?}, {levels} levels, {count} components"
                    );
                    assert!(error <= allowed, "{what}: off by {error}");
                }
            }
        }
    }
}

#[test]
fn short_tiles_come_back_exactly_every_time() {
    for height in [31, 61, 64, 65, 66, 67, 68, 69, 75, 91] {
        let image = picture((61, height), 3, 8, |c, x, y| {
            ((x * 7 + y * 13 + c * 53 + ((x ^ y) & 31) * 3) & 255) as i32
        });
        let options = Options {
            tile_size: Some((14, 15)),
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        for run in 1..=3 {
            assert!(decode(&file) == image, "{height} rows, decode {run}");
        }
    }
}

#[test]
fn tiles_of_a_few_rows_or_columns_are_as_close_as_whole_ones() {
    for precision in [8, 12, 16] {
        for tile in [15, 16] {
            let error = |size: (u32, u32)| {
                let image = picture(size, 1, precision, |_, x, y| {
                    let phase = (x * 3 + y * 5) & 511;
                    (phase.min(511 - phase) << (precision - 8)) as i32
                });
                let options = Options {
                    reversible: false,
                    tile_size: Some((tile, tile)),
                    step: one_sample_step(precision),
                    ..Options::default()
                };
                largest_error(&image, &decode(&encode::encode(&image, &options).unwrap()))
            };
            let allowed = (2 * error((4 * tile, 4 * tile))).max(8);
            let mut sizes = vec![(tile + 1, tile + 1)];
            for extra in 1..=4 {
                sizes.extend([(4 * tile, tile + extra), (tile + extra, 4 * tile)]);
            }
            for size in sizes {
                let error = error(size);
                assert!(
                    error <= allowed,
                    "{size:?}, tiles of {tile}, {precision} bits: off by {error}, {allowed} allowed"
                );
            }
        }
    }
}

#[test]
fn noise_at_every_small_size_and_origin_survives_both_wavelets() {
    let every_depth: &[u8] = &[8, 10, 12];
    let mut geometries = vec![
        ((3, 5), (61, 69), 5, every_depth),
        ((0, 0), (2048, 1080), 5, &[8, 12]),
        ((0, 0), (4096, 2160), 6, &[10]),
    ];
    for levels in 1..=3 {
        for offset in 0..4 {
            for i in 0..81 {
                let (origin, size) = ((offset, offset * 3 % 4), (i % 9 + 1, i / 9 + 1));
                geometries.push((origin, size, levels, every_depth));
            }
        }
    }
    on_threads_of_their_own(geometries, |(origin, size, levels, depths)| {
        let what = format!("{size:?} at {origin:?}, {levels} levels");
        let noise = |precision: u8| {
            let mut state = u64::from(size.0 * 10 + size.1);
            picture(size, 1, precision, |_, _, _| {
                (congruential(&mut state) % (1 << precision)) as i32
            })
        };
        let round_trip = |image: &Image, reversible: bool, step: Option<f64>| {
            let options = Options {
                reversible,
                step,
                levels,
                origin,
                ..Options::default()
            };
            decode(&encode::encode(image, &options).unwrap())
        };
        let image = noise(8);
        assert!(round_trip(&image, true, None) == image, "{what}, 5/3");
        for &precision in depths {
            let image = noise(precision);
            for (finer, allowed) in [(0, 2), (6, 0)] {
                let step = one_sample_step(precision + finer);
                let error = largest_error(&image, &round_trip(&image, false, step));
                assert!(
                    error <= allowed,
                    "{what}, {precision} bits in steps of 2^-{finer}: off by {error}"
                );
            }
        }
    });
}

#[test]
fn the_irreversible_colour_transform_keeps_every_12_bit_colour() {
    let round_trip = |image: &Image, what: &str| {
        let options = Options {
            reversible: false,
            levels: 0,
            mct: Some(true),
            step: one_sample_step(16),
            ..Options::default()
        };
        let decoded = decode(&encode::encode(image, &options).unwrap());
        assert_eq!(largest_error(image, &decoded), 0, "{what}");
    };
    let mut state = 1;
    let noise = picture((4096, 256), 3, 12, |_, _, _| {
        (congruential(&mut state) % 4096) as i32
    });
    round_trip(&noise, "noise");
    let extremes = [0, 1, 2047, 2048, 4095];
    for width in 1..=67 {
        let image = picture((width, 1), 3, 12, |c, x, _| {
            extremes[((x + width) / 5u32.pow(c) % 5) as usize]
        });
        round_trip(&image, &format!("{width} columns"));
    }
}

#[derive(Clone)]
struct Layout {
    name: &'static str,
    size: (u32, u32),
    count: u32,
    precision: u8,
    ratio: Option<f64>,
    options: Options,
}

fn halved_precincts(side: u8, levels: u8) -> Vec<(u8, u8)> {
    (0..=levels)
        .map(|k| side.saturating_sub(k))
        .map(|side| (side, side))
        .collect()
}

fn split_progression(split: u8, count: u32) -> Vec<PocEntry> {
    let first = PocEntry {
        resolution_start: 0,
        component_start: 0,
        layer_end: 1,
        resolution_end: split,
        component_end: count as u16,
        progression: Progression::Rpcl,
    };
    let rest = PocEntry {
        resolution_start: split,
        resolution_end: 6,
        ..first
    };
    vec![first, rest]
}

fn layouts() -> Vec<Layout> {
    let lossy = Options {
        reversible: false,
        tlm: true,
        ..Options::default()
    };
    let lossless = Options {
        tlm: true,
        ..Options::default()
    };
    let small_blocks = Options {
        block: (5, 5),
        ..lossy.clone()
    };
    let rpcl_precincts = Options {
        levels: 4,
        progression: Progression::Rpcl,
        precincts: halved_precincts(7, 4),
        ..small_blocks.clone()
    };
    let by_component = Options {
        progression: Progression::Cprl,
        precincts: halved_precincts(6, 5),
        tile_parts: Some(TilePartSplit::Component),
        ..small_blocks.clone()
    };
    let changes = Options {
        progression: Progression::Rpcl,
        poc: split_progression(3, 3),
        ..lossy.clone()
    };
    let rlcp = Options {
        levels: 3,
        progression: Progression::Rlcp,
        ..lossy.clone()
    };
    let large = (1001, 733);
    let layout = |name, size, precision, ratio: f64, options: &Options| Layout {
        name,
        size,
        count: 3,
        precision,
        ratio: (ratio > 0.0).then_some(ratio),
        options: options.clone(),
    };
    let tiled = |side: u32, options: &Options| Options {
        tile_size: Some((side, side)),
        ..options.clone()
    };
    let with_plt = |options: &Options| Options {
        plt: true,
        ..options.clone()
    };
    let without_mct = Options {
        mct: Some(false),
        ..small_blocks.clone()
    };
    let grey = |layout: Layout| Layout { count: 1, ..layout };
    let exact = |options: &Options| Options {
        reversible: true,
        ..options.clone()
    };
    let changes_by_tile = Options {
        tile_poc: (1..6).map(|tile| (tile, split_progression(2, 3))).collect(),
        ..tiled(256, &changes)
    };
    vec![
        layout("rgb 8 bit", large, 8, 24.0, &lossy),
        layout("rpcl precincts", (777, 515), 12, 10.0, &rpcl_precincts),
        layout(
            "rgb 16 bit pcrl",
            (640, 480),
            16,
            20.0,
            &Options {
                progression: Progression::Pcrl,
                ..lossy.clone()
            },
        ),
        grey(layout("grey 12 bit rlcp", (999, 317), 12, 8.0, &rlcp)),
        grey(layout("grey 8 bit rlcp", (999, 317), 8, 8.0, &rlcp)),
        layout("no colour transform", (513, 389), 8, 16.0, &without_mct),
        layout("9 bit planes", (513, 389), 9, 16.0, &without_mct),
        layout("cprl by component", (800, 600), 10, 12.0, &by_component),
        layout("rpcl changes", (700, 500), 8, 20.0, &changes),
        layout(
            "two levels",
            (301, 1037),
            8,
            30.0,
            &Options {
                levels: 2,
                ..lossy.clone()
            },
        ),
        layout(
            "two layers",
            (640, 480),
            8,
            20.0,
            &Options {
                layers: vec![Layer::Ratio(40.0), Layer::Ratio(20.0)],
                ..lossy.clone()
            },
        ),
        layout(
            "sop",
            (640, 480),
            8,
            20.0,
            &Options {
                sop: true,
                ..lossy.clone()
            },
        ),
        layout("tiled", (640, 480), 8, 20.0, &tiled(256, &lossy)),
        layout("partial tiles", large, 8, 24.0, &tiled(300, &lossy)),
        layout(
            "tiled cprl by component",
            (800, 600),
            10,
            12.0,
            &tiled(300, &by_component),
        ),
        layout(
            "tiled rpcl changes",
            (700, 500),
            8,
            20.0,
            &tiled(256, &changes),
        ),
        layout(
            "changes that differ by tile",
            (700, 500),
            8,
            20.0,
            &changes_by_tile,
        ),
        layout(
            "one sample precincts",
            (640, 480),
            8,
            0.0,
            &Options {
                precincts: halved_precincts(3, 5),
                ..lossy.clone()
            },
        ),
        layout("plt", (777, 515), 12, 10.0, &with_plt(&rpcl_precincts)),
        layout(
            "tiled plt by component",
            large,
            10,
            12.0,
            &with_plt(&tiled(300, &by_component)),
        ),
        layout(
            "tiled plt with changes",
            (700, 500),
            8,
            20.0,
            &with_plt(&tiled(256, &changes)),
        ),
        layout(
            "plt of several segments",
            (1024, 512),
            8,
            0.0,
            &Options {
                levels: 3,
                precincts: halved_precincts(3, 3),
                plt: true,
                ..lossy.clone()
            },
        ),
        grey(layout(
            "small tiles",
            (200, 150),
            12,
            16.0,
            &Options {
                levels: 3,
                ..tiled(40, &small_blocks)
            },
        )),
        layout("two columns", (2, 300), 8, 4.0, &lossy),
        layout("two rows", (300, 2), 8, 4.0, &lossy),
        layout("odd and tiny", (5, 3), 8, 0.0, &lossy),
        layout("rgb 12 bit", (640, 480), 12, 20.0, &lossy),
        layout("no ratio", large, 8, 0.0, &lossy),
        grey(layout("no ratio, grey 16 bit", (999, 317), 16, 0.0, &rlcp)),
        layout("no ratio, precincts", (777, 515), 10, 0.0, &rpcl_precincts),
        layout("no ratio, changes", (700, 500), 8, 0.0, &changes),
        layout(
            "no ratio, tiled plt by component",
            large,
            10,
            0.0,
            &with_plt(&tiled(300, &by_component)),
        ),
        layout(
            "no ratio, tiled plt with changes",
            (700, 500),
            8,
            0.0,
            &with_plt(&tiled(256, &changes)),
        ),
        layout("lossless", large, 8, 0.0, &lossless),
        grey(layout(
            "lossless grey 16 bit",
            (999, 317),
            16,
            0.0,
            &exact(&rlcp),
        )),
        layout(
            "lossless without colour transform",
            (513, 389),
            8,
            0.0,
            &exact(&without_mct),
        ),
        layout(
            "5/3 at a ratio",
            (777, 515),
            12,
            10.0,
            &exact(&rpcl_precincts),
        ),
        layout(
            "5/3 at a ratio with changes",
            (700, 500),
            8,
            20.0,
            &exact(&changes),
        ),
        layout(
            "lossless tiled plt by component",
            large,
            12,
            0.0,
            &with_plt(&tiled(300, &exact(&by_component))),
        ),
        layout("lossless odd and tiny", (5, 3), 8, 0.0, &lossless),
        layout(
            "5/3 at a ratio, partial tiles",
            large,
            8,
            24.0,
            &tiled(300, &lossless),
        ),
    ]
}

#[test]
fn every_layout_is_the_same_from_rows_and_keeps_its_ratio() {
    on_threads_of_their_own(layouts(), |layout| {
        let Layout {
            name,
            size,
            count,
            precision,
            ratio,
            mut options,
        } = layout;
        let (width, height) = (u64::from(size.0), u64::from(size.1));
        let highest = (1u64 << precision) - 1;
        let mut state = width * 7919 + height;
        let image = picture(size, count, precision, |c, x, y| {
            let (c, x, y) = (u64::from(c), u64::from(x), u64::from(y));
            let smooth = highest * x / (2 * width) + highest * y / (4 * height) + highest * c / 16;
            let span = highest * (x + 1) / (4 * width) + 1;
            (smooth + congruential(&mut state) % span).min(highest) as i32
        });
        if let (Some(ratio), 1) = (ratio, options.layers.len()) {
            options.layers = vec![Layer::Ratio(ratio)];
        }
        let file = encode::encode(&image, &options).unwrap();
        let mut rows = Loaded::new(image.clone(), Samples::Int);
        let from_rows = encode::encode_rows(&mut rows, &options).unwrap();
        assert!(from_rows == file, "{name}: rows give other bytes");
        let decoded = decode(&file);
        let Some(ratio) = ratio else {
            let error = largest_error(&image, &decoded);
            let step = 1 << precision.saturating_sub(12);
            let allowed = if options.reversible { 0 } else { 5 * step };
            assert!(error <= allowed, "{name}: off by {error}");
            return;
        };
        let (bytes, target) = (file.len() as f64, raw_bytes(&image) / ratio);
        assert!(bytes <= target, "{name}: {bytes} bytes for {target}");
        let quality = signal_to_noise(&image, &decoded);
        assert!(quality > 25.0, "{name}: {quality} dB");
    });
}

struct EndsEarly {
    rows: Loaded,
    layout: Vec<Component>,
}

impl RowSource for EndsEarly {
    fn layout(&self) -> &[Component] {
        &self.layout
    }

    fn samples(&self) -> Samples {
        Samples::Int
    }

    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> excalibur::Result<u32> {
        self.rows.read(c, rows, out)
    }
}

#[test]
fn rows_that_end_before_the_picture_does_are_an_error() {
    let short = picture((64, 31), 1, 8, |_, x, y| ((x * y) & 255) as i32);
    let mut layout = short.clone().components;
    layout[0].height = 32;
    layout[0].data.clear();
    for layer in [Layer::All, Layer::Ratio(10.0)] {
        let mut source = EndsEarly {
            rows: Loaded::new(short.clone(), Samples::Int),
            layout: layout.clone(),
        };
        let options = Options {
            reversible: false,
            layers: vec![layer],
            ..Options::default()
        };
        let saved = encode::encode_rows(&mut source, &options);
        assert!(saved.is_err(), "{layer:?}: 31 of 32 rows were enough");
    }
}
