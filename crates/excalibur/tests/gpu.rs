#![cfg(feature = "gpu")]

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use excalibur::decode::{Component, Image};
use excalibur::encode::{Layer, Options};
use excalibur::gpu::{
    DecodeColour, DecodeQueue, Device, FrameShape, Picture, Plane, Settings, Source,
};
use excalibur::profile::{self, Profile};

const WIDTH: u32 = 1998;
const HEIGHT: u32 = 1080;

fn one_at_a_time() -> MutexGuard<'static, ()> {
    // the plugin has one batch in a process
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn device() -> Device {
    let path = PathBuf::from(std::env::var_os("EXCALIBUR_GPU_PLUGIN").expect("names the plugin"));
    Device::open(&path, Settings::default(), |level, message| {
        eprintln!("{level:?}: {message}")
    })
    .unwrap()
}

fn picture(seed: u32) -> Image {
    picture_of_size(seed, WIDTH, HEIGHT)
}

fn picture_of_size(seed: u32, width: u32, height: u32) -> Image {
    let mut noise = seed;
    let mut plane = |c: u32| Component {
        width,
        height,
        precision: 12,
        signed: false,
        data: (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                noise = noise.wrapping_mul(1103515245).wrapping_add(12345);
                let wave = (x / (9.0 + c as f32)).sin() * (y / 23.0 + seed as f32).cos();
                (2048.0 + 1200.0 * wave) as i32 + ((noise >> 16) & 127) as i32
            })
            .collect(),
    };
    Image {
        components: (0..3).map(&mut plane).collect(),
    }
}

fn interleaved(image: &Image) -> Vec<u8> {
    let planes = &image.components;
    (0..planes[0].data.len())
        .flat_map(|i| [0, 1, 2].map(|c| planes[c].data[i] as u16))
        .flat_map(u16::to_le_bytes)
        .collect()
}

fn encode_on_device(
    images: &[Image],
    options: &Options,
    profile: Option<&Profile>,
) -> Vec<Vec<u8>> {
    let shape = FrameShape {
        width: WIDTH,
        height: HEIGHT,
        source: Source::Rgb16,
        source_precision: 12,
        precision: 12,
        xyz_source_gamma: None,
    };
    let frames = Arc::new(Mutex::new(vec![None; images.len()]));
    let finished = frames.clone();
    let batch = device()
        .begin_batch(shape, options, profile, move |frame, codestream| {
            finished.lock().unwrap()[frame] = Some(codestream);
        })
        .unwrap()
        .expect("the plugin takes this shape");
    for (frame, image) in images.iter().enumerate() {
        let data = interleaved(image);
        let stride = WIDTH as usize * 6;
        batch
            .submit(
                frame,
                &[Plane {
                    data: &data,
                    stride,
                }],
            )
            .unwrap();
    }
    batch.end().unwrap();
    let frames = std::mem::take(&mut *frames.lock().unwrap());
    frames.into_iter().map(|f| f.unwrap().unwrap()).collect()
}

fn decode(codestream: &[u8]) -> Image {
    excalibur::Document::parse(codestream)
        .unwrap()
        .decode(codestream)
        .unwrap()
}

fn psnr(image: &Image, codestream: &[u8]) -> f64 {
    let decoded = decode(codestream);
    let (mut sum, mut count) = (0.0, 0);
    for (a, b) in image.components.iter().zip(&decoded.components) {
        assert_eq!(a.data.len(), b.data.len());
        for (x, y) in a.data.iter().zip(&b.data) {
            sum += f64::from(x - y).powi(2);
        }
        count += a.data.len();
    }
    10.0 * (4095f64.powi(2) / (sum / count as f64)).log10()
}

fn cinema(image: &Image, bytes: u64) -> (Profile, Options) {
    let profile = Profile::parse("cinema2k").unwrap();
    let mut options = Options::default();
    profile.apply(&mut options, image);
    options.layers = vec![Layer::Bytes(bytes)];
    options.max_bytes = Some(bytes);
    (profile, options)
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn cinema_frames_match_the_cpu_quality() {
    let _guard = one_at_a_time();
    const BYTES: u64 = 1_200_000;
    let images: Vec<Image> = (1..=4).map(picture).collect();
    let (profile, options) = cinema(&images[0], BYTES);
    let frames = encode_on_device(&images, &options, Some(&profile));
    for (image, frame) in images.iter().zip(&frames) {
        let report = profile::check(frame, Some(profile)).unwrap();
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        let size = frame.len() as u64;
        assert!((BYTES * 98 / 100..=BYTES).contains(&size), "{size} bytes");
        let on_cpu = psnr(image, &profile::encode(image, &options, &profile).unwrap());
        let on_device = psnr(image, frame);
        eprintln!("cpu {on_cpu:.3} dB, device {on_device:.3} dB, {size} bytes");
        assert!((on_cpu - on_device).abs() < 0.3, "{on_cpu} {on_device}");
    }
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn a_quality_target_is_met() {
    let _guard = one_at_a_time();
    let image = picture(1);
    let (profile, mut options) = cinema(&image, 1_300_000);
    options.layers = vec![Layer::Psnr(36.0)];
    let frames = encode_on_device(std::slice::from_ref(&image), &options, Some(&profile));
    let reached = psnr(&image, &frames[0]);
    eprintln!("reached {reached:.3} dB in {} bytes", frames[0].len());
    assert!((35.5..37.0).contains(&reached), "{reached}");
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn reversible_frames_come_back_exactly() {
    let _guard = one_at_a_time();
    let image = picture(3);
    let mut profile = Profile::parse("imf2k-rev").unwrap();
    profile.mainlevel = 6;
    profile.fps = Some(24.0);
    let mut options = Options::default();
    profile.apply(&mut options, &image);
    options.layers = vec![Layer::All];
    let frames = encode_on_device(std::slice::from_ref(&image), &options, Some(&profile));
    let decoded = decode(&frames[0]);
    for (a, b) in image.components.iter().zip(&decoded.components) {
        assert!(a.data == b.data);
    }
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn unlimited_lossy_frames_without_a_profile_match_the_cpu_quality() {
    let _guard = one_at_a_time();
    let image = picture(2);
    let options = Options {
        reversible: false,
        levels: 2,
        block: (5, 5),
        layers: vec![Layer::All],
        ..Options::default()
    };
    let frames = encode_on_device(std::slice::from_ref(&image), &options, None);
    let on_cpu = psnr(
        &image,
        &excalibur::encode::encode(&image, &options).unwrap(),
    );
    let on_device = psnr(&image, &frames[0]);
    eprintln!("cpu {on_cpu:.3} dB, device {on_device:.3} dB");
    assert!((on_cpu - on_device).abs() < 0.3, "{on_cpu} {on_device}");
}

#[derive(Debug, Clone, PartialEq)]
enum Decoded {
    Planes(Vec<Vec<i32>>),
    Rgb8(Vec<u8>),
    Refused,
}

struct Waiting {
    codestreams: Vec<(usize, Vec<u8>)>,
    is_closed: bool,
}

struct Frames {
    waiting: Mutex<Waiting>,
    changed: Condvar,
    decoded: Mutex<Vec<Option<Decoded>>>,
}

#[derive(Clone)]
struct Queue(Arc<Frames>);

struct Frame(usize, Vec<u8>);

impl AsRef<[u8]> for Frame {
    fn as_ref(&self) -> &[u8] {
        &self.1
    }
}

impl DecodeQueue for Queue {
    type Frame = Frame;

    fn next(&self) -> Option<Frame> {
        let mut waiting = self.0.waiting.lock().unwrap();
        loop {
            if let Some((number, codestream)) = waiting.codestreams.pop() {
                return Some(Frame(number, codestream));
            }
            if waiting.is_closed {
                return None;
            }
            waiting = self.0.changed.wait(waiting).unwrap();
        }
    }

    fn finished(&self, frame: Frame, picture: Option<Picture>) {
        let decoded = match picture {
            None => Decoded::Refused,
            Some(Picture::Rgb8 {
                width,
                data,
                stride,
                ..
            }) => Decoded::Rgb8(
                data.chunks(stride)
                    .flat_map(|row| &row[..width as usize * 3])
                    .copied()
                    .collect(),
            ),
            Some(Picture::Planes {
                width,
                planes,
                stride,
                ..
            }) => Decoded::Planes(
                planes
                    .iter()
                    .map(|plane| {
                        plane
                            .chunks(stride)
                            .flat_map(|row| &row[..width as usize])
                            .copied()
                            .collect()
                    })
                    .collect(),
            ),
        };
        self.0.decoded.lock().unwrap()[frame.0] = Some(decoded);
    }
}

fn decode_on_device(codestreams: &[Vec<u8>], colour: DecodeColour) -> Vec<Decoded> {
    let queue = Queue(Arc::new(Frames {
        waiting: Mutex::new(Waiting {
            codestreams: codestreams.iter().cloned().enumerate().collect(),
            is_closed: false,
        }),
        changed: Condvar::new(),
        decoded: Mutex::new(vec![None; codestreams.len()]),
    }));
    let batch = device()
        .begin_decode(&codestreams[0], colour, queue.clone())
        .unwrap()
        .expect("the plugin decodes this shape");
    queue.0.waiting.lock().unwrap().is_closed = true;
    queue.0.changed.notify_all();
    batch.end().unwrap();
    let decoded = std::mem::take(&mut *queue.0.decoded.lock().unwrap());
    decoded.into_iter().map(Option::unwrap).collect()
}

fn largest_difference(codestream: &[u8], decoded: &Decoded) -> i32 {
    let Decoded::Planes(planes) = decoded else {
        panic!("planes come back");
    };
    let on_cpu = decode(codestream);
    assert_eq!(on_cpu.components.len(), planes.len());
    on_cpu
        .components
        .iter()
        .zip(planes)
        .flat_map(|(a, b)| {
            assert_eq!(a.data.len(), b.len());
            a.data.iter().zip(b).map(|(a, b)| (a - b).abs())
        })
        .max()
        .unwrap()
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn cinema_frames_decode_to_the_cpu_samples() {
    let _guard = one_at_a_time();
    for (name, width, height, frames) in [("cinema2k", 1998, 1080, 6), ("cinema4k", 3996, 2160, 3)]
    {
        let codestreams: Vec<Vec<u8>> = (1..=frames)
            .map(|seed| {
                let image = picture_of_size(seed, width, height);
                let profile = Profile::parse(name).unwrap();
                let mut options = Options::default();
                profile.apply(&mut options, &image);
                profile::encode(&image, &options, &profile).unwrap()
            })
            .collect();
        let decoded = decode_on_device(&codestreams, DecodeColour::Codestream);
        for (codestream, decoded) in codestreams.iter().zip(&decoded) {
            let difference = largest_difference(codestream, decoded);
            eprintln!("{name}: largest difference {difference}");
            assert!(difference <= 1, "{name}: {difference}");
        }
    }
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn reversible_frames_decode_exactly() {
    let _guard = one_at_a_time();
    let image = picture(4);
    let mut profile = Profile::parse("imf2k-rev").unwrap();
    profile.mainlevel = 6;
    profile.fps = Some(24.0);
    let mut options = Options::default();
    profile.apply(&mut options, &image);
    options.layers = vec![Layer::All];
    let codestream = profile::encode(&image, &options, &profile).unwrap();
    let decoded = decode_on_device(std::slice::from_ref(&codestream), DecodeColour::Codestream);
    assert_eq!(largest_difference(&codestream, &decoded[0]), 0);
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn colour_tables_run_on_the_device() {
    let _guard = one_at_a_time();
    let image = picture(5);
    let (profile, options) = cinema(&image, 1_200_000);
    let codestream = profile::encode(&image, &options, &profile).unwrap();
    let transfer: Vec<f32> = (0..4096).map(|code| code as f32 / 4095.0).collect();
    let thresholds: Vec<f32> = (0..3)
        .flat_map(|_| (0..256).map(|code| (code as f32 - 0.5) / 255.0))
        .collect();
    let decoded = decode_on_device(
        std::slice::from_ref(&codestream),
        DecodeColour::Display {
            transfer: &transfer,
            matrix: None,
            output_thresholds: Some(&thresholds),
        },
    );
    let Decoded::Rgb8(rgb) = &decoded[0] else {
        panic!("8 bit RGB comes back");
    };
    let on_cpu = decode(&codestream);
    assert_eq!(rgb.len(), (WIDTH * HEIGHT * 3) as usize);
    for (i, pixel) in rgb.chunks(3).enumerate() {
        for (c, &got) in pixel.iter().enumerate() {
            let want = f64::from(on_cpu.components[c].data[i]) / 4095.0 * 255.0;
            assert!(
                (f64::from(got) - want).abs() <= 1.0,
                "{i} {c}: {got} {want}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU and EXCALIBUR_GPU_PLUGIN"]
fn a_frame_of_another_size_is_handed_back() {
    let _guard = one_at_a_time();
    let encode = |image: &Image| {
        let (profile, options) = cinema(image, 1_200_000);
        profile::encode(image, &options, &profile).unwrap()
    };
    let codestreams = [
        encode(&picture(6)),
        encode(&picture_of_size(7, 2048, 858)),
        encode(&picture(8)),
        b"not a codestream".to_vec(),
    ];
    let decoded = decode_on_device(&codestreams, DecodeColour::Codestream);
    assert!(largest_difference(&codestreams[0], &decoded[0]) <= 1);
    assert_eq!(decoded[1], Decoded::Refused);
    assert!(largest_difference(&codestreams[2], &decoded[2]) <= 1);
    assert_eq!(decoded[3], Decoded::Refused);
}
