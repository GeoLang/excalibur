use std::alloc::{GlobalAlloc, Layout, System};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use excalibur::api::{Region, View};
use excalibur::codestream::Progression;
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Layer, Options};
use excalibur::{Document, Error, Threads, with_threads};
use rayon::prelude::*;

struct Counted;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static TOP: AtomicUsize = AtomicUsize::new(0);

fn count(block: *mut u8, bytes: usize) -> *mut u8 {
    if !block.is_null() {
        TOP.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
    }
    block
}

// SAFETY: every call goes to the system allocator with the arguments of the caller.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is the system allocator's.
        count(unsafe { System.alloc(layout) }, layout.size())
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as above.
        count(unsafe { System.alloc_zeroed(layout) }, layout.size())
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(block, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

fn peak_of<R>(run: impl FnOnce() -> R) -> (usize, R) {
    let before = LIVE.load(Relaxed);
    TOP.store(before, Relaxed);
    let result = run();
    (TOP.load(Relaxed) - before, result)
}

fn peak_resident_megabytes(process: &str) -> Option<usize> {
    let status = std::fs::read_to_string(format!("/proc/{process}/status")).ok()?;
    let peak = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    let kilobytes: usize = peak.trim().strip_suffix(" kB")?.parse().ok()?;
    Some(kilobytes / 1024)
}

// builds without optimization decode about 20 times slower
const TIME_LIMIT: Duration = Duration::from_secs(if cfg!(debug_assertions) { 60 } else { 10 });
const CASE: &str = "EXCALIBUR_TEST_CASE";

fn problem_in_own_process(test: &str, case: usize, megabytes: usize) -> Option<String> {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CASE, case.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let process = child.id().to_string();
    let start = Instant::now();
    let limit = loop {
        if child.try_wait().unwrap().is_some() {
            break None;
        }
        if start.elapsed() > TIME_LIMIT {
            break Some(format!("not done in {TIME_LIMIT:?}"));
        }
        if peak_resident_megabytes(&process).is_some_and(|peak| peak > megabytes) {
            break Some(format!("over {megabytes} MB"));
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    if limit.is_some() {
        child.kill().unwrap();
    }
    let finished = child.wait_with_output().unwrap();
    let error = String::from_utf8_lossy(&finished.stderr).into_owned();
    limit.or_else(|| (!finished.status.success()).then_some(error))
}

struct Limited {
    name: &'static str,
    megabytes: usize,
}

const fn limited(name: &'static str, megabytes: usize) -> Limited {
    Limited { name, megabytes }
}

fn in_own_processes(test: &str, cases: &[Limited], run: impl Fn(usize)) {
    if let Ok(case) = std::env::var(CASE) {
        let case: usize = case.parse().unwrap();
        run(case);
        let (peak, limit) = (peak_resident_megabytes("self"), cases[case].megabytes);
        assert!(peak.is_none_or(|peak| peak <= limit), "{peak:?} MB");
        return;
    }
    let numbered = cases.par_iter().enumerate();
    let problems: Vec<String> = numbered
        .filter_map(|(case, limited)| {
            let problem = problem_in_own_process(test, case, limited.megabytes)?;
            Some(format!("{}: {problem}", limited.name))
        })
        .collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

enum File {
    Decompress(u64),
    Mercury(u64),
    Named(&'static str),
    Kept(&'static str),
    Bytes(&'static [u8]),
}

impl File {
    fn read(&self) -> Option<Vec<u8>> {
        let fuzzer = "clusterfuzz-testcase-minimized-grk_decompress";
        let name = match self {
            File::Bytes(bytes) => return Some(bytes.to_vec()),
            File::Kept(name) => {
                let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
                return Some(std::fs::read(folder.join(name)).unwrap());
            }
            File::Decompress(number) => format!("{fuzzer}_fuzzer-{number}"),
            File::Mercury(number) => format!("{fuzzer}_mercury_fuzzer-{number}"),
            File::Named(name) => name.to_string(),
        };
        let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/input/nonregression");
        folder.exists().then(|| {
            let file = std::fs::read(folder.join(&name));
            file.unwrap_or_else(|e| panic!("{name}: {e}, run scripts/fetch-conformance.sh"))
        })
    }
}

const HEADER_MARKERS: [u8; 14] = [
    0x50, 0x51, 0x52, 0x53, 0x55, 0x57, 0x59, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x63, 0x64,
];

fn with_main_header_repaired(file: &[u8]) -> Vec<u8> {
    let start = file.windows(4).position(|w| w == [0xff, 0x4f, 0xff, 0x51]);
    let mut at = start.unwrap() + 2;
    let mut repaired = vec![0xff, 0x4f];
    let mut seen = Vec::new();
    while at + 4 <= file.len() && file[at..at + 2] != [0xff, 0x90] {
        let (marker, length) = (file[at + 1], [file[at + 2], file[at + 3]]);
        let end = at + 2 + u16::from_be_bytes(length) as usize;
        if file[at] != 0xff || !HEADER_MARKERS.contains(&marker) || end > file.len() {
            at += 1;
            continue;
        }
        let (size, coding, quantization) = (0x51, 0x52, 0x5c);
        if ![size, coding, quantization].contains(&marker) || !seen.contains(&marker) {
            let from = repaired.len();
            repaired.extend(&file[at..end]);
            if marker == coding {
                // T.800 allows no colour transform of components with different sizes
                repaired[from + 8] = 0;
            }
        }
        seen.push(marker);
        at = end;
    }
    repaired.extend(&file[at..]);
    for side in [8, 12] {
        let bytes: &mut [u8; 4] = (&mut repaired[side..side + 4]).try_into().unwrap();
        *bytes = u32::from_be_bytes(*bytes)
            .min(i32::MAX as u32)
            .to_be_bytes();
    }
    repaired
}

struct FuzzerFile {
    name: &'static str,
    file: File,
    megabytes: usize,
    must_decode: bool,
    repeats: usize,
}

const FUZZER_MEGABYTES: usize = 2560;

const fn returns(name: &'static str, file: File) -> FuzzerFile {
    FuzzerFile {
        name,
        file,
        megabytes: FUZZER_MEGABYTES,
        must_decode: false,
        repeats: 2,
    }
}

const fn decodes(name: &'static str, file: File) -> FuzzerFile {
    FuzzerFile {
        must_decode: true,
        ..returns(name, file)
    }
}

const fn within(megabytes: usize, file: FuzzerFile) -> FuzzerFile {
    FuzzerFile { megabytes, ..file }
}

const fn repeated(repeats: usize, file: FuzzerFile) -> FuzzerFile {
    FuzzerFile { repeats, ..file }
}

const PARTIAL_WAVELET: [u8; 140] = [
    0xff, 0x4f, 0xff, 0x51, 0x00, 0x2f, 0x20, 0x00, 0x00, 0x00, 0x02, 0x20, 0x00, 0x20, 0x20, 0x20,
    0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x06, 0x20, 0x20, 0x20, 0x20, 0x00, 0x00, 0x06, 0x00,
    0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x07, 0x01, 0x4d, 0x0c, 0x01, 0x01,
    0x07, 0x01, 0x01, 0xff, 0x52, 0x00, 0x12, 0x01, 0x00, 0x20, 0x20, 0x01, 0x05, 0x04, 0x04, 0x20,
    0x01, 0xff, 0xff, 0xff, 0x88, 0x88, 0x88, 0xff, 0x5c, 0x00, 0x13, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0xff, 0x90, 0x00, 0x0a,
    0x00, 0x00, 0x20, 0x20, 0x20, 0x20, 0x00, 0x20, 0xff, 0x93, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
];

const EMPTY_COMPONENT: [u8; 107] = [
    0xff, 0x4f, 0xff, 0x51, 0x00, 0x2f, 0xff, 0xff, 0xff, 0x20, 0x20, 0x20, 0x00, 0x00, 0x01, 0x00,
    0x20, 0x20, 0x20, 0x20, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x00, 0x00, 0x00, 0x20, 0x00, 0x03, 0x07, 0x20, 0x20, 0x01, 0x20, 0xff,
    0x01, 0x01, 0xff, 0xff, 0x52, 0x00, 0x12, 0x01, 0x01, 0x20, 0x20, 0x01, 0x05, 0x04, 0x04, 0x20,
    0x01, 0x20, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x5c, 0x00, 0x13, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0xff, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0xff, 0x90, 0x00, 0x0a,
    0x00, 0x00, 0x20, 0x20, 0x20, 0x20, 0x00, 0x20, 0xff, 0x93, 0x20,
];

const FUZZER_FILES: [FuzzerFile; 29] = [
    returns(
        "a precinct of 2^15 samples",
        File::Decompress(5391744544604160),
    ),
    returns("137 huge tiles", File::Mercury(6523675860598784)),
    returns("a tall tile in RLCP order", File::Mercury(5119630834991104)),
    returns(
        "HT blocks with an Lblock of 0",
        File::Mercury(6513182047535104),
    ),
    returns(
        "a POC that ends at layer 0",
        File::Decompress(6042331325988864),
    ),
    returns(
        "PCRL with empty resolutions",
        File::Decompress(6331592625422336),
    ),
    returns(
        "rows that start no precinct",
        File::Decompress(6420654795325440),
    ),
    returns(
        "many packets of a huge precinct",
        File::Decompress(4727725403996160),
    ),
    repeated(
        3,
        returns(
            "a tile of 4 billion rows",
            File::Decompress(6015347287982080),
        ),
    ),
    returns(
        "PLT of a huge precinct grid",
        File::Mercury(6491002333102080),
    ),
    returns(
        "samples past the 5/3 range",
        File::Mercury(6413516559679488),
    ),
    repeated(
        50,
        returns("a late tile-part", File::Decompress(6359702766944256)),
    ),
    decodes("tiles of two sample types", File::Mercury(6270477761576960)),
    decodes("a partial 5/3 wavelet", File::Bytes(&PARTIAL_WAVELET)),
    decodes(
        "blocks outside the window",
        File::Kept("clusterfuzz-testcase-minimized-grk_decompress_mercury_fuzzer-4668610069725184"),
    ),
    decodes(
        "a bypass block with no first bytes",
        File::Kept("clusterfuzz-testcase-minimized-grk_decompress_fuzzer-5409749750054912"),
    ),
    decodes(
        "blocks that fail to decode",
        File::Named("crash-ea90940e12a27e75c1a9aaa7c39079c43576f175"),
    ),
    within(
        768,
        repeated(
            100,
            returns(
                "precincts outside their band",
                File::Kept(
                    "clusterfuzz-testcase-minimized-grk_decompress_mercury_fuzzer-6604709025349632",
                ),
            ),
        ),
    ),
    within(
        1500,
        decodes(
            "257 components cut short",
            File::Named("oom-dd67eec3c81d56b3dec670a93acfe50fe88d03c6"),
        ),
    ),
    within(
        1500,
        decodes(
            "a precinct of 8192x8192 blocks",
            File::Named("oom-a7167864c261ba3ab1e31def07c9e813d725c92e"),
        ),
    ),
    within(
        1500,
        decodes(
            "1400 precincts of 8192x8192 blocks",
            File::Decompress(4675574644408320),
        ),
    ),
    within(
        1500,
        returns(
            "65535 tiles of 257 components",
            File::Named("oom-14c02d51a36e10efc2ec1b6e2bed5912daa81cba"),
        ),
    ),
    within(
        200,
        returns(
            "54237 tiles with no tile-part",
            File::Named("oom-85086171138d2b7b713fe726964faf81351b66b4"),
        ),
    ),
    within(
        1024,
        returns(
            "PLT shorter than its tile",
            File::Decompress(5365440688488448),
        ),
    ),
    within(
        1024,
        returns("58368 layers", File::Decompress(6299706624638976)),
    ),
    within(
        1024,
        returns("a canvas 2^29 wide", File::Mercury(6390098506350592)),
    ),
    within(
        1536,
        returns(
            "a region of 257 components",
            File::Decompress(6199551120441344),
        ),
    ),
    within(
        1024,
        returns("a region of one tile", File::Decompress(6561996741607424)),
    ),
    within(
        1024,
        returns("an empty component", File::Bytes(&EMPTY_COMPONENT)),
    ),
];

fn window(width: u32, height: u32) -> View {
    View {
        region: Some(Region {
            x: 0,
            y: 0,
            width,
            height,
        }),
        ..View::default()
    }
}

fn digest(decoded: &Result<Image, Error>) -> u64 {
    let mut hasher = DefaultHasher::new();
    match decoded {
        Ok(image) => {
            for component in &image.components {
                (component.width, component.height).hash(&mut hasher);
                component.data.hash(&mut hasher);
            }
        }
        Err(error) => error.to_string().hash(&mut hasher),
    }
    hasher.finish()
}

#[test]
fn fuzzer_files_decode_within_their_limits() {
    let cases = FUZZER_FILES.each_ref().map(|fuzzed| Limited {
        name: fuzzed.name,
        megabytes: fuzzed.megabytes,
    });
    in_own_processes("fuzzer_files_decode_within_their_limits", &cases, |case| {
        let fuzzed = &FUZZER_FILES[case];
        let Some(file) = fuzzed.file.read() else {
            return;
        };
        let view = window(1024, 1024);
        let decode = |file: &[u8]| {
            let decoded = Document::parse(file)?.decode_view(file, &view);
            if let Err(Error::Memory { bytes }) = decoded {
                panic!("asks for {bytes} bytes");
            }
            decoded
        };
        let _ = decode(&file);
        let repaired = with_main_header_repaired(&file);
        let decoded = decode(&repaired);
        if fuzzed.must_decode {
            assert!(decoded.is_ok(), "{:?}", decoded.err());
        }
        let first = digest(&decoded);
        drop(decoded);
        for run in 1..fuzzed.repeats {
            assert!(digest(&decode(&repaired)) == first, "run {run} differs");
        }
    });
}

#[test]
fn a_blank_tiled_picture_with_many_small_blocks_encodes_in_little_memory() {
    let name = "a_blank_tiled_picture_with_many_small_blocks_encodes_in_little_memory";
    in_own_processes(name, &[limited("14 layers", 384)], |_| {
        let blank = Component {
            width: 256,
            height: 252,
            precision: 11,
            signed: false,
            data: vec![0; 256 * 252],
        };
        let image = Image {
            components: vec![blank; 7],
        };
        let ratios = (1..=14)
            .rev()
            .map(|n| Layer::Ratio(1.0 + 5.0 * f64::from(n)));
        let options = Options {
            reversible: false,
            progression: Progression::Rpcl,
            block: (2, 2),
            layers: ratios.collect(),
            tile_size: Some((21, 17)),
            mct: Some(true),
            ..Options::default()
        };
        encode::encode(&image, &options).unwrap();
    });
}

fn slopes(width: u32, height: u32, offset: u32) -> Component {
    Component {
        width,
        height,
        precision: 8,
        signed: false,
        data: (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 7 + y * 13 + offset) & 255) as i32))
            .collect(),
    }
}

#[test]
fn a_region_of_many_components_keeps_the_wavelet_of_one() {
    let name = "a_region_of_many_components_keeps_the_wavelet_of_one";
    in_own_processes(name, &[limited("32 components", 1024)], |_| {
        const SIDE: u32 = 384;
        let image = Image {
            components: (0..32).map(|c| slopes(SIDE, SIDE, c * 17)).collect(),
        };
        let options = Options {
            levels: 4,
            mct: Some(false),
            ..Options::default()
        };
        let file = encode::encode(&image, &options).unwrap();
        drop(image);
        let doc = Document::parse(&file).unwrap();
        let view = window(SIDE, SIDE - 1);
        let (peak, decoded) =
            peak_of(|| with_threads(Threads::Serial, || doc.decode_view(&file, &view).unwrap()));
        let samples = decoded.components.iter().map(|c| c.data.len());
        let output = 4 * samples.sum::<usize>();
        assert_eq!(output, 4 * 32 * (SIDE * (SIDE - 1)) as usize);
        let working = peak - output;
        assert!(working < output / 2, "{working} bytes besides the picture");
    });
}

#[test]
fn a_slow_sink_holds_back_the_tiles_below_it() {
    let name = "a_slow_sink_holds_back_the_tiles_below_it";
    in_own_processes(name, &[limited("tiles of 32", 1024)], |_| {
        let peak = |height| {
            let image = Image {
                components: vec![slopes(512, height, 0)],
            };
            let options = Options {
                tile_size: Some((32, 32)),
                ..Options::default()
            };
            let file = encode::encode(&image, &options).unwrap();
            let doc = Document::parse(&file).unwrap();
            let mut rows = 0;
            let mut slow_sink = |stripe: &mut Image| {
                if rows == 0 {
                    std::thread::sleep(Duration::from_millis(300));
                }
                rows += stripe.components[0].height;
                Ok(())
            };
            let (peak, _) = peak_of(|| {
                with_threads(Threads::Count(4), || {
                    doc.decode_view_stripes(&file, &View::default(), &mut slow_sink)
                        .unwrap()
                })
            });
            assert_eq!(rows, height);
            peak
        };
        // rayon threads keep the decode buffers of their first decode
        peak(512);
        let (short, tall) = (peak(512), peak(2048));
        assert!(
            tall < short * 3 / 2,
            "{short} bytes for 512 rows, {tall} for 2048"
        );
    });
}
