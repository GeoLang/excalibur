use std::path::{Path, PathBuf};
use std::process::Command;

use excalibur::Document;
use excalibur::decode::Image;
use excalibur::io;
use excalibur::rayon::prelude::*;

const ENCODES: &str = include_str!("grok-encodes.txt");

fn inputs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/input")
}

fn source(path: &Path, options: &[&str]) -> Image {
    let data = std::fs::read(path).unwrap();
    let raw = options.iter().position(|&option| option == "--raw");
    let raster = match raw {
        Some(at) => {
            let layout = io::raw::Layout::parse(options[at + 1]).unwrap();
            io::raw::read(&data, &layout)
        }
        None => io::read(path.to_str().unwrap(), &data, None),
    };
    raster.unwrap().image
}

fn decoded(file: &[u8]) -> Image {
    let doc = Document::parse_strict(file).unwrap();
    let headers = doc.jp2.iter().flat_map(|file| &file.codestream_headers);
    let has_palette = headers.into_iter().any(|header| header.palette.is_some());
    if !has_palette {
        return doc.decode(file).unwrap();
    }
    let rendered = doc.render_native(file).unwrap();
    io::from_rendered(&doc, file, rendered).unwrap().image
}

fn signal_to_noise(source: &Image, decoded: &Image) -> f64 {
    let (mut squares, mut count) = (0.0, 0);
    for (a, b) in source.components.iter().zip(&decoded.components) {
        let range = |precision: u8| ((1u64 << precision) - 1) as f64;
        let (range_a, range_b) = (range(a.precision), range(b.precision));
        for (&a, &b) in a.data.iter().zip(&b.data) {
            squares += (f64::from(a) / range_a - f64::from(b) / range_b).powi(2);
        }
        count += a.data.len();
    }
    -10.0 * (squares / count as f64).log10()
}

fn raw_bytes(image: &Image) -> usize {
    let components = image.components.iter();
    components
        .map(|c| c.data.len() * usize::from(c.precision.div_ceil(8)))
        .sum()
}

fn problem(number: usize, line: &str) -> Option<String> {
    let fields: Vec<&str> = line.split('|').collect();
    let [expected, input, extension, options] = fields[..] else {
        panic!("{line}: not four fields");
    };
    let options: Vec<&str> = options.split_whitespace().collect();
    let input = inputs().join(input);
    let output =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("grok-{number}.{extension}"));
    let run = Command::new(env!("CARGO_BIN_EXE_excalibur"))
        .arg("encode")
        .args([&input, &output])
        .args(&options)
        .args(["--threads", "4"])
        .output()
        .unwrap();
    if expected == "fails" {
        // a panic exits with 101
        let is_refused = run.status.code() == Some(1);
        return (!is_refused).then(|| format!("{line}: {}", run.status));
    }
    if !run.status.success() {
        let error = String::from_utf8_lossy(&run.stderr).into_owned();
        return Some(format!("{line}: {error}"));
    }
    let file = std::fs::read(&output).unwrap();
    std::fs::remove_file(&output).unwrap();
    let (source, decoded) = (source(&input, &options), decoded(&file));
    let sizes = |image: &Image| -> Vec<_> {
        let components = image.components.iter();
        components.map(|c| (c.width, c.height)).collect()
    };
    if sizes(&source) != sizes(&decoded) {
        let (from, to) = (sizes(&source), sizes(&decoded));
        return Some(format!("{line}: {from:?} came back as {to:?}"));
    }
    if expected == "same" {
        return (source != decoded).then(|| format!("{line}: other samples"));
    }
    let ratio = options.iter().position(|&option| option == "--ratio");
    if let Some(at) = ratio {
        let ratio: f64 = options[at + 1].rsplit(',').next().unwrap().parse().unwrap();
        let limit = raw_bytes(&source) as f64 / ratio;
        let doc = Document::parse(&file).unwrap();
        let length = doc.codestream_bytes(&file).len();
        if length as f64 > limit {
            return Some(format!("{line}: {length} bytes, not {limit}"));
        }
    }
    let (found, expected) = (
        signal_to_noise(&source, &decoded),
        expected.parse::<f64>().unwrap(),
    );
    (found < expected).then(|| format!("{line}: {found:.2} dB"))
}

#[test]
fn grok_encode_lines_come_back_as_listed() {
    if !inputs().join("nonregression/Bretagne1.ppm").exists() {
        eprintln!("no grok test files; run scripts/fetch-conformance.sh");
        return;
    }
    let lines: Vec<(usize, &str)> = ENCODES.lines().enumerate().collect();
    let problems: Vec<String> = lines
        .par_iter()
        .filter_map(|&(number, line)| problem(number, line))
        .collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
