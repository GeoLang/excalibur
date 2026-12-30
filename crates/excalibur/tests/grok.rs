use std::path::PathBuf;

use excalibur::api::{Region, View};
use excalibur::decode::Component;
use excalibur::{Document, RenderOptions};
use rayon::prelude::*;

const NATIVE: RenderOptions = RenderOptions {
    native: true,
    profile_channels: &[],
};
const DECODES: &str = include_str!("grok-decodes.txt");

struct Case<'a> {
    line: &'a str,
    expected: &'a str,
    file: &'a str,
    view: View,
    reference: &'a str,
}

impl Case<'_> {
    fn parse(line: &str) -> Case<'_> {
        let fields: Vec<&str> = line.split('|').collect();
        let [expected, file, region, reduce, layers, reference] = fields[..] else {
            panic!("{line}: not six fields");
        };
        let region = (!region.is_empty()).then(|| {
            let sides: Vec<u32> = region.split(',').map(|v| v.parse().unwrap()).collect();
            Region {
                x: sides[0],
                y: sides[1],
                width: sides[2],
                height: sides[3],
            }
        });
        let view = View {
            reduce: reduce.parse().unwrap(),
            layers: (!layers.is_empty()).then(|| layers.parse().unwrap()),
            region,
        };
        Case {
            line,
            expected,
            file,
            view,
            reference,
        }
    }

    fn problem(&self) -> Option<String> {
        let data = std::fs::read(inputs().join(self.file)).unwrap();
        let decoded = Document::parse(&data).and_then(|doc| {
            let rendered = doc.render_view_as(&data, &self.view, NATIVE)?;
            let image = doc.decode_view(&data, &self.view)?;
            Ok((image, rendered.warnings))
        });
        let outcome = match &decoded {
            Err(_) => "fails",
            Ok((_, warnings)) if self.expected == "salvages" && !warnings.is_empty() => "salvages",
            Ok(_) => "decodes",
        };
        let short = || self.line.chars().take(160).collect::<String>();
        if outcome != self.expected {
            let detail = decoded.map_or_else(|e| e.to_string(), |(_, w)| format!("{w:?}"));
            let detail: String = detail.chars().take(200).collect();
            return Some(format!("{}: {outcome}, {detail}", short()));
        }
        let (image, _) = decoded.ok()?;
        if self.reference.is_empty() {
            return None;
        }
        let references: Vec<&str> = self.reference.split(';').collect();
        if references.len() != image.components.len() {
            return Some(format!(
                "{}: {} components",
                short(),
                image.components.len()
            ));
        }
        let pairs = image.components.iter().zip(&references);
        let wrong = pairs.enumerate().find_map(|(c, (component, reference))| {
            difference(component, reference).map(|d| format!("component {c}: {d}"))
        });
        wrong.map(|d| format!("{}: {d}", short()))
    }
}

fn inputs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/input")
}

fn sample_hash(component: &Component) -> String {
    let hash = component.data.iter().fold(0u64, |hash, &sample| {
        hash.wrapping_mul(0x100_0000_01B3)
            .wrapping_add(sample as i64 as u64)
    });
    format!("{hash:016x}")
}

const GRID: usize = 4;

fn grid_means(component: &Component) -> Vec<f64> {
    let (width, height) = (component.width as usize, component.height as usize);
    let mut sums = [(0i64, 0i64); GRID * GRID];
    for (i, &sample) in component.data.iter().enumerate() {
        let (x, y) = (i % width, i / width);
        let cell = &mut sums[y * GRID / height * GRID + x * GRID / width];
        cell.0 += i64::from(sample);
        cell.1 += 1;
    }
    sums.iter()
        .map(|&(sum, count)| sum as f64 / count.max(1) as f64)
        .collect()
}

fn difference(component: &Component, reference: &str) -> Option<String> {
    let (size, samples) = reference.split_once(':').unwrap();
    let found = format!("{}x{}", component.width, component.height);
    if found != size {
        return Some(format!("size {found} instead of {size}"));
    }
    let Some(means) = samples.strip_prefix('~') else {
        let hash = sample_hash(component);
        return (hash != samples).then(|| format!("hash {hash} instead of {samples}"));
    };
    let expected = means.split(',').map(|v| v.parse::<f64>().unwrap());
    let found = grid_means(component);
    let largest = expected
        .zip(&found)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    (largest > 1.0).then(|| format!("a mean is {largest:.1} off"))
}

#[test]
fn grok_test_files_decode_or_fail_as_listed() {
    if !inputs().join("nonregression").exists() {
        eprintln!("no grok test files; run scripts/fetch-conformance.sh");
        return;
    }
    let problems: Vec<String> = DECODES
        .par_lines()
        .filter_map(|line| Case::parse(line).problem())
        .collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
