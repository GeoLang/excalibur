use std::path::PathBuf;

use excalibur::Document;

mod common;
use common::read_pgx;

const P0_PEAK: [&str; 16] = [
    "0",
    "0",
    "0",
    "5:4:6",
    "2:2:2:0",
    "635:403:378:0",
    "0:0:0",
    "0:0:0",
    "0",
    "0:0:0",
    "0",
    "0",
    "0:0:0:0",
    "0:0:0",
    "0",
    "0",
];
const P0_MSE: [&str; 16] = [
    "0",
    "0",
    "0",
    "0.776:0.626:1.070",
    "0.302:0.307:0.269:0",
    "11287:6124:3968:0",
    "0:0:0",
    "0:0:0",
    "0",
    "0:0:0",
    "0",
    "0",
    "0:0:0:0",
    "0:0:0",
    "0",
    "0",
];
const P1_PEAK: [&str; 7] = ["0", "5:4:6", "2:2:1:0", "624", "40:40:40", "2:2:2", "0:0"];
const P1_MSE: [&str; 7] = [
    "0",
    "0.765:0.616:1.051",
    "0.3:0.210:0.200:0",
    "3080",
    "8.458:9.816:10.154",
    "0.6:0.6:0.6",
    "0:0",
];

const HT: [(&str, &str, u32, &str, &str); 39] = [
    ("ds0_ht_01_b11.j2k", "c1p0_01", 0, "0", "0"),
    ("ds0_ht_02_b11.j2k", "c1p0_02", 0, "1", "0.001"),
    ("ds0_ht_03_b11.j2k", "c1p0_03", 0, "17", "0.15"),
    ("ds0_ht_03_b14.j2k", "c1p0_03", 0, "0", "0"),
    (
        "ds0_ht_04_b11.j2k",
        "c1p0_04",
        0,
        "7:6:8",
        "0.876:0.726:1.170",
    ),
    (
        "ds0_ht_04_b12.j2k",
        "c1p0_04",
        0,
        "5:4:6",
        "0.776:0.626:1.070",
    ),
    (
        "ds0_ht_05_b11.j2k",
        "c1p0_05",
        0,
        "2:3:3:2",
        "0.319:0.324:0.318:0.001",
    ),
    (
        "ds0_ht_05_b12.j2k",
        "c1p0_05",
        0,
        "2:2:2:0",
        "0.319:0.323:0.317:0",
    ),
    (
        "ds0_ht_06_b11.j2k",
        "c1p0_06",
        0,
        "3135:403:378:200",
        "86287:6124:3968:2000",
    ),
    (
        "ds0_ht_06_b15.j2k",
        "c1p0_06",
        0,
        "635:403:378:12",
        "11287:6124:3968:10.0",
    ),
    (
        "ds0_ht_06_b18.j2k",
        "c1p0_06",
        0,
        "635:403:378:0",
        "11287:6124:3968:0",
    ),
    (
        "ds0_hm_06_b11.j2k",
        "c1p0_06",
        0,
        "635:403:378:200",
        "11287:6124:3968:2000",
    ),
    (
        "ds0_hm_06_b18.j2k",
        "c1p0_06",
        0,
        "635:403:378:0",
        "11287:6124:3968:0",
    ),
    (
        "ds0_ht_07_b11.j2k",
        "c1p0_07",
        0,
        "40:40:50",
        "25.0:25.0:25.0",
    ),
    (
        "ds0_ht_07_b15.j2k",
        "c1p0_07",
        0,
        "2:2:2",
        "0.075:0.05:0.075",
    ),
    ("ds0_ht_07_b16.j2k", "c1p0_07", 0, "0:0:0", "0:0:0"),
    (
        "ds0_ht_08_b11.j2k",
        "c1p0_08",
        1,
        "40:40:40",
        "45.0:30.0:45.0",
    ),
    ("ds0_ht_08_b15.j2k", "c1p0_08", 1, "0:1:0", "0:0.001:0"),
    ("ds0_ht_08_b16.j2k", "c1p0_08", 1, "0:0:0", "0:0:0"),
    ("ds0_ht_09_b11.j2k", "c1p0_09", 0, "0", "0"),
    ("ds0_ht_10_b11.j2k", "c1p0_10", 0, "0:0:0", "0:0:0"),
    ("ds0_ht_11_b10.j2k", "c1p0_11", 0, "0", "0"),
    ("ds0_ht_12_b11.j2k", "c1p0_12", 0, "0", "0"),
    ("ds0_ht_13_b11.j2k", "c1p0_13", 0, "0:0:0:0", "0:0:0:0"),
    ("ds0_ht_14_b11.j2k", "c1p0_14", 0, "0:0:0", "0:0:0"),
    ("ds0_ht_15_b11.j2k", "c1p0_15", 0, "17", "0.15"),
    ("ds0_ht_15_b14.j2k", "c1p0_15", 0, "0", "0"),
    ("ds0_hm_15_b8.j2k", "c1p0_15", 0, "0", "0"),
    ("ds0_ht_16_b11.j2k", "c1p0_16", 0, "0", "0"),
    ("ds1_ht_01_b11.j2k", "c1p1_01", 0, "1", "0.001"),
    ("ds1_ht_01_b12.j2k", "c1p1_01", 0, "0", "0"),
    (
        "ds1_ht_02_b11.j2k",
        "c1p1_02",
        0,
        "7:6:8",
        "0.865:0.716:1.151",
    ),
    (
        "ds1_ht_02_b12.j2k",
        "c1p1_02",
        0,
        "5:4:6",
        "0.765:0.616:1.051",
    ),
    (
        "ds1_ht_03_b11.j2k",
        "c1p1_03",
        0,
        "2:3:3:2",
        "0.311:0.310:0.317:0.001",
    ),
    (
        "ds1_ht_03_b12.j2k",
        "c1p1_03",
        0,
        "2:2:1:0",
        "0.311:0.280:0.267:0",
    ),
    ("ds1_ht_04_b9.j2k", "c1p1_04", 0, "624", "3080"),
    (
        "ds1_ht_05_b11.j2k",
        "c1p1_05",
        0,
        "40:40:40",
        "8.458:9.716:10.154",
    ),
    (
        "ds1_ht_06_b11.j2k",
        "c1p1_06",
        0,
        "2:2:2",
        "0.600:0.600:0.600",
    ),
    ("ds1_ht_07_b11.j2k", "c1p1_07", 0, "0:0", "0:0"),
];

fn dir(sub: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance")
        .join(sub)
        .join("conformance")
}

struct Limits<'a> {
    peaks: &'a str,
    mean_squares: &'a str,
}

fn problems(file: &str, reference: &str, reduce: u32, limits: &Limits, exact: bool) -> Vec<String> {
    let name = format!("{file}{}", if exact { " exact" } else { "" });
    let data = std::fs::read(dir("input").join(file)).unwrap();
    let mut doc = Document::parse(&data).unwrap();
    doc.codestream.exact = exact;
    let image = match doc.decode_reduced(&data, reduce) {
        Ok(i) => i,
        Err(e) => return vec![format!("{name}: not decoded ({e})")],
    };
    let parse = |v: &str| -> Vec<f64> { v.split(':').map(|v| v.parse().unwrap()).collect() };
    let (peaks, mean_squares) = (parse(limits.peaks), parse(limits.mean_squares));
    let mut found = Vec::new();
    for (c, comp) in image.components.iter().enumerate() {
        let path = dir("baseline").join(format!("{reference}_{c}.pgx"));
        let Some((w, h, reference)) = read_pgx(&path) else {
            continue;
        };
        if (w, h) != (comp.width, comp.height) {
            let size = format!("{}x{}", comp.width, comp.height);
            found.push(format!("{name} c{c}: size {size} vs reference {w}x{h}"));
            continue;
        }
        let mut peak = 0i64;
        let mut sq = 0f64;
        for (a, b) in comp.data.iter().zip(&reference) {
            let d = (*a as i64 - b).abs();
            peak = peak.max(d);
            sq += (d * d) as f64;
        }
        let mse = sq / reference.len() as f64;
        let (pl, ml) = (peaks[c], mean_squares[c]);
        if peak as f64 > pl || mse > ml {
            found.push(format!(
                "{name} c{c}: peak {peak} (limit {pl}), mse {mse:.4} (limit {ml})"
            ));
        }
    }
    found
}

#[test]
fn class1_decodes_match_reference_images_in_both_precisions() {
    if !dir("input").join("p0_01.j2k").exists() {
        eprintln!("no conformance files; run scripts/fetch-conformance.sh");
        return;
    }
    let mut found = Vec::new();
    for (profile, peaks, mses) in [(0, &P0_PEAK[..], &P0_MSE[..]), (1, &P1_PEAK, &P1_MSE)] {
        for (n, (peaks, mean_squares)) in (1..).zip(peaks.iter().zip(mses)) {
            let file = format!("p{profile}_{n:02}.j2k");
            let reference = format!("c1p{profile}_{n:02}");
            let reduce = u32::from((profile, n) == (0, 8));
            let limits = Limits {
                peaks,
                mean_squares,
            };
            for exact in [false, true] {
                found.extend(problems(&file, &reference, reduce, &limits, exact));
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

#[test]
fn ht_decodes_match_reference_images_in_both_precisions() {
    if !dir("input").join(HT[0].0).exists() {
        eprintln!("no HT conformance files; run scripts/fetch-conformance.sh");
        return;
    }
    let mut found = Vec::new();
    for (file, reference, reduce, peaks, mean_squares) in HT {
        let limits = Limits {
            peaks,
            mean_squares,
        };
        for exact in [false, true] {
            found.extend(problems(file, reference, reduce, &limits, exact));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}
