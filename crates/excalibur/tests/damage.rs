use excalibur::codestream::BlockStyle;
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Layer, Options};
use excalibur::{Codestream, Document};

const SIDE: u32 = 64;
const TILE: u32 = 32;

type Damage<'a> = Box<dyn Fn(&mut Vec<u8>) + 'a>;

fn tiled() -> Vec<u8> {
    let image = Image {
        components: vec![Component {
            width: SIDE,
            height: SIDE,
            precision: 8,
            signed: false,
            data: (0..SIDE * SIDE).map(|i| ((i * 7) % 251) as i32).collect(),
        }],
    };
    let opts = Options {
        tile_size: Some((TILE, TILE)),
        layers: vec![Layer::Fraction(0.3), Layer::All],
        ..Options::default()
    };
    encode::encode(&image, &opts).unwrap()
}

fn tile(image: &Image, t: u32) -> Vec<i32> {
    let (tx, ty) = (t % (SIDE / TILE) * TILE, t / (SIDE / TILE) * TILE);
    let c = &image.components[0];
    (ty..ty + TILE)
        .flat_map(|y| (tx..tx + TILE).map(move |x| c.data[(y * SIDE + x) as usize]))
        .collect()
}

#[test]
fn damaged_codestreams_decode_the_undamaged_tiles() {
    let clean = tiled();
    let reference = Document::parse(&clean).unwrap().decode(&clean).unwrap();
    let parts = Codestream::parse(&clean).unwrap().tile_parts;
    let (sot2, last) = (parts[2].offset, parts[3].data.clone());
    let cases: [(&str, Damage, &[u32]); 3] = [
        (
            "truncated",
            Box::new(|f| f.truncate(last.start + last.len() / 2)),
            &[0, 1, 2],
        ),
        (
            "garbage for an SOT",
            Box::new(|f| f[sot2..sot2 + 2].copy_from_slice(&[0x12, 0x34])),
            &[0, 1, 3],
        ),
        (
            "corrupt packet headers",
            Box::new(|f| f[last.clone()].fill(0xFF)),
            &[0, 1, 2],
        ),
    ];
    for (what, damage, intact) in cases {
        let mut file = clean.clone();
        damage(&mut file);
        let strict = Document::parse_strict(&file).and_then(|d| d.decode(&file));
        assert!(strict.is_err(), "{what}: strict decode succeeded");
        let doc = Document::parse(&file).unwrap();
        let image = doc.decode(&file).unwrap();
        assert!(!doc.warnings(&file).is_empty(), "{what}: no warnings");
        assert_eq!(doc.render(&file).unwrap().warnings, doc.warnings(&file));
        for &t in intact {
            assert_eq!(tile(&image, t), tile(&reference, t), "{what}: tile {t}");
        }
    }
}

#[test]
fn a_codestream_cut_after_its_main_header_is_a_picture_of_no_tiles() {
    let clean = tiled();
    let cut = &clean[..Codestream::parse(&clean).unwrap().tile_parts[0].offset];
    let doc = Document::parse(cut).unwrap();
    assert!(!doc.codestream.warnings.is_empty());
    let image = doc.decode(cut).unwrap();
    let c = &image.components[0];
    assert_eq!((c.width, c.height), (SIDE, SIDE));
    assert!(c.data.iter().all(|&v| v == c.data[0]));
    assert!(Document::parse_strict(cut).is_err());
    // Without a COD or a QCD there is no picture to speak of.
    let qcd = clean.windows(2).position(|w| w == [0xFF, 0x5C]).unwrap();
    assert!(Document::parse(&clean[..qcd]).is_err());
}

#[test]
fn a_main_header_no_tile_can_use_is_an_error() {
    let mut file = tiled();
    let qcd = file.windows(2).position(|w| w == [0xFF, 0x5C]).unwrap();
    let length = u16::from_be_bytes([file[qcd + 2], file[qcd + 3]]);
    file.drain(qcd + 4 + length as usize - 3..qcd + 2 + length as usize);
    file[qcd + 2..qcd + 4].copy_from_slice(&(length - 1).to_be_bytes());
    let doc = Document::parse(&file).unwrap();
    let error = doc.decode(&file).unwrap_err();
    assert!(error.to_string().contains("step sizes"), "{error}");
}

#[test]
fn a_corrupt_ht_block_is_a_warning() {
    let opts = Options {
        modes: BlockStyle(0x40),
        levels: 0,
        ..Options::default()
    };
    let image = Image {
        components: vec![Component {
            width: SIDE,
            height: SIDE,
            precision: 8,
            signed: false,
            data: (0..SIDE * SIDE).map(|i| ((i * 7) % 251) as i32).collect(),
        }],
    };
    let mut file = encode::encode(&image, &opts).unwrap();
    let clean = Document::parse(&file).unwrap();
    assert!(clean.render(&file).unwrap().warnings.is_empty());
    let end = clean.codestream.tile_parts[0].data.end;
    // T.814 Scup is the last 12 bits of a cleanup segment, 4079 at most
    file[end - 2..end].fill(0xFF);
    let warnings = Document::parse(&file)
        .unwrap()
        .render(&file)
        .unwrap()
        .warnings;
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].to_string().contains("corrupt block in tile 0"));
    let strict = Document::parse_strict(&file).unwrap().decode(&file);
    assert!(strict.is_err());
}

#[test]
fn a_packet_split_over_two_tile_parts_is_a_warning() {
    let image = Image {
        components: vec![Component {
            width: SIDE,
            height: SIDE,
            precision: 8,
            signed: false,
            data: (0..SIDE * SIDE).map(|i| ((i * 7) % 251) as i32).collect(),
        }],
    };
    let opts = Options {
        levels: 0,
        ..Options::default()
    };
    let clean = encode::encode(&image, &opts).unwrap();
    let part = Codestream::parse(&clean).unwrap().tile_parts[0].clone();
    let middle = part.data.start + part.data.len() / 2;
    let header = |index: u8, length: usize| {
        let mut bytes = vec![0xFF, 0x90, 0, 10, 0, 0];
        bytes.extend((length as u32).to_be_bytes());
        bytes.extend([index, 2]);
        bytes
    };
    let first = header(0, middle - part.offset);
    let mut second = header(1, 14 + part.data.end - middle);
    second.extend([0xFF, 0x93]);
    let mut file = clean.clone();
    file[part.offset..part.offset + 12].copy_from_slice(&first);
    file.splice(middle..middle, second);

    let doc = Document::parse(&file).unwrap();
    assert_eq!(doc.codestream.tile_parts.len(), 2);
    assert_eq!(doc.decode(&file).unwrap(), image);
    let warnings = doc.render(&file).unwrap().warnings;
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].to_string().contains("end of its tile-part"));
    let strict = Document::parse_strict(&file).unwrap().decode(&file);
    assert!(strict.is_err());
}

#[test]
fn a_picture_without_one_decoded_tile_is_an_error() {
    let clean = tiled();
    let parts = Codestream::parse(&clean).unwrap().tile_parts;
    let with_bad_tiles = |count: usize| {
        let mut file = clean.clone();
        for part in parts[..count].iter().rev() {
            let bad_quantization = [0xFF, 0x5C, 0, 4, 0x40, 0x40];
            let sod = part.data.start - 2;
            file.splice(sod..sod, bad_quantization);
            let length = (part.data.end - part.offset + bad_quantization.len()) as u32;
            file[part.offset + 6..part.offset + 10].copy_from_slice(&length.to_be_bytes());
        }
        file
    };
    let one_left = with_bad_tiles(parts.len() - 1);
    let doc = Document::parse(&one_left).unwrap();
    let reference = Document::parse(&clean).unwrap().decode(&clean).unwrap();
    assert_eq!(
        tile(&doc.decode(&one_left).unwrap(), 3),
        tile(&reference, 3)
    );
    assert_eq!(doc.warnings(&one_left).len(), 3);

    let none_left = with_bad_tiles(parts.len());
    let doc = Document::parse(&none_left).unwrap();
    for error in [
        doc.decode(&none_left).unwrap_err(),
        doc.render(&none_left).unwrap_err(),
    ] {
        assert!(error.to_string().contains("step sizes"), "{error}");
    }
}

#[test]
fn a_tile_with_fewer_bytes_than_packets_is_a_warning() {
    let clean = tiled();
    assert_eq!(Document::parse(&clean).unwrap().warnings(&clean), []);
    let part = Codestream::parse(&clean).unwrap().tile_parts[0].clone();
    let kept = part.data.start + 3;
    let mut file = clean.clone();
    file.drain(kept..part.data.end);
    let length = (kept - part.offset) as u32;
    file[part.offset + 6..part.offset + 10].copy_from_slice(&length.to_be_bytes());

    let doc = Document::parse(&file).unwrap();
    let warnings = doc.warnings(&file);
    let is_flagged = |w: &excalibur::Error| w.to_string().contains("tile 0 has 3 bytes for");
    assert!(warnings.iter().any(is_flagged), "{warnings:?}");
    assert!(doc.decode(&file).is_ok());
    let strict = Document::parse_strict(&file).unwrap().decode(&file);
    assert!(strict.is_err_and(|e| is_flagged(&e)));
}
