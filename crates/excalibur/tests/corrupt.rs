use excalibur::codestream::markers::{
    ATK, CAP, CBD, COC, COD, CRG, DCO, DFS, NLT, PLT, POC, PPM, PPT, QCC, QCD, RGN, SIZ, TLM, VMS,
};
use excalibur::jp2::{self, GmlDocument, Meta, box_header};
use excalibur::{Codestream, Document, Error};

type Segment = (u16, Vec<u8>);

#[derive(Clone)]
struct TilePart {
    index: u8,
    count: u8,
    header: Vec<Segment>,
}

#[derive(Clone)]
struct Headers {
    main: Vec<Segment>,
    parts: Vec<TilePart>,
}

impl Headers {
    fn new(part_count: u8) -> Headers {
        let mut siz = vec![0, 0];
        for value in [8u32, 8, 0, 0, 8, 8, 0, 0] {
            siz.extend(value.to_be_bytes());
        }
        siz.extend([0, 1, 7, 1, 1]);
        let main = vec![
            (SIZ, siz),
            (COD, vec![0, 0, 0, 1, 0, 0, 4, 4, 0, 1]),
            (QCD, vec![0x40, 0x40]),
        ];
        let part = |index| TilePart {
            index,
            count: part_count,
            header: Vec::new(),
        };
        Headers {
            main,
            parts: (0..part_count).map(part).collect(),
        }
    }

    fn body(&mut self, marker: u16) -> &mut Vec<u8> {
        let segment = self.main.iter_mut().find(|(m, _)| *m == marker);
        &mut segment.unwrap().1
    }

    fn add(&mut self, marker: u16, body: &[u8]) {
        self.main.push((marker, body.to_vec()));
    }

    fn add_part2(&mut self, marker: u16, body: &[u8]) {
        self.body(SIZ)[0] = 0x80;
        self.add(marker, body);
    }

    fn add_twice(&mut self, marker: u16, body: &[u8]) {
        self.add(marker, body);
        self.add(marker, body);
    }

    fn bytes(&self) -> Vec<u8> {
        let segment = |(marker, body): &Segment| {
            let length = (body.len() as u16 + 2).to_be_bytes();
            [&marker.to_be_bytes()[..], &length, body].concat()
        };
        let mut out = vec![0xFF, 0x4F];
        out.extend(self.main.iter().flat_map(segment));
        for part in &self.parts {
            let header: Vec<u8> = part.header.iter().flat_map(segment).collect();
            let packets: &[u8] = if part.index == 0 { &[0] } else { &[] };
            let length = 14 + header.len() + packets.len();
            out.extend([0xFF, 0x90, 0, 10, 0, 0]);
            out.extend((length as u32).to_be_bytes());
            out.extend([part.index, part.count]);
            out.extend(header);
            out.extend([0xFF, 0x93]);
            out.extend(packets);
        }
        out.extend([0xFF, 0xD9]);
        out
    }
}

fn assert_mentions(error: &Error, expected: &str, case: &str) {
    let text = error.to_string();
    assert!(text.contains(expected), "{case}: {text}");
}

fn assert_warns(file: &[u8], expected: &str, case: &str) {
    let doc = Document::parse(file).unwrap_or_else(|e| panic!("{case}: {e}"));
    let warnings = &doc.codestream.warnings;
    let is_listed = warnings.iter().any(|w| w.to_string().contains(expected));
    assert!(is_listed, "{case}: {warnings:?}");
    let error = Document::parse_strict(file).expect_err(case);
    assert_mentions(&error, expected, case);
}

#[test]
fn undamaged_headers_have_no_warnings() {
    for part_count in 1..3 {
        let bytes = Headers::new(part_count).bytes();
        let codestream = Codestream::parse_strict(&bytes).unwrap();
        assert_eq!(codestream.tile_parts.len(), part_count as usize);
        assert_eq!(codestream.warnings, []);
    }
}

const POC_ENTRY: [u8; 7] = [0, 0, 0, 1, 1, 1, 0];

type HeaderDamage = (&'static str, fn(&mut Headers), &'static str);

const MAIN_HEADER_DAMAGE: &[HeaderDamage] = &[
    (
        "a longer SIZ",
        |h| h.body(SIZ).push(0),
        "SIZ: 1 bytes past the end",
    ),
    (
        "65536 tiles",
        |h| {
            for (at, value) in [(2, 256u32), (6, 256), (18, 1), (22, 1)] {
                h.body(SIZ)[at..at + 4].copy_from_slice(&value.to_be_bytes());
            }
        },
        "65536 tiles",
    ),
    (
        "a component without samples",
        |h| {
            h.body(SIZ)[5] = 2;
            h.body(SIZ)[13] = 1;
            h.body(SIZ)[37] = 4;
        },
        "component 0 is 0x8 samples",
    ),
    (
        "two COD",
        |h| h.add(COD, &[0, 0, 0, 1, 0, 0, 4, 4, 0, 1]),
        "COD: appears twice",
    ),
    (
        "two QCD",
        |h| h.add(QCD, &[0x40, 0x40]),
        "QCD: appears twice",
    ),
    (
        "two COC",
        |h| h.add_twice(COC, &[0, 0, 0, 4, 4, 0, 1]),
        "COC: appears twice",
    ),
    (
        "two QCC",
        |h| h.add_twice(QCC, &[0, 0x40, 0x40]),
        "QCC: appears twice",
    ),
    (
        "two RGN",
        |h| h.add_twice(RGN, &[0, 0, 1]),
        "RGN: appears twice",
    ),
    (
        "two CAP",
        |h| h.add_twice(CAP, &[0, 2, 0, 0, 0, 0]),
        "CAP: appears twice",
    ),
    (
        "two CRG",
        |h| h.add_twice(CRG, &[0, 0, 0, 0]),
        "CRG: appears twice",
    ),
    (
        "two PPM of one index",
        |h| h.add_twice(PPM, &[0, 0, 0, 0, 1, 0]),
        "PPM: index 0 appears twice",
    ),
    (
        "a PLT in the main header",
        |h| h.add(PLT, &[0, 1]),
        "expected a main header marker",
    ),
    (
        "a reserved coding style",
        |h| h.body(COD)[0] = 0x08,
        "coding style 0x08",
    ),
    (
        "a reserved component transform",
        |h| h.body(COD)[4] = 2,
        "component transform 2",
    ),
    (
        "a reserved block style",
        |h| h.body(COD)[8] = 0x80,
        "code-block style: 0x80",
    ),
    (
        "bypass in HT blocks",
        |h| h.body(COD)[8] = 0x41,
        "code-block style: 0x41",
    ),
    (
        "missing precinct sizes",
        |h| h.body(COD)[0] = 1,
        "is cut short",
    ),
    (
        "a reserved region style",
        |h| h.add(RGN, &[0, 1, 1]),
        "RGN style 1",
    ),
    (
        "a region shift of 64",
        |h| h.add(RGN, &[0, 0, 64]),
        "RGN: shift of 64",
    ),
    (
        "a POC without resolutions",
        |h| {
            let mut entry = POC_ENTRY;
            entry[4] = 0;
            h.add(POC, &entry);
        },
        "resolutions 0..0",
    ),
    (
        "a POC of a missing component",
        |h| {
            let mut entry = POC_ENTRY;
            (entry[1], entry[5]) = (1, 2);
            h.add(POC, &entry);
        },
        "components 1..2",
    ),
    (
        "a POC without layers",
        |h| {
            let mut entry = POC_ENTRY;
            entry[3] = 0;
            h.add(POC, &entry);
        },
        "layers 0..0",
    ),
    (
        "a DFS of index 0",
        |h| h.add_part2(DFS, &[0, 0, 1, 0x40]),
        "DFS: index 0",
    ),
    (
        "a DFS of 33 levels",
        |h| h.add_part2(DFS, &[&[0, 1, 33][..], &[0x55; 9]].concat()),
        "33 levels",
    ),
    (
        "a DFS level that splits neither way",
        |h| h.add_part2(DFS, &[0, 1, 1, 0]),
        "splits neither way",
    ),
    (
        "two DFS of one index",
        |h| {
            h.add_part2(DFS, &[0, 1, 1, 0x40]);
            h.add(DFS, &[0, 1, 1, 0x40]);
        },
        "DFS: appears twice",
    ),
    (
        "a reversible ATK of floats",
        |h| h.add_part2(ATK, &[0x1A, 2, 0]),
        "reversible kernel with number type 2",
    ),
    (
        "an ATK shift of 63",
        |h| h.add_part2(ATK, &[0x18, 2, 1, 63, 0, 0]),
        "ATK: shift of 63",
    ),
    (
        "an ATK scaled by infinity",
        |h| h.add_part2(ATK, &[0x0A, 2, 0x7F, 0x80, 0, 0, 0]),
        "number: value inf",
    ),
    (
        "a CBD without components",
        |h| h.add_part2(CBD, &[0, 0]),
        "CBD: 0 components",
    ),
    (
        "a CBD of 39 bits",
        |h| h.add_part2(CBD, &[0, 1, 38]),
        "CBD: 39 bits",
    ),
    (
        "an NLT of a missing component",
        |h| h.add_part2(NLT, &[0, 1, 7, 0]),
        "NLT: component 1 of 1",
    ),
    (
        "an NLT gamma of zero",
        |h| h.add_part2(NLT, &[&[0, 0, 7, 1][..], &[0; 15]].concat()),
        "zero divisor",
    ),
    (
        "an NLT table without a range",
        |h| {
            h.add_part2(
                NLT,
                &[&[0, 0, 7, 2, 0, 1][..], &[0; 8], &[8, 0, 0]].concat(),
            )
        },
        "table of 2 points",
    ),
    (
        "a DCO that is not a number",
        |h| h.add_part2(DCO, &[2, 0x7F, 0xC0, 0, 0]),
        "DCO: value NaN",
    ),
    (
        "a VMS of a missing component",
        |h| h.add_part2(VMS, &[0, 1, 0, 0, 0, 0, 0]),
        "VMS: component 1 of 1",
    ),
];

#[test]
fn a_corrupt_main_header_is_an_error() {
    for (case, damage, expected) in MAIN_HEADER_DAMAGE {
        let mut headers = Headers::new(1);
        damage(&mut headers);
        let bytes = headers.bytes();
        for parse in [Document::parse, Document::parse_strict] {
            assert_mentions(&parse(&bytes).expect_err(case), expected, case);
        }
    }
}

const TILE_HEADER_DAMAGE: &[HeaderDamage] = &[
    (
        "a PPT beside a PPM",
        |h| {
            h.add(PPM, &[0, 0, 0, 0, 1, 0]);
            h.parts[0].header.push((PPT, vec![0, 0]));
        },
        "the main header has PPM segments",
    ),
    (
        "two PPT of one index",
        |h| h.parts[0].header = vec![(PPT, vec![0, 0]); 2],
        "PPT: index 0 appears twice",
    ),
    (
        "a TLM in a tile-part",
        |h| h.parts[0].header.push((TLM, vec![0, 0x40, 0, 0, 0, 15])),
        "expected a tile-part header marker",
    ),
    (
        "a COD in the second tile-part",
        |h| {
            let cod = h.body(COD).clone();
            h.parts[1].header.push((COD, cod));
        },
        "COD: in tile-part 1 of tile 0",
    ),
    (
        "a missing first tile-part",
        |h| h.parts[0].index = 1,
        "tile-part 1 of tile 0 follows 0 others",
    ),
    (
        "two counts of tile-parts",
        |h| h.parts[1].count = 3,
        "tile 0 has 2 tile-parts, then 3",
    ),
    (
        "a tile-part two past the count",
        |h| {
            let mut last = h.parts[1].clone();
            last.index = 2;
            h.parts.push(last);
            h.parts.iter_mut().for_each(|part| part.count = 1);
        },
        "tile-part 2 of 1",
    ),
    (
        "a reserved profile",
        |h| h.body(SIZ)[1] = 0xFF,
        "Rsiz 0x00FF is a reserved value",
    ),
];

#[test]
fn a_corrupt_tile_part_header_is_a_warning() {
    for (case, damage, expected) in TILE_HEADER_DAMAGE {
        let mut headers = Headers::new(2);
        damage(&mut headers);
        assert_warns(&headers.bytes(), expected, case);
    }
}

type FileBox = ([u8; 4], Vec<u8>);

#[derive(Clone)]
struct File {
    brand: [u8; 4],
    header: Vec<FileBox>,
    before: Vec<FileBox>,
    after: Vec<FileBox>,
}

fn boxed((kind, body): &FileBox) -> Vec<u8> {
    [box_header(kind, body.len()), body.clone()].concat()
}

impl File {
    fn new() -> File {
        File {
            brand: *b"jp2 ",
            header: vec![
                (*b"ihdr", vec![0, 0, 0, 8, 0, 0, 0, 8, 0, 1, 7, 7, 0, 0]),
                (*b"colr", vec![1, 0, 0, 0, 0, 0, 17]),
            ],
            before: Vec::new(),
            after: Vec::new(),
        }
    }

    fn body(&mut self, kind: &[u8; 4]) -> &mut Vec<u8> {
        let found = self.header.iter_mut().find(|(k, _)| k == kind);
        &mut found.unwrap().1
    }

    fn add(&mut self, kind: &[u8; 4], body: &[u8]) {
        self.header.push((*kind, body.to_vec()));
    }

    fn header_box(&self) -> FileBox {
        (*b"jp2h", self.header.iter().flat_map(boxed).collect())
    }

    fn bytes(&self) -> Vec<u8> {
        let brand = [&self.brand[..], &[0; 4], b"jp2 "].concat();
        let mut out = jp2::SIGNATURE.to_vec();
        out.extend(boxed(&(*b"ftyp", brand)));
        out.extend(self.before.iter().flat_map(boxed));
        out.extend(boxed(&self.header_box()));
        out.extend(boxed(&(*b"jp2c", Headers::new(1).bytes())));
        out.extend(self.after.iter().flat_map(boxed));
        out
    }
}

#[test]
fn an_undamaged_file_has_no_warnings() {
    let bytes = File::new().bytes();
    let doc = Document::parse_strict(&bytes).unwrap();
    assert_eq!(doc.render(&bytes).unwrap().warnings, []);
}

const PALETTE: [u8; 5] = [0, 1, 1, 7, 0];

type FileDamage = (&'static str, fn(&mut File), &'static str);

const BOX_ERRORS: &[FileDamage] = &[
    ("no ihdr", |f| drop(f.header.remove(0)), "no ihdr box"),
    (
        "two jp2h",
        |f| f.after.push(f.header_box()),
        "second 'jp2h' box",
    ),
    (
        "an image without rows",
        |f| f.body(b"ihdr")[3] = 0,
        "8x0 image",
    ),
    (
        "no components",
        |f| f.body(b"ihdr")[9] = 0,
        "ihdr: 0 components",
    ),
    ("39 bits", |f| f.body(b"ihdr")[10] = 38, "ihdr: 39 bits"),
    (
        "another compression",
        |f| f.body(b"ihdr")[11] = 6,
        "compression type 6",
    ),
    (
        "a flag of 2",
        |f| f.body(b"ihdr")[12] = 2,
        "ihdr: flag of 2",
    ),
    (
        "a longer ihdr",
        |f| f.body(b"ihdr").push(0),
        "ihdr: 1 bytes past the end",
    ),
    (
        "two depths for one component",
        |f| f.add(b"bpcc", &[7, 7]),
        "2 depths for 1 components",
    ),
    (
        "two bpcc",
        |f| {
            f.add(b"bpcc", &[7]);
            f.add(b"bpcc", &[7]);
        },
        "second 'bpcc' box",
    ),
    (
        "an empty ICC profile",
        |f| *f.body(b"colr") = vec![2, 0, 0],
        "empty ICC profile",
    ),
    (
        "half a CIELab range",
        |f| *f.body(b"colr") = vec![1, 0, 0, 0, 0, 0, 14, 0, 0],
        "2 bytes of CIELab ranges",
    ),
    (
        "a palette without entries",
        |f| f.add(b"pclr", &[0, 0, 1, 7]),
        "pclr: 0 entries",
    ),
    (
        "a palette of 1025 entries",
        |f| f.add(b"pclr", &[4, 1, 1, 7]),
        "pclr: 1025 entries",
    ),
    (
        "a longer palette",
        |f| f.add(b"pclr", &[&PALETTE[..], &[0]].concat()),
        "pclr: 1 bytes past the end",
    ),
    (
        "a mapping of type 2",
        |f| f.add(b"cmap", &[0, 0, 2, 0]),
        "cmap: flag of 2",
    ),
    (
        "a missing palette column",
        |f| {
            f.add(b"pclr", &PALETTE);
            f.add(b"cmap", &[0, 0, 1, 1]);
        },
        "palette column 1 of 1",
    ),
    (
        "a mapping of a missing component",
        |f| {
            f.add(b"pclr", &PALETTE);
            f.add(b"cmap", &[0, 1, 1, 0]);
        },
        "component 1 is not in the image",
    ),
    (
        "an empty cdef",
        |f| f.add(b"cdef", &[0, 0]),
        "cdef: no channels",
    ),
    (
        "a reserved channel type",
        |f| f.add(b"cdef", &[0, 1, 0, 0, 0, 3, 0, 1]),
        "channel type 3",
    ),
    (
        "a channel of two types",
        |f| f.add(b"cdef", &[0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
        "channel 0 has two types",
    ),
    (
        "requirement masks of 3 bytes",
        |f| f.before.push((*b"rreq", vec![3; 12])),
        "masks of 3 bytes",
    ),
    (
        "a missing data reference",
        |f| f.before.push((*b"dtbl", vec![0, 1])),
        "0 of 1 data references",
    ),
    (
        "33 nested superboxes",
        |f| {
            let mut nested = (*b"jpch", Vec::new());
            for _ in 0..33 {
                nested = (*b"jpch", boxed(&nested));
            }
            f.before.push(nested);
        },
        "nested more than 32 levels",
    ),
];

#[test]
fn a_corrupt_picture_box_is_an_error() {
    for (case, damage, expected) in BOX_ERRORS {
        let mut file = File::new();
        damage(&mut file);
        let error = Document::parse(&file.bytes()).expect_err(case);
        assert_mentions(&error, expected, case);
    }
}

#[test]
fn a_nested_box_of_length_zero_is_an_error() {
    let mut bytes = File::new().bytes();
    let colr = bytes.windows(4).position(|w| w == b"colr").unwrap();
    bytes[colr - 4..colr].fill(0);
    let error = Document::parse(&bytes).unwrap_err();
    assert_mentions(&error, "has length 0", "length 0");
}

#[test]
fn a_jp2h_after_the_codestream_is_an_error() {
    let file = File::new();
    let mut bytes = file.bytes();
    let header = boxed(&file.header_box());
    let at = bytes.windows(4).position(|w| w == b"jp2h").unwrap() - 4;
    bytes.drain(at..at + header.len());
    bytes.extend(header);
    let error = Document::parse(&bytes).unwrap_err();
    assert_mentions(&error, "follows the codestream", "order");
}

#[test]
fn a_definition_of_a_missing_channel_is_an_error() {
    let mut file = File::new();
    file.add(b"cdef", &[0, 1, 0, 1, 0, 0, 0, 1]);
    let bytes = file.bytes();
    let error = Document::parse(&bytes).unwrap().render(&bytes).unwrap_err();
    assert_mentions(&error, "channel 1 of 1", "cdef");
}

fn uuid_box(id: [u8; 16], body: &[u8]) -> FileBox {
    (*b"uuid", [&id[..], body].concat())
}

const BOX_WARNINGS: &[FileDamage] = &[
    (
        "another width",
        |f| f.body(b"ihdr")[7] = 9,
        "9x8 for a codestream of 8x8",
    ),
    (
        "another component count",
        |f| f.body(b"ihdr")[9] = 2,
        "2 components for a codestream of 1",
    ),
    (
        "another depth",
        |f| f.body(b"ihdr")[10] = 8,
        "ihdr: component 0 is",
    ),
    (
        "two ihdr",
        |f| {
            let ihdr = f.body(b"ihdr").clone();
            f.add(b"ihdr", &ihdr);
        },
        "second 'ihdr' box",
    ),
    (
        "a palette without a mapping",
        |f| f.add(b"pclr", &PALETTE),
        "one of pclr and cmap is missing",
    ),
    (
        "a longer cdef",
        |f| f.add(b"cdef", &[0, 1, 0, 0, 0, 0, 0, 1, 0]),
        "cdef: 1 bytes past the end",
    ),
    (
        "a resolution over zero",
        |f| {
            let resolution = (*b"resc", vec![0, 1, 0, 0, 0, 1, 0, 1, 0, 0]);
            f.add(b"res ", &boxed(&resolution));
        },
        "res: 1/1 by 1/0",
    ),
    (
        "a label that is not text",
        |f| f.after.push((*b"lbl ", vec![0xFF])),
        "lbl: text is not UTF-8",
    ),
    (
        "a region without columns",
        |f| {
            f.after
                .push((*b"roid", [&[1, 1, 0, 0][..], &[0; 16]].concat()))
        },
        "roid: 0x0 region",
    ),
    (
        "a list of half a number",
        |f| f.after.push((*b"nlst", vec![0, 0])),
        "nlst is cut short",
    ),
    (
        "XMP that is not text",
        |f| f.after.push(uuid_box(excalibur::io::XMP_UUID, &[0xFF])),
        "XMP: text is not UTF-8",
    ),
    (
        "EXIF without a byte order",
        |f| {
            f.after
                .push(uuid_box(excalibur::io::EXIF_UUID, b"Exif\0\0XX*\0"))
        },
        "no byte-order mark",
    ),
    (
        "a photo directory past the end",
        |f| {
            let mut exif = b"II*\0\x08\0\0\0\x01\0\x69\x87\x04\0\x01\0\0\0\xFF\0\0\0".to_vec();
            exif.extend([0; 4]);
            f.after.push(uuid_box(excalibur::io::EXIF_UUID, &exif));
        },
        "is cut short",
    ),
    (
        "a photo directory that is text",
        |f| {
            let mut exif = b"II*\0\x08\0\0\0\x01\0\x69\x87\x02\0\x01\0\0\0\x08\0\0\0".to_vec();
            exif.extend([0; 4]);
            f.after.push(uuid_box(excalibur::io::EXIF_UUID, &exif));
        },
        "tag 34665 is no directory offset",
    ),
    (
        "IPTC without a dataset",
        |f| f.after.push(uuid_box(excalibur::io::IPTC_UUID, &[0, 0])),
        "IPTC: no dataset first",
    ),
    (
        "an IPTC dataset past the end",
        |f| {
            let dataset = [0x1C, 2, 5, 0, 4, b'a', b'b', b'c'];
            f.after.push(uuid_box(excalibur::io::IPTC_UUID, &dataset));
        },
        "IPTC: a dataset is cut short",
    ),
    (
        "bytes between IPTC datasets",
        |f| {
            let datasets = [0x1C, 2, 5, 0, 1, b'a', 7, 0x1C, 2, 5, 0, 1, b'a'];
            f.after.push(uuid_box(excalibur::io::IPTC_UUID, &datasets));
        },
        "IPTC: bytes between datasets",
    ),
    (
        "an IPTC length of 5 bytes",
        |f| {
            let dataset = [0x1C, 2, 5, 0x80, 5, 0, 0, 0, 0, 1, b'a'];
            f.after.push(uuid_box(excalibur::io::IPTC_UUID, &dataset));
        },
        "IPTC: a dataset length is too long",
    ),
    (
        "GML without a root",
        |f| {
            let label = (*b"lbl ", b"gml.data".to_vec());
            f.after.push((*b"asoc", boxed(&label)));
        },
        "GML: 0 root instances",
    ),
    (
        "GML of a bare label",
        |f| {
            let labels = [b"gml.data", b"gml.root"].map(|l| boxed(&(*b"lbl ", l.to_vec())));
            f.after.push((*b"asoc", labels.concat()));
        },
        "GML: a child of gml.data is no association",
    ),
    (
        "a JUMBF child past the end",
        |f| {
            f.after
                .push((*b"jumb", [&[0, 0, 0, 99][..], b"jumd"].concat()))
        },
        "cut short",
    ),
];

#[test]
fn a_corrupt_descriptive_box_is_a_warning() {
    let clean = File::new().bytes();
    let picture = Document::parse(&clean).unwrap().decode(&clean).unwrap();
    for (case, damage, expected) in BOX_WARNINGS {
        let mut file = File::new();
        damage(&mut file);
        let bytes = file.bytes();
        assert_warns(&bytes, expected, case);
        let decoded = Document::parse(&bytes).unwrap().decode(&bytes).unwrap();
        assert!(decoded == picture, "{case}: other samples");
    }
}

#[test]
fn padded_and_long_iptc_datasets_have_no_warnings() {
    let padded = [0x1C, 2, 5, 0, 1, b'a', 0, 0];
    let long = [0x1C, 2, 5, 0x80, 4, 0, 0, 0, 1, b'a'];
    for iptc in [&padded[..], &long] {
        let mut file = File::new();
        file.after.push(uuid_box(excalibur::io::IPTC_UUID, iptc));
        Document::parse_strict(&file.bytes()).unwrap();
    }
}

#[test]
fn gml_documents_are_found_by_label() {
    let other = GmlDocument {
        label: "schema.xsd",
        xml: "<schema/>",
    };
    let mut bytes = File::new().bytes();
    bytes.extend(jp2::gml_box("<root/>", &[other]));
    let doc = Document::parse_strict(&bytes).unwrap();
    let file = doc.jp2.unwrap();
    let documents = file.gml().unwrap();
    let found: Vec<_> = documents.iter().map(|d| (d.label, d.xml)).collect();
    let root = ("gml.root-instance", "<root/>");
    assert_eq!(found, [root, ("schema.xsd", "<schema/>")]);
}

#[test]
fn rights_and_jumbf_boxes_are_metadata() {
    let description = boxed(&(*b"jumd", vec![7; 17]));
    let mut file = File::new();
    file.after = vec![
        (*b"jp2i", b"rights".to_vec()),
        (*b"jumb", description.clone()),
    ];
    let bytes = file.bytes();
    let metadata = Document::parse_strict(&bytes)
        .unwrap()
        .jp2
        .unwrap()
        .metadata;
    let [Meta::IntellectualProperty(rights), Meta::Jumbf(jumbf)] = &metadata[..] else {
        panic!("{metadata:?}");
    };
    assert_eq!(&bytes[rights.clone()], b"rights");
    assert_eq!(bytes[jumbf.clone()], description);
}

fn with_long_codestream_box(length: u64) -> Vec<u8> {
    let mut bytes = File::new().bytes();
    let kind = bytes.windows(4).position(|w| w == b"jp2c").unwrap();
    bytes[kind - 4..kind].copy_from_slice(&1u32.to_be_bytes());
    bytes.splice(kind + 4..kind + 4, length.to_be_bytes());
    bytes
}

#[test]
fn a_box_with_a_64_bit_length_is_read() {
    let clean = File::new().bytes();
    let picture = Document::parse(&clean).unwrap().decode(&clean).unwrap();
    let bytes = with_long_codestream_box(16 + Headers::new(1).bytes().len() as u64);
    let doc = Document::parse_strict(&bytes).unwrap();
    assert!(doc.decode(&bytes).unwrap() == picture);
    let error = Document::parse(&with_long_codestream_box(15)).unwrap_err();
    assert_mentions(&error, "has length 15", "a length below the header's");
}

#[test]
fn a_box_over_4_gb_has_a_64_bit_length() {
    let largest = u32::MAX as usize - 8;
    let short = box_header(b"jp2c", largest);
    assert_eq!(short, [&[0xFF; 4][..], b"jp2c"].concat());
    let long = box_header(b"jp2c", largest + 1);
    let length = (largest as u64 + 1 + 16).to_be_bytes();
    assert_eq!(long, [&[0, 0, 0, 1][..], b"jp2c", &length].concat());
}
