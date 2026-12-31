#[path = "common/boxes.rs"]
#[allow(dead_code)]
mod boxes;

use boxes::boxed;
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};
use excalibur::jp2::SIGNATURE;
use excalibur::mj2::Movie;
use excalibur::{Document, Error, RenderOptions, Space};

const GROK: &[u8] = include_bytes!("fixtures/grok_three_frames.mj2");

fn full(kind: &[u8; 4], version: u8, flags: u8, fields: &[u32]) -> Vec<u8> {
    let mut body = vec![version, 0, 0, flags];
    body.extend(fields.iter().flat_map(|f| f.to_be_bytes()));
    boxed(kind, &body)
}

fn grey(frame: usize) -> Image {
    let data = (0..20 * 12).map(|i| (i * 3 + frame as i32 * 31) & 255);
    Image {
        components: vec![Component {
            width: 20,
            height: 12,
            precision: 8,
            signed: false,
            data: data.collect(),
        }],
    }
}

fn coded(frame: usize) -> Vec<u8> {
    encode::encode(&grey(frame), &Options::default()).unwrap()
}

struct Layout {
    frames_in_chunks: Vec<usize>,
    chunk_runs: Vec<[u32; 3]>,
    durations: Vec<[u32; 2]>,
    is_64_bit: bool,
    reference_flags: u8,
    handlers: Vec<&'static [u8; 4]>,
    fields_per_frame: usize,
}

impl Default for Layout {
    fn default() -> Layout {
        Layout {
            frames_in_chunks: vec![1, 1, 1],
            chunk_runs: vec![[1, 1, 1]],
            durations: vec![[3, 1000]],
            is_64_bit: false,
            reference_flags: 1,
            handlers: vec![b"vide"],
            fields_per_frame: 1,
        }
    }
}

fn sample_entry() -> Vec<u8> {
    let mut header = boxed(b"ihdr", &[0, 0, 0, 12, 0, 0, 0, 20, 0, 1, 7, 7, 0, 0]);
    header.extend(boxed(b"colr", &[1, 0, 0, 0, 0, 0, 17]));
    let mut entry = vec![0; 78];
    entry.extend(boxed(b"jp2h", &header));
    boxed(b"mjp2", &entry)
}

impl Layout {
    fn file(&self) -> Vec<u8> {
        let mut file = SIGNATURE.to_vec();
        file.extend(boxed(b"ftyp", b"mjp2\0\0\0\0mjp2"));
        let mut media = Vec::new();
        let (mut offsets, mut sizes) = (Vec::new(), Vec::new());
        for &frames in &self.frames_in_chunks {
            media.extend(b"between chunks");
            offsets.push((file.len() + 8 + media.len()) as u32);
            for _ in 0..frames {
                let field = boxed(b"jp2c", &coded(sizes.len()));
                let sample = field.repeat(self.fields_per_frame);
                sizes.push(sample.len() as u32);
                media.extend(sample);
            }
        }
        file.extend(boxed(b"mdat", &media));

        let mut description = vec![0, 0, 0, 0, 0, 0, 0, 1];
        description.extend(sample_entry());
        let counted = |rows: Vec<u32>, count: usize| [vec![count as u32], rows].concat();
        let mut samples = boxed(b"stsd", &description);
        let durations = counted(self.durations.concat(), self.durations.len());
        samples.extend(full(b"stts", 0, 0, &durations));
        let runs = counted(self.chunk_runs.concat(), self.chunk_runs.len());
        samples.extend(full(b"stsc", 0, 0, &runs));
        let sizes = [vec![0, sizes.len() as u32], sizes].concat();
        samples.extend(full(b"stsz", 0, 0, &sizes));
        let chunks = offsets.len();
        if self.is_64_bit {
            let wide = offsets.iter().flat_map(|&o| [0, o]).collect();
            samples.extend(full(b"co64", 0, 0, &counted(wide, chunks)));
        } else {
            samples.extend(full(b"stco", 0, 0, &counted(offsets, chunks)));
        }

        let mut references = vec![0, 0, 0, 0, 0, 0, 0, 1];
        references.extend(full(b"url ", 0, self.reference_flags, &[]));
        let mut information = boxed(b"dinf", &boxed(b"dref", &references));
        information.extend(boxed(b"stbl", &samples));
        let times = match self.is_64_bit {
            true => full(b"mdhd", 1, 0, &[0, 0, 0, 0, 25000, 0, 3000, 0]),
            false => full(b"mdhd", 0, 0, &[0, 0, 25000, 3000, 0]),
        };
        let mut movie = Vec::new();
        for handler in &self.handlers {
            let kind = u32::from_be_bytes(**handler);
            let mut track = times.clone();
            track.extend(full(b"hdlr", 0, 0, &[0, kind, 0, 0, 0, 0]));
            track.extend(boxed(b"minf", &information));
            movie.extend(boxed(b"trak", &boxed(b"mdia", &track)));
        }
        file.extend(boxed(b"moov", &movie));
        file
    }

    fn error(&self) -> String {
        Movie::parse(&self.file()).unwrap_err().to_string()
    }
}

fn check_frames(file: &[u8], count: usize) {
    let movie = Movie::parse(file).unwrap();
    assert_eq!(movie.frames.len(), count);
    for frame in 0..count {
        let doc = movie.frame_strict(file, frame).unwrap();
        let image = doc.decode_view(file, &Default::default()).unwrap();
        assert_eq!(image.components[0].data, grey(frame).components[0].data);
    }
}

#[test]
fn every_frame_of_a_grok_movie_decodes() {
    let movie = Movie::parse(GROK).unwrap();
    assert_eq!((movie.timescale, movie.frames.len()), (30000, 3));
    assert!((movie.seconds() - 0.1).abs() < 1e-9);
    for f in 0..3 {
        let doc = movie.frame_strict(GROK, f as usize).unwrap();
        let options = RenderOptions::default();
        let picture = doc
            .render_view_as(GROK, &Default::default(), options)
            .unwrap();
        assert!(matches!(picture.space, Space::Srgb));
        let at = |c: usize, x: i32, y: i32| picture.image.components[c].data[(y * 24 + x) as usize];
        for (x, y) in (0..16).flat_map(|y| (0..24).map(move |x| (x, y))) {
            let expected = [x * 9 + f * 20, y * 13 + f * 40, x * y + f].map(|v| v & 255);
            assert_eq!([at(0, x, y), at(1, x, y), at(2, x, y)], expected);
        }
    }
}

#[test]
fn frames_are_found_in_chunks_of_different_lengths() {
    let layout = Layout {
        frames_in_chunks: vec![2, 2, 1, 3],
        chunk_runs: vec![[1, 2, 1], [3, 1, 1], [4, 3, 1]],
        durations: vec![[5, 1000], [3, 500]],
        ..Layout::default()
    };
    let file = layout.file();
    check_frames(&file, 8);
    let movie = Movie::parse(&file).unwrap();
    let durations: Vec<u32> = movie.frames.iter().map(|f| f.duration).collect();
    assert_eq!(durations, [1000, 1000, 1000, 1000, 1000, 500, 500, 500]);
}

#[test]
fn wide_offsets_and_times_are_read() {
    let layout = Layout {
        is_64_bit: true,
        ..Layout::default()
    };
    let file = layout.file();
    check_frames(&file, 3);
    assert_eq!(Movie::parse(&file).unwrap().timescale, 25000);
}

#[test]
fn a_sound_track_is_passed_over() {
    let layout = Layout {
        handlers: vec![b"soun", b"vide"],
        ..Layout::default()
    };
    check_frames(&layout.file(), 3);
}

#[test]
fn movies_that_cannot_be_read_say_why() {
    let layout = Layout {
        reference_flags: 0,
        ..Layout::default()
    };
    assert!(layout.error().contains("another file"));
    let layout = Layout {
        handlers: vec![b"vide", b"vide"],
        ..Layout::default()
    };
    assert!(layout.error().contains("2 video tracks"));
    let layout = Layout {
        fields_per_frame: 2,
        ..Layout::default()
    };
    let file = layout.file();
    let error = Movie::parse(&file).unwrap().frame(&file, 0).unwrap_err();
    assert!(error.to_string().contains("2 codestreams"));
    assert!(matches!(
        Document::parse(GROK),
        Err(Error::Unsupported { .. })
    ));
}

#[test]
fn tables_that_disagree_are_errors() {
    let too_few_in_chunks = Layout {
        chunk_runs: vec![[1, 1, 1], [3, 0, 1]],
        ..Layout::default()
    };
    assert!(too_few_in_chunks.error().contains("2 of 3 frames"));
    let too_many_in_chunks = Layout {
        chunk_runs: vec![[1, u32::MAX, 1]],
        ..Layout::default()
    };
    assert!(too_many_in_chunks.error().contains("more than the 3"));
    let too_many_durations = Layout {
        durations: vec![[u32::MAX, 1]],
        ..Layout::default()
    };
    assert!(too_many_durations.error().contains("more durations"));
    let no_such_description = Layout {
        chunk_runs: vec![[1, 1, 2]],
        ..Layout::default()
    };
    assert!(no_such_description.error().contains("description 2"));
}

#[test]
fn damaged_movies_never_panic() {
    let file = Layout::default().file();
    for end in 0..file.len() {
        assert!(Movie::parse(&file[..end]).is_err());
    }
    let tables = file.windows(4).position(|w| w == b"moov").unwrap();
    let mut read = 0;
    for at in tables..file.len() {
        for value in [0, 1, 0x7F, 0xFF] {
            let mut damaged = file.clone();
            damaged[at] = value;
            if let Ok(movie) = Movie::parse(&damaged) {
                read += (0..movie.frames.len().min(3))
                    .filter(|&frame| movie.frame(&damaged, frame).is_ok())
                    .count();
            }
        }
    }
    assert!(read > 0);
}
