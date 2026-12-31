use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use excalibur::api::{Region, View};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options, wrap_jp2};
use excalibur::io::Source;
use excalibur::io::remote::{Remote, RemoteOptions};
use excalibur::io::s3::{S3Access, S3Credentials, S3Options};
use excalibur::{Document, Threads, with_threads};

#[derive(Clone, Copy, PartialEq)]
enum Answer {
    Range,
    Status(u16),
    CutShort,
    WholeFile,
}

struct Server {
    url: String,
    asked: Arc<Mutex<Vec<Range<usize>>>>,
    most_at_once: Arc<AtomicUsize>,
}

struct Request {
    span: Range<usize>,
    head: String,
}

fn request(stream: &TcpStream) -> Option<Request> {
    let mut head = String::new();
    for line in BufReader::new(stream).lines() {
        let line = line.ok()?;
        if line.is_empty() {
            break;
        }
        head += &line.to_ascii_lowercase();
        head.push('\n');
    }
    let span = head.lines().find_map(|l| l.strip_prefix("range: bytes="))?;
    let (start, last) = span.split_once('-')?;
    Some(Request {
        span: start.parse().ok()?..last.parse::<usize>().ok()? + 1,
        head,
    })
}

fn reply(mut stream: TcpStream, file: &[u8], span: Range<usize>, answer: Answer) {
    let sent = &file[span.start..span.end.min(file.len())];
    let end = "Connection: close\r\n\r\n";
    let head = match answer {
        Answer::Status(code) => format!("HTTP/1.1 {code} No\r\nContent-Length: 0\r\n{end}"),
        Answer::WholeFile => format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n{end}", file.len()),
        Answer::Range | Answer::CutShort => format!(
            "HTTP/1.1 206 Partial\r\nETag: \"one\"\r\nContent-Length: {}\r\n\
             Content-Range: bytes {}-{}/{}\r\n{end}",
            sent.len(),
            span.start,
            span.start + sent.len() - 1,
            file.len()
        ),
    };
    let body = match answer {
        Answer::Range => sent,
        Answer::CutShort => &sent[..sent.len() / 2],
        Answer::Status(_) => &[],
        Answer::WholeFile => file,
    };
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
}

fn serve(
    file: Vec<u8>,
    delay: Duration,
    answer: impl Fn(usize, &Request) -> Answer + Send + Sync + 'static,
) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = Server {
        url: format!("http://{}/picture.jp2", listener.local_addr().unwrap()),
        asked: Arc::default(),
        most_at_once: Arc::default(),
    };
    let (asked, most) = (server.asked.clone(), server.most_at_once.clone());
    let (file, answer, open) = (
        Arc::new(file),
        Arc::new(answer),
        Arc::new(AtomicUsize::new(0)),
    );
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (asked, most) = (asked.clone(), most.clone());
            let (file, answer, open) = (file.clone(), answer.clone(), open.clone());
            std::thread::spawn(move || {
                let Some(request) = request(&stream) else {
                    return;
                };
                most.fetch_max(open.fetch_add(1, SeqCst) + 1, SeqCst);
                let index = {
                    let mut asked = asked.lock().unwrap();
                    asked.push(request.span.clone());
                    asked.len() - 1
                };
                std::thread::sleep(delay);
                open.fetch_sub(1, SeqCst);
                reply(stream, &file, request.span.clone(), answer(index, &request));
            });
        }
    });
    server
}

fn file(bytes: usize) -> Vec<u8> {
    (0..bytes).map(|i| (i % 251) as u8).collect()
}

fn options() -> RemoteOptions {
    RemoteOptions {
        first_read_bytes: 100,
        retry_delay: Duration::from_millis(1),
        ..RemoteOptions::default()
    }
}

fn read(remote: &Remote, spans: &[(u64, u64)]) -> std::io::Result<Vec<(u64, Vec<u8>)>> {
    let mut out = Vec::new();
    let spans = spans.iter().map(|&(start, end)| start..end).collect();
    remote.read(spans, |start, bytes| {
        out.push((start, bytes.to_vec()));
        Ok(())
    })?;
    out.sort();
    Ok(out)
}

fn error<T>(result: std::io::Result<T>) -> String {
    result.err().expect("an error").to_string()
}

#[test]
fn near_spans_are_merged_and_long_ones_split() {
    let bytes = file(10_000);
    let server = serve(bytes.clone(), Duration::ZERO, |_, _| Answer::Range);
    let options = RemoteOptions {
        merge_gap_bytes: 50,
        request_bytes: 1000,
        ..options()
    };
    let remote = Remote::open(&server.url, options).unwrap();
    assert_eq!(
        (remote.len(), remote.first_bytes()),
        (10_000, &bytes[..100])
    );
    let got = read(&remote, &[(5000, 7500), (200, 300), (350, 400), (451, 460)]).unwrap();
    let expected = [200..400, 451..460, 5000..6000, 6000..7000, 7000..7500];
    let expected = expected.map(|s: Range<usize>| (s.start as u64, bytes[s].to_vec()));
    assert_eq!(got, expected);
    assert_eq!(server.asked.lock().unwrap().len(), 6);
}

#[test]
fn a_file_shorter_than_the_first_read_opens() {
    let server = serve(file(40), Duration::ZERO, |_, _| Answer::Range);
    let remote = Remote::open(&server.url, options()).unwrap();
    assert_eq!((remote.len(), remote.first_bytes()), (40, &file(40)[..]));
    assert!(error(read(&remote, &[(30, 41)])).contains("of a file of 40"));
}

#[test]
fn requests_run_at_once_up_to_the_limit() {
    let delay = Duration::from_millis(50);
    let server = serve(file(100_000), delay, |_, _| Answer::Range);
    let options = RemoteOptions {
        concurrent_requests: 5,
        merge_gap_bytes: 0,
        ..options()
    };
    let remote = Remote::open(&server.url, options).unwrap();
    let spans: Vec<_> = (0..20).map(|i| (i * 1000, i * 1000 + 10)).collect();
    assert_eq!(read(&remote, &spans).unwrap().len(), 20);
    assert_eq!(server.most_at_once.load(SeqCst), 5);
}

#[test]
fn passing_failures_are_tried_again() {
    let server = serve(file(1000), Duration::ZERO, |index, _| match index {
        1 => Answer::Status(503),
        2 => Answer::CutShort,
        _ => Answer::Range,
    });
    let remote = Remote::open(&server.url, options()).unwrap();
    assert_eq!(
        read(&remote, &[(500, 600)]).unwrap(),
        [(500, file(1000)[500..600].to_vec())]
    );
    assert_eq!(server.asked.lock().unwrap().len(), 4);
}

#[test]
fn tries_run_out() {
    let server = serve(file(1000), Duration::ZERO, |_, _| Answer::Status(500));
    let options = RemoteOptions {
        tries: 3,
        ..options()
    };
    assert!(error(Remote::open(&server.url, options)).contains("after 3 tries"));
    assert_eq!(server.asked.lock().unwrap().len(), 3);
}

#[test]
fn lasting_failures_are_not_tried_again() {
    for (answer, why) in [
        (Answer::Status(403), "403"),
        (Answer::Status(404), "404"),
        (Answer::WholeFile, "ignores byte ranges"),
    ] {
        let server = serve(file(1000), Duration::ZERO, move |_, _| answer);
        let url = format!("{}?signature=secret", server.url);
        let error = error(Remote::open(&url, options()));
        assert!(error.contains(why) && !error.contains("secret"), "{error}");
        assert_eq!(server.asked.lock().unwrap().len(), 1);
    }
}

#[test]
fn a_file_that_changes_is_an_error() {
    let server = serve(file(1000), Duration::ZERO, |index, request| {
        let is_checked = request.head.contains("if-match: \"one\"");
        match (index, is_checked) {
            (0, false) => Answer::Range,
            (_, true) => Answer::Status(412),
            _ => Answer::Status(400),
        }
    });
    let remote = Remote::open(&server.url, options()).unwrap();
    assert!(error(read(&remote, &[(500, 600)])).contains("changed"));
}

#[test]
fn headers_are_sent_with_every_request() {
    let server = serve(file(1000), Duration::ZERO, |_, request| {
        match request.head.contains("authorization: bearer abc") {
            true => Answer::Range,
            false => Answer::Status(401),
        }
    });
    let options = RemoteOptions {
        headers: vec![("Authorization".into(), "Bearer abc".into())],
        ..options()
    };
    let remote = Remote::open(&server.url, options).unwrap();
    assert_eq!(read(&remote, &[(500, 600)]).unwrap().len(), 1);
}

fn picture() -> Image {
    let component = |c: u32| Component {
        width: 700,
        height: 500,
        precision: 8,
        signed: false,
        data: (0..700 * 500)
            .map(|i: u32| (i.wrapping_mul(2_654_435_761 + c) >> 26) as i32 + (i / 700 / 4) as i32)
            .collect(),
    };
    Image {
        components: (0..3).map(component).collect(),
    }
}

fn views() -> Vec<View> {
    vec![
        View::default(),
        View {
            reduce: 2,
            ..View::default()
        },
        View {
            region: Some(Region {
                x: 300,
                y: 210,
                width: 90,
                height: 70,
            }),
            ..View::default()
        },
        View {
            layers: Some(1),
            ..View::default()
        },
    ]
}

fn check_url_decodes_as_its_file(bytes: &[u8], case: &str) {
    let server = serve(bytes.to_vec(), Duration::ZERO, |_, _| Answer::Range);
    for ahead_bytes in [RemoteOptions::default().ahead_bytes, 20_000] {
        let options = RemoteOptions {
            request_bytes: 5000,
            ahead_bytes,
            ..options()
        };
        let source = Source::open_remote(&server.url, options).unwrap();
        for view in views() {
            let mut doc = Document::parse_main_header(&source).unwrap();
            doc.walk_view(&source, &view).unwrap();
            let expected = Document::parse(bytes).unwrap();
            let expected = expected.decode_view(bytes, &view).unwrap();
            let decoded = doc.decode_view(&source, &view).unwrap();
            assert!(decoded == expected, "{case} {ahead_bytes} {view:?}");
        }
    }
}

#[test]
fn a_url_decodes_as_its_file() {
    let image = picture();
    for (tile_size, tlm, plt, is_boxed) in [
        (Some((64, 64)), true, true, true),
        (Some((128, 128)), true, false, false),
        (Some((128, 128)), false, true, true),
        (None, false, false, true),
    ] {
        let options = Options {
            tile_size,
            tlm,
            plt,
            layers: vec![encode::Layer::Ratio(8.0), encode::Layer::Ratio(2.0)],
            reversible: false,
            ..Options::default()
        };
        let mut bytes = encode::encode(&image, &options).unwrap();
        if is_boxed {
            bytes = wrap_jp2(&image, &bytes, &options).unwrap();
        }
        let case = format!("{tile_size:?} {tlm} {plt}");
        check_url_decodes_as_its_file(&bytes, &case);
    }
}

#[test]
fn urls_of_every_packet_header_layout_decode_as_their_files() {
    let image = picture();
    let split = Options {
        tile_size: Some((128, 128)),
        tlm: true,
        layers: vec![encode::Layer::Ratio(8.0), encode::Layer::Ratio(2.0)],
        reversible: false,
        tile_parts: Some(encode::TilePartSplit::Resolution),
        ..Options::default()
    };
    let layouts = [
        ("tile-parts", split.clone()),
        (
            "interleaved tile-parts with PLT",
            Options {
                interleave: true,
                plt: true,
                ..split.clone()
            },
        ),
        (
            "PLM",
            Options {
                plm: true,
                ..split.clone()
            },
        ),
        (
            "PPM",
            Options {
                packed: Some(encode::Packed::Main),
                ..split.clone()
            },
        ),
        (
            "PPT",
            Options {
                packed: Some(encode::Packed::Tile),
                ..split
            },
        ),
    ];
    for (case, options) in layouts {
        for tlm in [true, false] {
            let options = Options {
                tlm,
                ..options.clone()
            };
            let bytes = encode::encode(&image, &options).unwrap();
            check_url_decodes_as_its_file(&bytes, &format!("{case} {tlm}"));
        }
    }
}

#[test]
fn a_region_reads_a_small_part_of_the_file() {
    let options = Options {
        tile_size: Some((64, 64)),
        tlm: true,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let server = serve(bytes.clone(), Duration::ZERO, |_, _| Answer::Range);
    let remote_options = RemoteOptions {
        first_read_bytes: 4096,
        merge_gap_bytes: 0,
        ..self::options()
    };
    let source = Source::open_remote(&server.url, remote_options).unwrap();
    let view = View {
        region: Some(Region {
            x: 200,
            y: 200,
            width: 40,
            height: 40,
        }),
        ..View::default()
    };
    let mut doc = Document::parse_main_header(&source).unwrap();
    doc.walk_view(&source, &view).unwrap();
    doc.decode_view(&source, &view).unwrap();
    let asked = server.asked.lock().unwrap();
    let read: usize = asked.iter().map(|span| span.len()).sum();
    assert!(read < bytes.len() / 10, "{read} of {}", bytes.len());
}

#[test]
fn tile_headers_listed_in_a_tlm_are_read_at_once() {
    let options = Options {
        tile_size: Some((64, 64)),
        tlm: true,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let server = serve(bytes, Duration::from_millis(20), |_, _| Answer::Range);
    let remote_options = RemoteOptions {
        concurrent_requests: 10,
        merge_gap_bytes: 0,
        ..self::options()
    };
    let source = Source::open_remote(&server.url, remote_options).unwrap();
    let mut doc = Document::parse_main_header(&source).unwrap();
    assert_eq!(server.most_at_once.load(SeqCst), 1);
    doc.walk_view(&source, &View::default()).unwrap();
    assert_eq!(server.most_at_once.load(SeqCst), 10);
}

fn bytes_asked_without_a_tlm(view: &View) -> (usize, usize) {
    let options = Options {
        tile_size: Some((64, 64)),
        tlm: false,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let server = serve(bytes.clone(), Duration::from_millis(5), |_, _| {
        Answer::Range
    });
    let remote_options = RemoteOptions {
        first_read_bytes: 4096,
        request_bytes: 5000,
        concurrent_requests: 4,
        ..self::options()
    };
    let source = Source::open_remote(&server.url, remote_options).unwrap();
    let mut doc = Document::parse_main_header(&source).unwrap();
    doc.walk_view(&source, view).unwrap();
    let expected = Document::parse(&bytes).unwrap();
    let expected = expected.decode_view(&bytes, view).unwrap();
    assert!(doc.decode_view(&source, view).unwrap() == expected);
    let asked = server.asked.lock().unwrap();
    (asked.iter().map(|span| span.len()).sum(), bytes.len())
}

#[test]
fn a_file_without_a_tlm_is_downloaded_once() {
    const EOC_BYTES: usize = 2;
    let (asked, file_bytes) = bytes_asked_without_a_tlm(&View::default());
    assert_eq!(asked, file_bytes + EOC_BYTES);
}

#[test]
fn a_download_stops_after_the_last_tile_of_the_view() {
    let view = View {
        region: Some(Region {
            x: 0,
            y: 0,
            width: 100,
            height: 60,
        }),
        ..View::default()
    };
    let (asked, file_bytes) = bytes_asked_without_a_tlm(&view);
    assert!(asked < file_bytes / 4, "{asked} of {file_bytes}");
}

#[test]
fn tiles_past_the_limit_of_bytes_ahead_are_still_decoded() {
    let options = Options {
        tile_size: Some((64, 64)),
        tlm: true,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let expected = Document::parse(&bytes).unwrap();
    let expected = expected.decode_view(&bytes, &View::default()).unwrap();
    for ahead_bytes in [0, 1, 20_000] {
        let server = serve(bytes.clone(), Duration::from_millis(1), |_, _| {
            Answer::Range
        });
        let remote_options = RemoteOptions {
            ahead_bytes,
            ..self::options()
        };
        let source = Source::open_remote(&server.url, remote_options).unwrap();
        for threads in [Threads::Serial, Threads::Count(4)] {
            let decoded = with_threads(threads, || {
                let mut doc = Document::parse_main_header(&source).unwrap();
                doc.walk_view(&source, &View::default()).unwrap();
                doc.decode_view(&source, &View::default()).unwrap()
            });
            assert!(decoded == expected, "{ahead_bytes} bytes ahead");
        }
    }
}

#[test]
fn a_tile_that_cannot_be_downloaded_fails_the_decode() {
    let options = Options {
        tile_size: Some((64, 64)),
        tlm: true,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let last_tile = bytes.len() - 1000;
    let is_down = Arc::new(AtomicBool::new(false));
    let is_down_now = is_down.clone();
    let server = serve(bytes, Duration::ZERO, move |_, request| {
        match request.span.end > last_tile && is_down_now.load(SeqCst) {
            true => Answer::Status(500),
            false => Answer::Range,
        }
    });
    let source = Source::open_remote(&server.url, self::options()).unwrap();
    let mut doc = Document::parse_main_header(&source).unwrap();
    doc.walk_view(&source, &View::default()).unwrap();
    is_down.store(true, SeqCst);
    let error = doc.decode_view(&source, &View::default()).unwrap_err();
    assert!(error.to_string().contains("500"), "{error}");
}

#[test]
fn small_tiles_share_requests() {
    let options = Options {
        tile_size: Some((32, 32)),
        tlm: true,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let expected = Document::parse(&bytes).unwrap();
    let expected = expected.decode_view(&bytes, &View::default()).unwrap();
    let server = serve(bytes, Duration::ZERO, |_, _| Answer::Range);
    let source = Source::open_remote(&server.url, self::options()).unwrap();
    let mut doc = Document::parse_main_header(&source).unwrap();
    doc.walk_view(&source, &View::default()).unwrap();
    assert!(doc.decode_view(&source, &View::default()).unwrap() == expected);
    let requests = server.asked.lock().unwrap().len();
    let tiles = doc.codestream.siz.tile_count() as usize;
    assert!(
        requests < tiles / 10,
        "{requests} requests for {tiles} tiles"
    );
}

#[test]
fn tile_headers_are_downloaded_once() {
    let options = Options {
        tile_size: Some((128, 128)),
        tlm: true,
        plt: true,
        ..Options::default()
    };
    let bytes = encode::encode(&picture(), &options).unwrap();
    let server = serve(bytes.clone(), Duration::ZERO, |_, _| Answer::Range);
    let remote_options = RemoteOptions {
        first_read_bytes: 2048,
        merge_gap_bytes: 0,
        ..self::options()
    };
    let source = Source::open_remote(&server.url, remote_options).unwrap();
    let mut doc = Document::parse_main_header(&source).unwrap();
    doc.walk_view(&source, &View::default()).unwrap();
    doc.decode_view(&source, &View::default()).unwrap();
    let mut times_asked = vec![0; bytes.len()];
    for span in server.asked.lock().unwrap().iter() {
        times_asked[span.start..span.end.min(bytes.len())]
            .iter_mut()
            .for_each(|times| *times += 1);
    }
    for part in &doc.codestream.tile_parts[1..] {
        let header = &times_asked[part.offset..part.data.start];
        assert!(header.iter().all(|&times| times == 1), "tile {}", part.tile);
    }
}

const FEW_BYTES_AHEAD: usize = 20_000;

fn bytes_without_a_tlm() -> Vec<u8> {
    let options = Options {
        tile_size: Some((64, 64)),
        tlm: false,
        ..Options::default()
    };
    encode::encode(&picture(), &options).unwrap()
}

fn open_with_few_bytes_ahead(server: &Server) -> Source {
    let options = RemoteOptions {
        request_bytes: 5000,
        ahead_bytes: FEW_BYTES_AHEAD,
        ..options()
    };
    Source::open_remote(&server.url, options).unwrap()
}

fn bytes_asked(server: &Server) -> usize {
    let asked = server.asked.lock().unwrap();
    asked.iter().map(|span| span.len()).sum()
}

#[test]
fn the_first_rows_are_decoded_before_the_last_ones_are_requested() {
    let bytes = bytes_without_a_tlm();
    let server = serve(bytes.clone(), Duration::ZERO, |_, _| Answer::Range);
    let source = open_with_few_bytes_ahead(&server);
    let mut doc = Document::parse_main_header(&source).unwrap();
    doc.walk_view(&source, &View::default()).unwrap();
    let mut asked_at_first_rows = None;
    doc.decode_view_stripes(&source, &View::default(), &mut |_| {
        asked_at_first_rows.get_or_insert_with(|| bytes_asked(&server));
        Ok(())
    })
    .unwrap();
    let asked = asked_at_first_rows.unwrap();
    let row_bytes = bytes.len() / doc.codestream.siz.tiles_down() as usize;
    let most = 2 * (FEW_BYTES_AHEAD + row_bytes);
    assert!(most < bytes.len() / 2, "{most} of {}", bytes.len());
    assert!(asked <= most, "{asked} of {}", bytes.len());
}

type Decoded = (Vec<Vec<i32>>, Vec<String>);

fn rows_and_warnings(doc: &Document, file: &[u8]) -> Decoded {
    let mut rows = vec![Vec::new(); 3];
    let warnings = doc.decode_view_stripes(file, &View::default(), &mut |stripe| {
        for (rows, component) in rows.iter_mut().zip(&stripe.components) {
            rows.extend_from_slice(&component.data);
        }
        Ok(())
    });
    let mut warnings: Vec<_> = warnings.unwrap().iter().map(ToString::to_string).collect();
    warnings.sort();
    (rows, warnings)
}

fn check_rows_and_warnings(bytes: &[u8]) -> Vec<String> {
    let expected = rows_and_warnings(&Document::parse(bytes).unwrap(), bytes);
    let server = serve(bytes.to_vec(), Duration::ZERO, |_, _| Answer::Range);
    let source = open_with_few_bytes_ahead(&server);
    let doc = Document::parse_main_header(&source).unwrap();
    let (rows, warnings) = rows_and_warnings(&doc, &source);
    assert!(rows == expected.0);
    assert_eq!(warnings, expected.1);
    warnings
}

#[test]
fn tiles_in_reverse_order_decode_from_a_url() {
    let bytes = bytes_without_a_tlm();
    let parts = Document::parse(&bytes).unwrap().codestream.tile_parts;
    let mut reversed = bytes[..parts[0].offset].to_vec();
    for part in parts.iter().rev() {
        reversed.extend_from_slice(&bytes[part.offset..part.data.end]);
    }
    reversed.extend_from_slice(&bytes[parts[parts.len() - 1].data.end..]);
    assert!(check_rows_and_warnings(&reversed).is_empty());
}

#[test]
fn a_file_without_one_of_its_tiles_decodes_from_a_url() {
    let bytes = bytes_without_a_tlm();
    let parts = Document::parse(&bytes).unwrap().codestream.tile_parts;
    let lost = &parts[parts.len() / 2];
    let mut shorter = bytes[..lost.offset].to_vec();
    shorter.extend_from_slice(&bytes[lost.data.end..]);
    check_rows_and_warnings(&shorter);
}

#[test]
fn a_damaged_tile_part_header_gives_the_same_warnings_from_a_url() {
    let mut bytes = bytes_without_a_tlm();
    let parts = Document::parse(&bytes).unwrap().codestream.tile_parts;
    bytes[parts[parts.len() / 2].offset + 1] = 0;
    assert!(!check_rows_and_warnings(&bytes).is_empty());
}

#[test]
fn two_decodes_of_one_source_do_not_free_the_bytes_of_each_other() {
    let bytes = bytes_without_a_tlm();
    let expected = Document::parse(&bytes).unwrap();
    let expected = expected.decode_view(&bytes, &View::default()).unwrap();
    let server = serve(bytes, Duration::from_millis(1), |_, _| Answer::Range);
    let source = open_with_few_bytes_ahead(&server);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let doc = Document::parse_main_header(&source).unwrap();
                let decoded = doc.decode_view(&source, &View::default()).unwrap();
                assert!(decoded == expected);
            });
        }
    });
}

#[test]
fn every_s3_request_is_signed_and_public_ones_are_not() {
    let credentials = S3Credentials {
        access_key_id: "key".into(),
        secret_access_key: "secret".into(),
        session_token: Some("temporary".into()),
    };
    for (access, is_signed) in [
        (S3Access::Signed(credentials), true),
        (S3Access::Public, false),
    ] {
        let server = serve(file(1000), Duration::ZERO, move |index, request| {
            let head = &request.head;
            let signature = "authorization: aws4-hmac-sha256 credential=key/";
            let has_all = head.contains("get /bucket/a%20folder/picture.jp2 ")
                && head.contains("x-amz-request-payer: requester")
                && head.contains(signature) == is_signed
                && head.contains("/eu-west-1/s3/aws4_request") == is_signed
                && head.contains("x-amz-security-token: temporary") == is_signed;
            match (has_all, index) {
                (false, _) => Answer::Status(403),
                (true, 1) => Answer::Status(503),
                (true, _) => Answer::Range,
            }
        });
        let options = RemoteOptions {
            headers: vec![("x-amz-request-payer".into(), "requester".into())],
            s3: Some(S3Options {
                access,
                region: "eu-west-1".into(),
                endpoint: server.url.trim_end_matches("/picture.jp2").into(),
                is_bucket_in_host: false,
            }),
            ..options()
        };
        for prefix in ["s3://", "/vsis3/"] {
            let address = format!("{prefix}bucket/a folder/picture.jp2");
            let remote = Remote::open(&address, options.clone()).unwrap();
            assert_eq!(read(&remote, &[(500, 600)]).unwrap().len(), 1);
        }
    }
}
