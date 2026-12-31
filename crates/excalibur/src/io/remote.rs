use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use reqsign_aws_v4::Credential;
use reqsign_core::Signer;
use reqwest::header::{CONTENT_RANGE, ETAG, HeaderMap, HeaderName, HeaderValue, IF_MATCH, RANGE};
use reqwest::{Client, StatusCode, Url};
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use super::s3::{self, S3Options};
use crate::codestream::markers;
use crate::jp2::is_jp2;

#[derive(Debug, Clone)]
pub struct RemoteOptions {
    pub concurrent_requests: usize,
    pub request_bytes: usize,
    pub merge_gap_bytes: usize,
    pub first_read_bytes: usize,
    pub headers_at_once: usize,
    pub ahead_bytes: usize,
    pub tries: u32,
    pub retry_delay: Duration,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    pub headers: Vec<(String, String)>,
    pub s3: Option<S3Options>,
}

impl Default for RemoteOptions {
    fn default() -> RemoteOptions {
        RemoteOptions {
            concurrent_requests: 30,
            request_bytes: 2 << 20,
            merge_gap_bytes: 64 << 10,
            first_read_bytes: 256 << 10,
            headers_at_once: 1000,
            ahead_bytes: 128 << 20,
            tries: 4,
            retry_delay: Duration::from_millis(200),
            connect_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(30),
            headers: Vec::new(),
            s3: None,
        }
    }
}

#[derive(Debug)]
pub struct Remote {
    runtime: Runtime,
    requests: Arc<Requests>,
    slots: Arc<Semaphore>,
    first: Vec<u8>,
    pieces: RwLock<Pieces>,
    len: u64,
}

type Replies = JoinSet<io::Result<(u64, Vec<u8>)>>;

#[derive(Debug)]
pub(crate) struct Download {
    replies: Replies,
    waiting: VecDeque<Range<u64>>,
    ahead_bytes: u64,
}

impl Download {
    pub(crate) fn ahead_bytes(&self) -> usize {
        self.ahead_bytes as usize
    }
}

#[derive(Debug)]
struct Requests {
    client: Client,
    url: Url,
    version: Option<HeaderValue>,
    headers: HeaderMap,
    signer: Option<Signer<Credential>>,
    options: RemoteOptions,
}

struct Reply {
    body: Vec<u8>,
    file_bytes: u64,
    version: Option<HeaderValue>,
}

enum Failure {
    Passing(String),
    Lasting(String),
}

pub(super) fn invalid(detail: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail.to_string())
}

fn file_bytes(headers: &HeaderMap, span: &Range<u64>) -> Option<u64> {
    let value = headers.get(CONTENT_RANGE)?.to_str().ok()?;
    let (sent, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (start, _) = sent.split_once('-')?;
    let total = total.parse().ok()?;
    (start.parse() == Ok(span.start)).then_some(total)
}

type Pieces = BTreeMap<u64, Arc<Vec<u8>>>;

fn pieces_over(pieces: &Pieces, span: Range<u64>) -> impl Iterator<Item = (u64, &Arc<Vec<u8>>)> {
    let before = pieces.range(..=span.start).next_back();
    let inside = pieces.range(span.start.saturating_add(1)..span.end.max(span.start + 1));
    let all = before.into_iter().chain(inside);
    all.map(|(&start, bytes)| (start, bytes))
}

fn gaps<'a>(
    pieces: impl Iterator<Item = (u64, &'a Vec<u8>)>,
    span: Range<u64>,
    mut downloaded: impl FnMut(u64, &[u8]),
) -> Vec<Range<u64>> {
    let mut gaps = Vec::new();
    let mut at = span.start;
    for (start, bytes) in pieces {
        let end = span.end.min(start + bytes.len() as u64);
        if end <= at {
            continue;
        }
        if start > at {
            gaps.push(at..start);
            at = start;
        }
        downloaded(at, &bytes[(at - start) as usize..(end - start) as usize]);
        at = end;
    }
    if at < span.end {
        gaps.push(at..span.end);
    }
    gaps
}

fn merged(mut spans: Vec<Range<u64>>, gap_bytes: u64) -> Vec<Range<u64>> {
    spans.retain(|s| !s.is_empty());
    spans.sort_unstable_by_key(|s| s.start);
    let mut runs: Vec<Range<u64>> = Vec::new();
    for span in spans {
        match runs.last_mut() {
            Some(run) if span.start <= run.end + gap_bytes => run.end = run.end.max(span.end),
            _ => runs.push(span),
        }
    }
    runs
}

fn is_passing(status: StatusCode) -> bool {
    status.is_server_error()
        || matches!(
            status,
            StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
        )
}

impl Requests {
    async fn headers_for(&self, span: &Range<u64>) -> Result<HeaderMap, String> {
        let mut request = http::Request::get(self.url.as_str())
            .header(RANGE, format!("bytes={}-{}", span.start, span.end - 1))
            .body(())
            .map_err(|e| e.to_string())?;
        request.headers_mut().extend(self.headers.clone());
        if let Some(version) = &self.version {
            request.headers_mut().insert(IF_MATCH, version.clone());
        }
        let (mut request, ()) = request.into_parts();
        if let Some(signer) = &self.signer {
            let signed = signer.sign(&mut request, None).await;
            signed.map_err(|e| e.to_string())?;
        }
        Ok(request.headers)
    }

    async fn send(&self, span: &Range<u64>) -> Result<Reply, Failure> {
        // reqwest puts the url in its errors, and signed urls have secrets in the query
        let failed = |e: reqwest::Error| Failure::Passing(e.without_url().to_string());
        let headers = self.headers_for(span).await.map_err(Failure::Lasting)?;
        let request = self.client.get(self.url.clone()).headers(headers);
        let reply = request.send().await.map_err(failed)?;
        match reply.status() {
            StatusCode::PARTIAL_CONTENT => {}
            StatusCode::OK => {
                return Err(Failure::Lasting("the server ignores byte ranges".into()));
            }
            StatusCode::PRECONDITION_FAILED => {
                return Err(Failure::Lasting(
                    "the file changed while it was read".into(),
                ));
            }
            status if is_passing(status) => return Err(Failure::Passing(status.to_string())),
            status => return Err(Failure::Lasting(status.to_string())),
        }
        let file_bytes = file_bytes(reply.headers(), span)
            .ok_or_else(|| Failure::Lasting("the reply is for another byte range".into()))?;
        let version = reply.headers().get(ETAG).cloned();
        let body = reply.bytes().await.map_err(failed)?;
        let expected = span.end.min(file_bytes) - span.start;
        if body.len() as u64 != expected {
            return Err(Failure::Passing(format!(
                "{} of {expected} bytes arrived",
                body.len()
            )));
        }
        Ok(Reply {
            body: body.into(),
            file_bytes,
            // a weak tag never matches in If-Match
            version: version.filter(|v| !v.as_bytes().starts_with(b"W/")),
        })
    }

    async fn get(&self, span: Range<u64>) -> io::Result<Reply> {
        let mut delay = self.options.retry_delay;
        let mut tries = 1;
        loop {
            let why = match self.send(&span).await {
                Ok(reply) => return Ok(reply),
                Err(Failure::Passing(_)) if tries < self.options.tries => {
                    tokio::time::sleep(delay).await;
                    delay *= 2;
                    tries += 1;
                    continue;
                }
                Err(Failure::Passing(why) | Failure::Lasting(why)) => why,
            };
            return Err(io::Error::other(format!(
                "bytes {}-{} after {tries} tries: {why}",
                span.start, span.end
            )));
        }
    }
}

impl Remote {
    pub fn open(url: &str, options: RemoteOptions) -> io::Result<Remote> {
        let sizes = [
            options.concurrent_requests,
            options.request_bytes,
            options.first_read_bytes,
            options.headers_at_once,
            options.tries as usize,
        ];
        if sizes.contains(&0) {
            return Err(invalid("remote options have a count or size of 0"));
        }
        let mut headers = HeaderMap::new();
        for (name, value) in &options.headers {
            let name = HeaderName::try_from(name).map_err(invalid)?;
            let mut value = HeaderValue::try_from(value).map_err(invalid)?;
            value.set_sensitive(true);
            headers.append(name, value);
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let client = Client::builder()
            .connect_timeout(options.connect_timeout)
            .read_timeout(options.read_timeout)
            .build()
            .map_err(invalid)?;
        let (url, signer) = match s3::object_of(url) {
            Some(object) => {
                let s3 = options.s3.as_ref();
                let s3 = s3.ok_or_else(|| invalid("S3 addresses need RemoteOptions::s3"))?;
                (s3.url_of(object)?, s3.signer())
            }
            None => (Url::parse(url).map_err(invalid)?, None),
        };
        let mut requests = Requests {
            client,
            url,
            version: None,
            headers,
            signer,
            options,
        };
        let first = 0..requests.options.first_read_bytes as u64;
        let reply = runtime.block_on(requests.get(first))?;
        requests.version = reply.version;
        Ok(Remote {
            slots: Arc::new(Semaphore::new(requests.options.concurrent_requests)),
            runtime,
            requests: Arc::new(requests),
            first: reply.body,
            pieces: RwLock::default(),
            len: reply.file_bytes,
        })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn first_bytes(&self) -> &[u8] {
        &self.first
    }

    pub(crate) fn headers_at_once(&self) -> usize {
        self.requests.options.headers_at_once
    }

    fn requests_for(&self, spans: Vec<Range<u64>>) -> Vec<Range<u64>> {
        let options = &self.requests.options;
        let step = options.request_bytes as u64;
        merged(spans, options.merge_gap_bytes as u64)
            .into_iter()
            .flat_map(|run| {
                let starts = (run.start..run.end).step_by(options.request_bytes);
                starts.map(move |start| start..(start + step).min(run.end))
            })
            .collect()
    }

    pub fn read(
        &self,
        spans: Vec<Range<u64>>,
        mut arrived: impl FnMut(u64, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        if let Some(outside) = spans.iter().find(|s| s.end > self.len) {
            return Err(invalid(format!(
                "bytes {}-{} of a file of {}",
                outside.start, outside.end, self.len
            )));
        }
        self.receive(&mut self.send(spans), |start, body| arrived(start, &body))
    }

    fn receive(
        &self,
        replies: &mut Replies,
        mut arrived: impl FnMut(u64, Vec<u8>) -> io::Result<()>,
    ) -> io::Result<()> {
        while let Some(reply) = self.runtime.block_on(replies.join_next()) {
            let (start, body) = reply.map_err(io::Error::other)??;
            arrived(start, body)?;
        }
        Ok(())
    }

    fn send(&self, spans: Vec<Range<u64>>) -> Replies {
        let mut replies = JoinSet::new();
        for span in self.requests_for(spans) {
            self.request(&mut replies, span);
        }
        replies
    }

    fn request(&self, replies: &mut Replies, span: Range<u64>) {
        let (slots, requests) = (self.slots.clone(), self.requests.clone());
        let read = async move {
            let _slot = slots.acquire_owned().await.map_err(io::Error::other)?;
            let start = span.start;
            requests.get(span).await.map(|reply| (start, reply.body))
        };
        replies.spawn_on(read, self.runtime.handle());
    }

    fn gaps(&self, span: Range<u64>, downloaded: impl FnMut(u64, &[u8])) -> Vec<Range<u64>> {
        let pieces = self.pieces.read().unwrap_or_else(|e| e.into_inner());
        self.gaps_in(&pieces, span, downloaded)
    }

    fn gaps_in(
        &self,
        pieces: &Pieces,
        span: Range<u64>,
        downloaded: impl FnMut(u64, &[u8]),
    ) -> Vec<Range<u64>> {
        let downloaded_later = pieces_over(pieces, span.clone());
        let downloaded_later = downloaded_later.map(|(start, bytes)| (start, &**bytes));
        let pieces = std::iter::once((0, &self.first)).chain(downloaded_later);
        gaps(pieces, span, downloaded)
    }

    pub(crate) fn free_all_but(&self, needed: &[Range<u64>]) {
        let mut pieces = self.pieces.write().unwrap_or_else(|e| e.into_inner());
        pieces.retain(|&start, bytes| {
            let end = start + bytes.len() as u64;
            needed.iter().any(|n| n.start < end && start < n.end)
        });
    }

    pub(crate) fn keep(&self, spans: Vec<Range<u64>>) -> io::Result<()> {
        let spans = merged(spans, 0).into_iter();
        let missing: Vec<_> = spans.flat_map(|s| self.gaps(s, |_, _| {})).collect();
        let bytes = missing.iter().map(|s| s.end - s.start).sum();
        crate::reserve_later(bytes).map_err(io::Error::other)?;
        self.read(missing.clone(), |start, body| {
            let end = start + body.len() as u64;
            let mut pieces = self.pieces.write().unwrap_or_else(|e| e.into_inner());
            for span in &missing {
                let (from, to) = (span.start.max(start), span.end.min(end));
                if from < to {
                    let piece = &body[(from - start) as usize..(to - start) as usize];
                    pieces.insert(from, Arc::new(piece.to_vec()));
                }
            }
            Ok(())
        })
    }

    pub(crate) fn download_from(&self, start: u64) -> Download {
        Download {
            replies: JoinSet::new(),
            waiting: self
                .requests_for(self.gaps(start..self.len, |_, _| {}))
                .into(),
            ahead_bytes: self.requests.options.ahead_bytes as u64 / 2,
        }
    }

    pub(crate) fn wait_for(&self, span: Range<u64>, download: &mut Download) -> io::Result<()> {
        let ahead = span.end.saturating_add(download.ahead_bytes);
        while let Some(next) = download.waiting.front()
            && next.start < ahead
        {
            self.request(&mut download.replies, next.clone());
            download.waiting.pop_front();
        }
        while !self.gaps(span.clone(), |_, _| {}).is_empty() {
            let Some(reply) = self.runtime.block_on(download.replies.join_next()) else {
                return Ok(());
            };
            let (start, body) = reply.map_err(io::Error::other)??;
            let mut pieces = self.pieces.write().unwrap_or_else(|e| e.into_inner());
            let bytes = pieces.values().map(|piece| piece.len()).sum::<usize>() + body.len();
            crate::reserve_later(bytes as u64).map_err(io::Error::other)?;
            pieces.insert(start, Arc::new(body));
        }
        Ok(())
    }

    pub(crate) fn read_into(
        &self,
        out: &mut [u8],
        base: u64,
        spans: impl Iterator<Item = Range<usize>>,
    ) -> io::Result<()> {
        let mut missing = Vec::new();
        for span in spans {
            let span = base + span.start as u64..base + span.end as u64;
            missing.extend(self.gaps(span, |start, bytes| {
                let start = (start - base) as usize;
                out[start..start + bytes.len()].copy_from_slice(bytes);
            }));
        }
        self.read(missing, |start, bytes| {
            let start = (start - base) as usize;
            out[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
    }
}

pub(crate) struct TileSpans {
    pub(crate) tile: u32,
    pub(crate) spans: Vec<Range<u64>>,
}

struct TileGroup {
    downloaded_before: Pieces,
    replies: Mutex<Replies>,
    pieces: OnceLock<Result<Pieces, String>>,
}

struct RequestedTile {
    spans: Vec<Range<u64>>,
    bytes: u64,
    group: Arc<TileGroup>,
}

struct TileQueue {
    waiting: VecDeque<TileSpans>,
    requested: BTreeMap<u32, RequestedTile>,
    ahead_bytes: u64,
}

pub(crate) struct TileDownloads {
    remote: Arc<Remote>,
    base: u64,
    queue: Mutex<TileQueue>,
}

impl TileDownloads {
    pub(crate) fn new(remote: Arc<Remote>, base: u64, tiles: Vec<TileSpans>) -> TileDownloads {
        let mut queue = TileQueue {
            waiting: tiles.into(),
            requested: BTreeMap::new(),
            ahead_bytes: 0,
        };
        remote.request_ahead(&mut queue);
        TileDownloads {
            remote,
            base,
            queue: Mutex::new(queue),
        }
    }

    pub(crate) fn read(&self, tile: u32, mut arrived: impl FnMut(usize, &[u8])) -> io::Result<()> {
        let mut arrived = |start: u64, bytes: &[u8]| arrived((start - self.base) as usize, bytes);
        let RequestedTile {
            spans,
            bytes,
            group,
        } = self.take(tile)?;
        crate::reserve_later(bytes).map_err(io::Error::other)?;
        let pieces = group.pieces.get_or_init(|| {
            let mut replies = group.replies.lock().unwrap_or_else(|e| e.into_inner());
            let mut pieces = Pieces::new();
            self.remote
                .receive(&mut replies, |start, body| {
                    pieces.insert(start, Arc::new(body));
                    Ok(())
                })
                .map(|()| pieces)
                .map_err(|e| e.to_string())
        });
        let pieces = pieces
            .as_ref()
            .map_err(|why| io::Error::other(why.clone()))?;
        for span in spans {
            for missing in self
                .remote
                .gaps_in(&group.downloaded_before, span, &mut arrived)
            {
                let absent = self.remote.gaps_in(pieces, missing, &mut arrived);
                if let Some(absent) = absent.first() {
                    return Err(io::Error::other(format!(
                        "bytes {}-{} of tile {tile} were not downloaded",
                        absent.start, absent.end
                    )));
                }
            }
        }
        Ok(())
    }

    fn take(&self, tile: u32) -> io::Result<RequestedTile> {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !queue.requested.contains_key(&tile) {
            let at = queue.waiting.iter().position(|next| next.tile == tile);
            let next = at.and_then(|at| queue.waiting.remove(at));
            let next = next.ok_or_else(|| invalid(format!("tile {tile} is read twice")))?;
            self.remote.request_tiles(&mut queue, vec![next]);
        }
        let taken = queue.requested.remove(&tile);
        let taken = taken.ok_or_else(|| invalid(format!("tile {tile} was not requested")))?;
        queue.ahead_bytes -= taken.bytes;
        self.remote.request_ahead(&mut queue);
        Ok(taken)
    }
}

impl TileSpans {
    fn bytes(&self) -> u64 {
        self.spans.iter().map(|span| span.end - span.start).sum()
    }
}

impl Remote {
    fn request_tiles(&self, queue: &mut TileQueue, tiles: Vec<TileSpans>) {
        let spans = || tiles.iter().flat_map(|next| next.spans.iter().cloned());
        let downloaded_before: Pieces = {
            let pieces = self.pieces.read().unwrap_or_else(|e| e.into_inner());
            spans()
                .flat_map(|span| pieces_over(&pieces, span))
                .map(|(start, bytes)| (start, bytes.clone()))
                .collect()
        };
        let missing = spans().flat_map(|span| self.gaps_in(&downloaded_before, span, |_, _| {}));
        let group = Arc::new(TileGroup {
            replies: Mutex::new(self.send(missing.collect())),
            downloaded_before,
            pieces: OnceLock::new(),
        });
        for next in tiles {
            let requested = RequestedTile {
                bytes: next.bytes(),
                spans: next.spans,
                group: group.clone(),
            };
            queue.ahead_bytes += requested.bytes;
            queue.requested.insert(next.tile, requested);
        }
    }

    fn request_ahead(&self, queue: &mut TileQueue) {
        let RemoteOptions {
            ahead_bytes,
            request_bytes,
            ..
        } = self.requests.options;
        while queue.ahead_bytes < ahead_bytes as u64 && !queue.waiting.is_empty() {
            let mut group = Vec::new();
            let mut group_bytes = 0;
            while let Some(next) = queue.waiting.pop_front() {
                group_bytes += next.bytes();
                group.push(next);
                let following = queue.waiting.front().map_or(0, TileSpans::bytes);
                if group_bytes + following > request_bytes as u64 {
                    break;
                }
            }
            self.request_tiles(queue, group);
        }
    }
}

struct Headers<'a> {
    remote: &'a Remote,
    file: &'a mut [u8],
    loaded: Range<usize>,
}

impl Headers<'_> {
    fn bytes(&mut self, start: usize, len: usize) -> io::Result<&[u8]> {
        let end = start
            .checked_add(len)
            .filter(|&end| end <= self.file.len())
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        if !self.loaded.contains(&start) {
            self.loaded = start..start;
        }
        if end > self.loaded.end {
            let ahead = self.loaded.end + self.remote.requests.options.first_read_bytes;
            let more = self.loaded.end..ahead.max(end).min(self.file.len());
            crate::reserve_later(more.len() as u64).map_err(io::Error::other)?;
            self.remote
                .read_into(self.file, 0, std::iter::once(more.clone()))?;
            self.loaded.end = more.end;
        }
        Ok(&self.file[start..end])
    }

    fn number(&mut self, start: usize, len: usize) -> io::Result<u64> {
        let bytes = self.bytes(start, len)?;
        Ok(bytes.iter().fold(0, |n, &b| n << 8 | u64::from(b)))
    }

    fn codestream(&mut self, start: usize) -> io::Result<()> {
        const MARKER_BYTES: usize = 2;
        let mut at = start + MARKER_BYTES;
        while self.number(at, MARKER_BYTES)? != u64::from(markers::SOT) {
            let length = self.number(at + MARKER_BYTES, 2)? as usize;
            self.bytes(at, MARKER_BYTES + length)?;
            at += MARKER_BYTES + length;
        }
        Ok(())
    }

    fn boxes(&mut self) -> io::Result<()> {
        let mut at = 0;
        while self.file.len() - at >= 8 {
            let left = self.file.len() - at;
            let mut kind = [0; 4];
            kind.copy_from_slice(self.bytes(at + 4, 4)?);
            let (header, length) = match self.number(at, 4)? {
                0 => (8, left as u64),
                1 => (16, self.number(at + 8, 8)?),
                length => (8, length),
            };
            let length = usize::try_from(length)
                .ok()
                .filter(|length| (header..=left).contains(length))
                .ok_or_else(|| invalid(format!("the box at byte {at} has a wrong length")))?;
            match &kind {
                b"jp2c" => self.codestream(at + header)?,
                b"ftbl" => return Err(invalid("fragmented codestreams are not read from a url")),
                b"moov" => return Err(invalid("Motion JPEG 2000 is not read from a url")),
                b"mdat" => {}
                _ => {
                    self.bytes(at, length)?;
                }
            }
            at += length;
        }
        Ok(())
    }
}

pub(crate) fn load_headers(remote: &Remote, file: &mut [u8]) -> io::Result<()> {
    let first = remote.first_bytes();
    file[..first.len()].copy_from_slice(first);
    let is_boxed = is_jp2(first);
    let mut headers = Headers {
        remote,
        loaded: 0..first.len(),
        file,
    };
    match is_boxed {
        true => headers.boxes(),
        false => headers.codestream(0),
    }
}
