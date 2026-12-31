use std::collections::BTreeMap;
use std::io;
use std::ops::Range;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use reqwest::header::{CONTENT_RANGE, ETAG, HeaderMap, HeaderName, HeaderValue, IF_MATCH, RANGE};
use reqwest::{Client, StatusCode, Url};
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::codestream::markers;
use crate::jp2::is_jp2;

#[derive(Debug, Clone)]
pub struct RemoteOptions {
    pub concurrent_requests: usize,
    pub request_bytes: usize,
    pub merge_gap_bytes: usize,
    pub first_read_bytes: usize,
    pub headers_at_once: usize,
    pub tries: u32,
    pub retry_delay: Duration,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    pub headers: Vec<(String, String)>,
}

impl Default for RemoteOptions {
    fn default() -> RemoteOptions {
        RemoteOptions {
            concurrent_requests: 30,
            request_bytes: 8 << 20,
            merge_gap_bytes: 64 << 10,
            first_read_bytes: 256 << 10,
            headers_at_once: 1000,
            tries: 4,
            retry_delay: Duration::from_millis(200),
            connect_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(30),
            headers: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub struct Remote {
    runtime: Runtime,
    requests: Arc<Requests>,
    slots: Arc<Semaphore>,
    first: Vec<u8>,
    pieces: RwLock<BTreeMap<u64, Vec<u8>>>,
    len: u64,
}

type Replies = JoinSet<io::Result<(u64, Vec<u8>)>>;

#[derive(Debug)]
pub(crate) struct Download(Replies);

#[derive(Debug)]
struct Requests {
    client: Client,
    url: Url,
    version: Option<HeaderValue>,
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

fn invalid(detail: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail.to_string())
}

fn file_bytes(headers: &HeaderMap, span: &Range<u64>) -> Option<u64> {
    let value = headers.get(CONTENT_RANGE)?.to_str().ok()?;
    let (sent, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (start, _) = sent.split_once('-')?;
    let total = total.parse().ok()?;
    (start.parse() == Ok(span.start)).then_some(total)
}

fn is_passing(status: StatusCode) -> bool {
    status.is_server_error()
        || matches!(
            status,
            StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
        )
}

impl Requests {
    async fn send(&self, span: &Range<u64>) -> Result<Reply, Failure> {
        // reqwest puts the url in its errors, and signed urls have secrets in the query
        let failed = |e: reqwest::Error| Failure::Passing(e.without_url().to_string());
        let mut request = self
            .client
            .get(self.url.clone())
            .header(RANGE, format!("bytes={}-{}", span.start, span.end - 1));
        if let Some(version) = &self.version {
            request = request.header(IF_MATCH, version.clone());
        }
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
            .default_headers(headers)
            .connect_timeout(options.connect_timeout)
            .read_timeout(options.read_timeout)
            .build()
            .map_err(invalid)?;
        let mut requests = Requests {
            client,
            url: Url::parse(url).map_err(invalid)?,
            version: None,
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

    fn requests_for(&self, mut spans: Vec<Range<u64>>) -> Vec<Range<u64>> {
        let options = &self.requests.options;
        spans.retain(|s| !s.is_empty());
        spans.sort_unstable_by_key(|s| s.start);
        let mut runs: Vec<Range<u64>> = Vec::new();
        for span in spans {
            match runs.last_mut() {
                Some(run) if span.start <= run.end + options.merge_gap_bytes as u64 => {
                    run.end = run.end.max(span.end);
                }
                _ => runs.push(span),
            }
        }
        let step = options.request_bytes as u64;
        runs.into_iter()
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
        let mut replies = self.send(spans);
        while let Some(reply) = self.runtime.block_on(replies.join_next()) {
            let (start, body) = reply.map_err(io::Error::other)??;
            arrived(start, &body)?;
        }
        Ok(())
    }

    fn send(&self, spans: Vec<Range<u64>>) -> Replies {
        let mut replies = JoinSet::new();
        for span in self.requests_for(spans) {
            let (slots, requests) = (self.slots.clone(), self.requests.clone());
            let read = async move {
                let _slot = slots.acquire_owned().await.map_err(io::Error::other)?;
                let start = span.start;
                requests.get(span).await.map(|reply| (start, reply.body))
            };
            replies.spawn_on(read, self.runtime.handle());
        }
        replies
    }

    fn gaps(&self, span: Range<u64>, mut downloaded: impl FnMut(u64, &[u8])) -> Vec<Range<u64>> {
        let mut gaps = Vec::new();
        if span.is_empty() {
            return gaps;
        }
        let pieces = self.pieces.read().unwrap_or_else(|e| e.into_inner());
        let before = pieces.range(..=span.start).next_back();
        let inside = pieces.range(span.start + 1..span.end);
        let first = std::iter::once((&0, &self.first));
        let mut at = span.start;
        for (&start, bytes) in first.chain(before).chain(inside) {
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

    pub(crate) fn download_from(&self, start: u64) -> Download {
        Download(self.send(self.gaps(start..self.len, |_, _| {})))
    }

    pub(crate) fn wait_for(&self, span: Range<u64>, download: &mut Download) -> io::Result<()> {
        while !self.gaps(span.clone(), |_, _| {}).is_empty() {
            let Some(reply) = self.runtime.block_on(download.0.join_next()) else {
                return Ok(());
            };
            let (start, body) = reply.map_err(io::Error::other)??;
            let mut pieces = self.pieces.write().unwrap_or_else(|e| e.into_inner());
            let bytes = pieces.values().map(Vec::len).sum::<usize>() + body.len();
            crate::reserve_later(bytes as u64).map_err(io::Error::other)?;
            pieces.insert(start, body);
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
