//! HTTP/1.1 framing over standard I/O.

use std::{
    error::Error,
    fmt,
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    num::NonZeroUsize,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

/// A response status and its standard reason phrase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    BadRequest,
    NotFound,
    MethodNotAllowed,
    RequestTimeout,
    PayloadTooLarge,
    ExpectationFailed,
    HeadersTooLarge,
    InternalServerError,
    NotImplemented,
    ServiceUnavailable,
    VersionNotSupported,
}

impl Status {
    fn line(self) -> &'static str {
        match self {
            Self::Ok => "200 OK",
            Self::BadRequest => "400 Bad Request",
            Self::NotFound => "404 Not Found",
            Self::MethodNotAllowed => "405 Method Not Allowed",
            Self::RequestTimeout => "408 Request Timeout",
            Self::PayloadTooLarge => "413 Content Too Large",
            Self::ExpectationFailed => "417 Expectation Failed",
            Self::HeadersTooLarge => "431 Request Header Fields Too Large",
            Self::InternalServerError => "500 Internal Server Error",
            Self::NotImplemented => "501 Not Implemented",
            Self::ServiceUnavailable => "503 Service Unavailable",
            Self::VersionNotSupported => "505 HTTP Version Not Supported",
        }
    }
}

/// An HTTP request rejected before routing.
#[derive(Debug)]
pub struct RequestError {
    pub status: Status,
    pub message: &'static str,
}

impl RequestError {
    fn new(status: Status, message: &'static str) -> Self {
        Self { status, message }
    }

    fn bad(message: &'static str) -> Self {
        Self::new(Status::BadRequest, message)
    }
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message)
    }
}

impl Error for RequestError {}

impl From<io::Error> for RequestError {
    fn from(error: io::Error) -> Self {
        if matches!(
            error.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ) {
            return Self::new(Status::RequestTimeout, "request timed out");
        }
        Self::bad("incomplete HTTP request")
    }
}

/// An HTTP request using origin-form request targets.
#[derive(Debug)]
pub struct Request {
    pub method: String,
    pub target: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// Parses one request including its body. A clean EOF before a new request returns `None`.
    pub fn read(reader: &mut impl BufRead) -> Result<Option<Self>, RequestError> {
        let mut remaining = 16 * 1024;
        let Some(line) = read_line(reader, &mut remaining)? else {
            return Ok(None);
        };
        let line =
            std::str::from_utf8(&line).map_err(|_| RequestError::bad("invalid request line"))?;
        let mut words = line.split(' ');
        let (Some(method), Some(target), Some(version), None) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            return Err(RequestError::bad("invalid request line"));
        };
        if !is_token(method)
            || !target.starts_with('/')
            || !target
                .bytes()
                .all(|byte| byte.is_ascii_graphic() && byte != b'#')
        {
            return Err(RequestError::bad("invalid method or request target"));
        }
        if version != "HTTP/1.1" {
            return Err(RequestError::new(
                Status::VersionNotSupported,
                "expected HTTP/1.1",
            ));
        }

        let mut headers = Vec::new();
        loop {
            let line = read_line(reader, &mut remaining)?
                .ok_or_else(|| RequestError::bad("incomplete request headers"))?;
            if line.is_empty() {
                break;
            }
            headers.push(parse_header(&line)?);
        }
        let mut request = Self {
            method: method.into(),
            target: target.into(),
            headers,
            body: Vec::new(),
        };
        let mut hosts = request.headers.iter().filter(|(name, _)| name == "host");
        if hosts.next().is_none_or(|(_, value)| {
            value.is_empty()
                || value
                    .bytes()
                    .any(|byte| !byte.is_ascii_graphic() || b",/\\@?#".contains(&byte))
        }) || hosts.next().is_some()
        {
            return Err(RequestError::bad(
                "HTTP/1.1 requires exactly one valid Host header",
            ));
        }
        request.read_body(reader, 1024 * 1024)?;
        Ok(Some(request))
    }

    fn read_body(&mut self, reader: &mut impl BufRead, limit: usize) -> Result<(), RequestError> {
        if self.header("expect").is_some() {
            return Err(RequestError::new(
                Status::ExpectationFailed,
                "request expectations are unsupported",
            ));
        }
        let mut lengths = self
            .headers
            .iter()
            .filter(|(key, _)| key == "content-length");
        let length = lengths.next().map(|(_, value)| value.as_str());
        if lengths.next().is_some()
            || (length.is_some() && self.header("transfer-encoding").is_some())
        {
            return Err(RequestError::bad("ambiguous HTTP body length"));
        }
        if let Some(encoding) = self.header("transfer-encoding") {
            let count = self
                .headers
                .iter()
                .filter(|(key, _)| key == "transfer-encoding")
                .count();
            if count != 1 || !encoding.eq_ignore_ascii_case("chunked") {
                return Err(RequestError::new(
                    Status::NotImplemented,
                    "unsupported request transfer encoding",
                ));
            }
            self.body = read_chunks(reader, limit)?;
            return Ok(());
        }
        let length = match length {
            None => 0,
            Some(value) if !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()) => {
                value.parse::<usize>().unwrap_or(usize::MAX)
            }
            Some(_) => return Err(RequestError::bad("invalid Content-Length")),
        };
        if length > limit {
            return Err(RequestError::new(
                Status::PayloadTooLarge,
                "request body exceeds byte limit",
            ));
        }
        self.body.resize(length, 0);
        reader.read_exact(&mut self.body)?;
        Ok(())
    }

    /// Parses a request body as JSON into the requested type.
    pub fn json<T: serde::de::DeserializeOwned>(&self) -> Result<T, Response> {
        serde_json::from_slice(&self.body).map_err(|error| {
            Response::error(
                Status::BadRequest,
                "invalid_json",
                format!("invalid JSON body: {error}"),
            )
        })
    }

    /// Returns whether the client requested closure after this response.
    pub fn wants_close(&self) -> bool {
        self.headers
            .iter()
            .filter(|(name, _)| name == "connection")
            .flat_map(|(_, value)| value.split(','))
            .any(|token| token.trim().eq_ignore_ascii_case("close"))
    }

    /// Returns the first value for a case-insensitive header name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find_map(|(key, value)| key.eq_ignore_ascii_case(name).then_some(value.as_str()))
    }
}

fn read_line(
    reader: &mut impl BufRead,
    budget: &mut usize,
) -> Result<Option<Vec<u8>>, RequestError> {
    let mut line = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return if line.is_empty() {
                Ok(None)
            } else {
                Err(RequestError::bad("incomplete HTTP line"))
            };
        }
        let newline = available.iter().position(|&byte| byte == b'\n');
        let take = newline.map_or(available.len(), |offset| offset + 1);
        *budget = budget.checked_sub(take).ok_or_else(|| {
            RequestError::new(Status::HeadersTooLarge, "HTTP metadata exceeds byte limit")
        })?;
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if newline.is_some() {
            let Some(len) = line.strip_suffix(b"\r\n").map(<[u8]>::len) else {
                return Err(RequestError::bad("HTTP lines must end with CRLF"));
            };
            line.truncate(len);
            return Ok(Some(line));
        }
    }
}

fn read_chunks(reader: &mut impl BufRead, limit: usize) -> Result<Vec<u8>, RequestError> {
    let mut body = Vec::new();
    let mut budget = 16 * 1024;
    loop {
        let line = read_line(reader, &mut budget)?
            .ok_or_else(|| RequestError::bad("missing chunk size"))?;
        let size = line.split(|&byte| byte == b';').next().unwrap();
        if size.is_empty()
            || !size.iter().all(u8::is_ascii_hexdigit)
            || line
                .iter()
                .any(|byte| byte.is_ascii_control() && *byte != b'\t')
        {
            return Err(RequestError::bad("invalid chunk size"));
        }
        let size =
            usize::from_str_radix(std::str::from_utf8(size).unwrap(), 16).unwrap_or(usize::MAX);
        if size == 0 {
            loop {
                let trailer = read_line(reader, &mut budget)?
                    .ok_or_else(|| RequestError::bad("missing end of chunked request"))?;
                if trailer.is_empty() {
                    return Ok(body);
                }
                parse_header(&trailer)?;
            }
        }
        let start = body.len();
        let end = start.saturating_add(size);
        if end > limit {
            return Err(RequestError::new(
                Status::PayloadTooLarge,
                "request body exceeds byte limit",
            ));
        }
        body.resize(end, 0);
        reader.read_exact(&mut body[start..])?;
        let mut end_of_chunk = [0; 2];
        reader.read_exact(&mut end_of_chunk)?;
        if end_of_chunk != *b"\r\n" {
            return Err(RequestError::bad("missing CRLF after chunk data"));
        }
    }
}

fn is_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^`_|~".contains(&byte))
}

fn parse_header(line: &[u8]) -> Result<(String, String), RequestError> {
    let invalid = || RequestError::bad("malformed request header");
    let line = std::str::from_utf8(line).map_err(|_| invalid())?;
    let (name, value) = line.split_once(':').ok_or_else(invalid)?;
    if !is_token(name)
        || value
            .bytes()
            .any(|byte| byte.is_ascii_control() && byte != b'\t')
    {
        return Err(invalid());
    }
    Ok((
        name.to_ascii_lowercase(),
        value.trim_matches([' ', '\t']).into(),
    ))
}

type Chunks = Box<dyn Iterator<Item = io::Result<Vec<u8>>> + Send>;

enum Body {
    Fixed(Vec<u8>),
    Chunked(Chunks),
}

/// A fixed-length or streaming HTTP response.
pub struct Response {
    status: Status,
    content_type: &'static str,
    body: Body,
}

impl fmt::Debug for Response {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Response")
            .field("status", &self.status)
            .field("content_type", &self.content_type)
            .finish_non_exhaustive()
    }
}

impl Response {
    /// Constructs a plain-text UTF-8 response.
    pub fn text(status: Status, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "text/plain; charset=utf-8",
            body: Body::Fixed(body.into().into_bytes()),
        }
    }

    /// Serializes a value as an application/json response body.
    pub fn json<T: serde::Serialize>(status: Status, value: &T) -> serde_json::Result<Self> {
        Ok(Self {
            status,
            content_type: "application/json",
            body: Body::Fixed(serde_json::to_vec(value)?),
        })
    }

    /// Constructs the shared JSON error envelope.
    pub fn error(status: Status, code: &str, message: impl AsRef<str>) -> Self {
        #[derive(serde::Serialize)]
        struct Envelope<'a> {
            error: ErrorBody<'a>,
        }
        #[derive(serde::Serialize)]
        struct ErrorBody<'a> {
            code: &'a str,
            message: &'a str,
        }
        Self::json(
            status,
            &Envelope {
                error: ErrorBody {
                    code,
                    message: message.as_ref(),
                },
            },
        )
        .expect("string error messages are JSON serializable")
    }

    /// Constructs a response whose items are flushed as separate HTTP chunks.
    pub fn chunked(
        status: Status,
        content_type: &'static str,
        chunks: impl Iterator<Item = io::Result<Vec<u8>>> + Send + 'static,
    ) -> Self {
        Self {
            status,
            content_type,
            body: Body::Chunked(Box::new(chunks)),
        }
    }

    /// Writes the status, headers, and body on the same stream.
    pub fn write(self, writer: &mut impl Write, close: bool) -> io::Result<()> {
        let connection = if close { "close" } else { "keep-alive" };
        write!(
            writer,
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nConnection: {connection}\r\n",
            self.status.line(),
            self.content_type,
        )?;
        match self.body {
            Body::Fixed(bytes) => {
                write!(writer, "Content-Length: {}\r\n\r\n", bytes.len())?;
                writer.write_all(&bytes)?;
            }
            Body::Chunked(chunks) => {
                writer.write_all(b"Transfer-Encoding: chunked\r\n\r\n")?;
                writer.flush()?;
                for chunk in chunks {
                    let chunk = chunk?;
                    if !chunk.is_empty() {
                        write!(writer, "{:X}\r\n", chunk.len())?;
                        writer.write_all(&chunk)?;
                        writer.write_all(b"\r\n")?;
                        writer.flush()?;
                    }
                }
                writer.write_all(b"0\r\n\r\n")?;
            }
        }
        writer.flush()
    }
}

/// Accepts TCP connections and dispatches requests to the shared handler.
pub fn serve(
    listener: TcpListener,
    max_connections: NonZeroUsize,
    handle: impl Fn(Request) -> Response + Send + Sync + 'static,
) -> io::Result<()> {
    serve_until(listener, max_connections, &AtomicBool::new(false), handle)
}

/// Stops accepting sockets when shutdown is set, then waits for the serving workers.
pub fn serve_until(
    listener: TcpListener,
    max_connections: NonZeroUsize,
    shutdown: &AtomicBool,
    handle: impl Fn(Request) -> Response + Sync,
) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    let active = AtomicUsize::new(0);
    let handle = &handle;
    let active = &active;
    thread::scope(|workers| {
        while !shutdown.load(Ordering::Acquire) {
            let mut stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            stream.set_nonblocking(false)?;
            stream.set_write_timeout(Some(Duration::from_secs(10)))?;
            if active.load(Ordering::Relaxed) >= max_connections.get() {
                let _ = Response::error(
                    Status::ServiceUnavailable,
                    "connection_limit",
                    "too many connections",
                )
                .write(&mut stream, true);
                continue;
            }
            active.fetch_add(1, Ordering::Relaxed);
            let connection = ConnectionCount(active);
            thread::Builder::new().spawn_scoped(workers, move || {
                let _connection = connection;
                let _ = serve_socket(stream, Duration::from_secs(10), Some(shutdown), handle);
            })?;
        }
        drop(listener);
        Ok(())
    })
}

struct ConnectionCount<'a>(&'a AtomicUsize);

impl Drop for ConnectionCount<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Serves requests on one socket until EOF, a request error, or a close directive.
pub fn serve_connection(stream: TcpStream, handle: impl Fn(Request) -> Response) -> io::Result<()> {
    serve_connection_with_timeout(stream, Duration::from_secs(10), handle)
}

/// Serves one connection with a wall-clock deadline for each HTTP request.
pub fn serve_connection_with_timeout(
    stream: TcpStream,
    timeout: Duration,
    handle: impl Fn(Request) -> Response,
) -> io::Result<()> {
    serve_socket(stream, timeout, None, handle)
}

fn serve_socket(
    mut stream: TcpStream,
    timeout: Duration,
    shutdown: Option<&AtomicBool>,
    handle: impl Fn(Request) -> Response,
) -> io::Result<()> {
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(timeout))?;
    let mut input = BufReader::new(DeadlineReader {
        socket: stream.try_clone()?,
        deadline: Instant::now(),
        shutdown,
        started: false,
    });
    loop {
        input.get_mut().started = !input.buffer().is_empty();
        input.get_mut().deadline = Instant::now().checked_add(timeout).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "HTTP timeout is too large")
        })?;
        let request = match Request::read(&mut input) {
            Ok(Some(request)) => request,
            Ok(None) => return Ok(()),
            Err(error) => {
                return Response::error(error.status, "http_request", error.message)
                    .write(&mut stream, true);
            }
        };
        let close = request.wants_close() || is_stopping(shutdown);
        handle(request).write(&mut stream, close)?;
        if close || is_stopping(shutdown) {
            return Ok(());
        }
    }
}

fn is_stopping(shutdown: Option<&AtomicBool>) -> bool {
    shutdown.is_some_and(|flag| flag.load(Ordering::Acquire))
}

struct DeadlineReader<'a> {
    socket: TcpStream,
    deadline: Instant,
    shutdown: Option<&'a AtomicBool>,
    started: bool,
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        loop {
            let idle = self.shutdown.is_some() && !self.started;
            if idle && is_stopping(self.shutdown) {
                return Ok(0);
            }
            let remaining = self.deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let timeout = if idle {
                remaining.min(Duration::from_millis(50))
            } else {
                remaining
            };
            self.socket.set_read_timeout(Some(timeout))?;
            match self.socket.read(buffer) {
                Ok(count) => {
                    self.started |= count != 0;
                    return Ok(count);
                }
                Err(error)
                    if idle
                        && matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) => {}
                Err(error) => return Err(error),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_request_head_and_rejects_invalid_lines() {
        let wire = b"GET /path?key=value HTTP/1.1\r\nHost: localhost\r\nX-Value: 42 \r\n\r\n";
        let request = Request::read(&mut &wire[..]).unwrap().unwrap();
        assert_eq!(request.method, "GET");
        assert_eq!(request.target, "/path?key=value");
        assert_eq!(request.header("x-VALUE"), Some("42"));
        for malformed in [
            &b"GET / HTTP/1.1\n\n"[..],
            b"GET  / HTTP/1.1\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost : local\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: local\0\r\n\r\n",
        ] {
            assert_eq!(
                Request::read(&mut &malformed[..]).unwrap_err().status,
                Status::BadRequest
            );
        }
    }

    #[test]
    fn consumes_exactly_the_declared_body() {
        let mut wire = &b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 6\r\n\r\nhello!GET /next HTTP/1.1\r\nHost: localhost\r\n\r\n"[..];
        assert_eq!(Request::read(&mut wire).unwrap().unwrap().body, b"hello!");
        assert_eq!(Request::read(&mut wire).unwrap().unwrap().target, "/next");
        assert!(Request::read(&mut wire).unwrap().is_none());
    }

    #[test]
    fn rejects_ambiguous_or_excessive_lengths() {
        for (headers, status) in [
            ("Content-Length: +3", Status::BadRequest),
            ("Content-Length: 0\r\nContent-Length: 0", Status::BadRequest),
            (
                "Content-Length: 0\r\nTransfer-Encoding: chunked",
                Status::BadRequest,
            ),
            (
                "Content-Length: 99999999999999999999999999",
                Status::PayloadTooLarge,
            ),
            ("Content-Length: 1", Status::BadRequest),
            ("Expect: 100-continue", Status::ExpectationFailed),
        ] {
            let wire = format!("POST / HTTP/1.1\r\nHost: localhost\r\n{headers}\r\n\r\n");
            assert_eq!(
                Request::read(&mut wire.as_bytes()).unwrap_err().status,
                status
            );
        }
    }

    #[test]
    fn requires_one_host_and_honors_any_close_directive() {
        let mut wire = &b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\nConnection: other, ClOsE\r\n\r\n"[..];
        assert!(Request::read(&mut wire).unwrap().unwrap().wants_close());
        for headers in [
            "",
            "Host: \r\n",
            "Host: one\r\nHost: two\r\n",
            "Host: a, b\r\n",
        ] {
            let wire = format!("GET / HTTP/1.1\r\n{headers}\r\n");
            assert_eq!(
                Request::read(&mut wire.as_bytes()).unwrap_err().status,
                Status::BadRequest
            );
        }
    }

    #[test]
    fn reads_chunked_bodies_and_trailers_without_consuming_the_next_request() {
        let wire = b"POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nhey\r\n1;x=value\r\n!\r\n0\r\nX-Test: ignored\r\n\r\nGET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let mut wire = &wire[..];
        assert_eq!(Request::read(&mut wire).unwrap().unwrap().body, b"hey!");
        assert_eq!(Request::read(&mut wire).unwrap().unwrap().method, "GET");
        let malformed =
            b"POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nheyXX";
        assert_eq!(
            Request::read(&mut &malformed[..]).unwrap_err().status,
            Status::BadRequest
        );
    }

    #[test]
    fn typed_json_round_trips_through_http_bodies() {
        #[derive(Debug, PartialEq, serde::Deserialize, serde::Serialize)]
        struct Payload {
            prompt: String,
            count: usize,
            stream: bool,
        }
        let value = Payload {
            prompt: "Café 🦀\n\\".into(),
            count: 12,
            stream: true,
        };
        let mut wire = Vec::new();
        Response::json(Status::Ok, &value)
            .unwrap()
            .write(&mut wire, false)
            .unwrap();
        let (head, body) = std::str::from_utf8(&wire)
            .unwrap()
            .split_once("\r\n\r\n")
            .unwrap();
        assert!(head.contains("Content-Type: application/json\r\n"));
        let request = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let request = Request::read(&mut request.as_bytes()).unwrap().unwrap();
        assert_eq!(request.json::<Payload>().unwrap(), value);
    }

    #[test]
    fn broken_json_returns_a_readable_error_response() {
        let mut wire = &b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\r\n{"[..];
        let request = Request::read(&mut wire).unwrap().unwrap();
        let response = request.json::<serde_json::Value>().unwrap_err();
        assert_eq!(response.status, Status::BadRequest);
        let Body::Fixed(body) = response.body else {
            panic!("expected fixed body")
        };
        let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["code"], "invalid_json");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("line 1")
        );
    }

    #[test]
    fn frames_each_nonempty_chunk_and_terminates_the_body() {
        let mut wire = Vec::new();
        Response::chunked(
            Status::Ok,
            "text/plain",
            [Ok(b"a".to_vec()), Ok(Vec::new()), Ok(b"bc".to_vec())].into_iter(),
        )
        .write(&mut wire, false)
        .unwrap();
        let (_, body) = std::str::from_utf8(&wire)
            .unwrap()
            .split_once("\r\n\r\n")
            .unwrap();
        assert_eq!(body, "1\r\na\r\n2\r\nbc\r\n0\r\n\r\n");
    }

    #[test]
    fn serializes_status_and_exact_byte_length() {
        let mut wire = Vec::new();
        Response::text(Status::NotFound, "café")
            .write(&mut wire, true)
            .unwrap();
        assert_eq!(
            std::str::from_utf8(&wire).unwrap(),
            "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain; charset=utf-8\r\nConnection: close\r\nContent-Length: 5\r\n\r\ncafé"
        );
    }
}
