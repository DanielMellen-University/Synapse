use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::Duration,
};

use axon::http::{Response, Status, serve_connection};

#[test]
fn serves_get_and_post_on_the_same_connection() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        serve_connection(socket, |request| match request.method.as_str() {
            "GET" => Response::text(Status::Ok, "ready"),
            "POST" => Response::text(Status::Ok, String::from_utf8(request.body).unwrap()),
            _ => Response::text(Status::MethodNotAllowed, "method not allowed"),
        })
        .unwrap();
    });
    let mut socket = TcpStream::connect(addr).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut response = BufReader::new(socket.try_clone().unwrap());
    socket
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    assert_eq!(
        read(&mut response),
        ("HTTP/1.1 200 OK\r\n".into(), "ready".into())
    );
    socket.write_all(b"POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\nConnection: close\r\n\r\nhola").unwrap();
    assert_eq!(
        read(&mut response),
        ("HTTP/1.1 200 OK\r\n".into(), "hola".into())
    );
    assert_eq!(response.read(&mut [0]).unwrap(), 0);
    handle.join().unwrap();
}

fn read(reader: &mut impl BufRead) -> (String, String) {
    let mut status = String::new();
    reader.read_line(&mut status).unwrap();
    let mut len = None;
    loop {
        let mut line = String::new();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        if line == "\r\n" {
            break;
        }
        if let Some(length) = line.strip_prefix("Content-Length: ") {
            len = Some(length.trim().parse().unwrap());
        }
    }
    let mut body = vec![0; len.unwrap()];
    reader.read_exact(&mut body).unwrap();
    (status, String::from_utf8(body).unwrap())
}

#[test]
fn drops_a_client_before_a_partial_request_can_hold_the_socket_open() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        axon::http::serve_connection_with_timeout(socket, Duration::from_millis(120), |_| {
            panic!("an incomplete request must never reach the handler")
        })
        .unwrap();
    });
    let mut socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    socket.write_all(b"GET / HTTP/1.1\r\nHost: local").unwrap();
    let mut response = BufReader::new(socket);
    let (status, body) = read(&mut response);
    assert_eq!(status, "HTTP/1.1 408 Request Timeout\r\n");
    let error: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["message"], "request timed out");
    assert_eq!(response.read(&mut [0]).unwrap(), 0);
    worker.join().unwrap();
}

#[test]
fn shutdown_waits_for_a_handler_already_producing_a_response() {
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicBool, Ordering},
    };

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let worker = {
        let shutdown = Arc::clone(&shutdown);
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        thread::spawn(move || {
            axon::http::serve_until(listener, 1.try_into().unwrap(), &shutdown, |_| {
                entered.wait();
                release.wait();
                Response::text(Status::Ok, "completed")
            })
            .unwrap();
        })
    };
    let mut socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    socket
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    entered.wait();
    shutdown.store(true, Ordering::Release);
    assert!(!worker.is_finished());
    release.wait();
    let (_, body) = read(&mut BufReader::new(socket));
    assert_eq!(body, "completed");
    worker.join().unwrap();
}

#[test]
fn shutdown_releases_an_idle_keep_alive_connection() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let worker = {
        let shutdown = Arc::clone(&shutdown);
        thread::spawn(move || {
            axon::http::serve_until(listener, 1.try_into().unwrap(), &shutdown, |_| {
                Response::text(Status::Ok, "ready")
            })
            .unwrap();
        })
    };
    let mut socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    socket
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut response = BufReader::new(socket);
    assert_eq!(read(&mut response).1, "ready");
    shutdown.store(true, Ordering::Release);
    assert_eq!(response.read(&mut [0]).unwrap(), 0);
    worker.join().unwrap();
}
