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
