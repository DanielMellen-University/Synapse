use std::{error::Error, net::TcpListener};

use axon::http::{Response, Status, serve};

fn main() -> Result<(), Box<dyn Error>> {
    let address = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1:8080".into());
    let listener = TcpListener::bind(address)?;
    println!("Listening on {}", listener.local_addr()?);
    serve(listener, 4.try_into()?, |request| {
        match (request.method.as_str(), request.target.as_str()) {
            ("GET", "/") => Response::text(Status::Ok, "Axon HTTP ready"),
            ("POST", "/echo") => Response::text(Status::Ok, String::from_utf8_lossy(&request.body)),
            (_, "/" | "/echo") => Response::text(Status::MethodNotAllowed, "method not allowed"),
            _ => Response::text(Status::NotFound, "not found"),
        }
    })?;
    Ok(())
}
