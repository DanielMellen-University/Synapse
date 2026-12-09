use std::{error::Error, io, net::TcpListener, path::PathBuf};

use axon::{
    Model, api,
    engine::{Engine, EngineLimits},
    http,
};

mod interrupt;

fn main() {
    if let Err(error) = run() {
        eprintln!("axon: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let Some(path) = args.next().filter(|path| path != "--help") else {
        println!("Usage\n  axon <checkpoint.syn> [bind-address]");
        return Ok(());
    };
    let address = args.next().unwrap_or_else(|| "127.0.0.1:8080".into());
    let address = address
        .to_str()
        .filter(|_| args.next().is_none())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected one UTF-8 bind address",
            )
        })?;
    let listener = TcpListener::bind(address)?;
    let model = Model::load(PathBuf::from(path))?;
    interrupt::install()?;
    let (engine, worker) = Engine::with_limits(model, EngineLimits::default())?;
    println!("Axon listening on {}", listener.local_addr()?);
    let result = http::serve_until(
        listener,
        64.try_into()?,
        &interrupt::STOPPING,
        move |request| api::route(&engine, request),
    );
    worker
        .join()
        .map_err(|_| io::Error::other("generation worker panicked"))?;
    result?;
    Ok(())
}
