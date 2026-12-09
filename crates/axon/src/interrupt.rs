use std::{
    io,
    sync::atomic::{AtomicBool, Ordering},
};

pub static STOPPING: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
pub fn install() -> io::Result<()> {
    use std::ffi::{c_int, c_void};

    const SIGINT: c_int = 2;
    unsafe extern "C" {
        fn signal(signal: c_int, handler: extern "C" fn(c_int)) -> *mut c_void;
    }
    extern "C" fn on_interrupt(_: c_int) {
        STOPPING.store(true, Ordering::Release);
    }
    // SAFETY: SIGINT is a catchable signal and the handler only stores to an atomic.
    let previous = unsafe { signal(SIGINT, on_interrupt) };
    if previous.addr() == usize::MAX {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(windows)]
pub fn install() -> io::Result<()> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
    }
    extern "system" fn on_interrupt(event: u32) -> i32 {
        const CTRL_C_EVENT: u32 = 0;
        const CTRL_BREAK_EVENT: u32 = 1;
        if matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
            STOPPING.store(true, Ordering::Release);
            return 1;
        }
        0
    }
    // SAFETY: The handler has static lifetime and the Windows console handler ABI.
    if unsafe { SetConsoleCtrlHandler(on_interrupt, 1) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub fn install() -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Ctrl+C handling is unsupported on this platform",
    ))
}
