use std::{
    fs::{self, File},
    io::{self, BufWriter},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use std::io::Write;

pub(crate) fn write_atomic(
    path: &Path,
    replace: bool,
    write_contents: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    if path.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "checkpoint path needs a filename",
        ));
    }
    let (temporary, file) = loop {
        let serial = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let candidate =
            path.with_file_name(format!(".synapse-{}-{serial}.tmp", std::process::id()));
        if candidate == path {
            continue;
        }
        match File::create_new(&candidate) {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };
    let result = (|| {
        let mut writer = BufWriter::new(file);
        write_contents(&mut writer)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        if replace {
            fs::rename(&temporary, path)
        } else {
            // Install without replacing a destination created by another process.
            fs::hard_link(&temporary, path)
        }
    })();
    if !replace || result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}
