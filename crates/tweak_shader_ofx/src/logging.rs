use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_LOG_SIZE_BYTES: u64 = 2 * 1024 * 1024;
static LOG_INIT: OnceLock<()> = OnceLock::new();
static LOG_VERBOSITY: AtomicU8 = AtomicU8::new(LogVerbosity::Info as u8);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum LogVerbosity {
    Off = 0,
    Errors = 1,
    Info = 2,
    Trace = 3,
}

impl LogVerbosity {
    pub fn from_ofx_choice(choice: i32) -> Self {
        match choice {
            0 => LogVerbosity::Off,
            1 => LogVerbosity::Errors,
            2 => LogVerbosity::Info,
            3 => LogVerbosity::Trace,
            _ => LogVerbosity::Info,
        }
    }

    fn to_level_filter(self) -> log::LevelFilter {
        match self {
            LogVerbosity::Off => log::LevelFilter::Off,
            LogVerbosity::Errors => log::LevelFilter::Error,
            LogVerbosity::Info => log::LevelFilter::Info,
            LogVerbosity::Trace => log::LevelFilter::Debug,
        }
    }
}

pub fn set_log_verbosity(v: LogVerbosity) {
    let forced = std::env::var_os("TWEAKSHADER_TRACE").is_some();
    let effective = if forced { LogVerbosity::Trace } else { v };
    LOG_VERBOSITY.store(effective as u8, Ordering::Relaxed);
    log::set_max_level(effective.to_level_filter());
}

struct FileLogger {
    writer: Mutex<BufWriter<File>>,
}

impl log::Log for FileLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        let lvl = metadata.level().to_level_filter();
        let max_lvl = match LOG_VERBOSITY.load(Ordering::Relaxed) {
            0 => log::LevelFilter::Off,
            1 => log::LevelFilter::Error,
            2 => log::LevelFilter::Info,
            _ => log::LevelFilter::Debug,
        };
        lvl <= max_lvl && metadata.target().starts_with("tweak_shader")
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let line = format!(
            "[{}] [{}] {}: {}",
            utc_hms_millis(),
            record.level(),
            record.target(),
            record.args()
        );
        #[cfg(target_os = "windows")]
        win_dbg_logger::output_debug_string(&line);
        if let Ok(mut guard) = self.writer.lock() {
            let _ = writeln!(guard, "{line}");
            let _ = guard.flush();
        }
    }

    fn flush(&self) {
        if let Ok(mut guard) = self.writer.lock() {
            let _ = guard.flush();
        }
    }
}

fn log_file_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(base) = std::env::var_os("LOCALAPPDATA") {
            let dir = PathBuf::from(base).join("TweakShaderSFEdit");
            let _ = std::fs::create_dir_all(&dir);
            return dir.join("tweakshader_sf_edit_ofx.log");
        }
    }
    std::env::temp_dir().join("tweakshader_sf_edit_ofx.log")
}

fn utc_hms_millis() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs();
    let ms = dur.subsec_millis();
    let secs_of_day = total_secs % 86_400;
    let h = secs_of_day / 3_600;
    let m = (secs_of_day % 3_600) / 60;
    let s = secs_of_day % 60;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

pub fn init_logging() {
    LOG_INIT.get_or_init(|| {
        let initial = if std::env::var_os("TWEAKSHADER_TRACE").is_some() {
            LogVerbosity::Trace
        } else {
            LogVerbosity::Info
        };
        LOG_VERBOSITY.store(initial as u8, Ordering::Relaxed);
        let path = log_file_path();
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.len() > MAX_LOG_SIZE_BYTES {
                let _ = std::fs::rename(&path, path.with_extension("log.old"));
            }
        }
        if let Ok(file) = OpenOptions::new().create(true).append(true).open(&path) {
            let logger = Box::new(FileLogger {
                writer: Mutex::new(BufWriter::new(file)),
            });
            let _ = log::set_boxed_logger(logger);
            log::set_max_level(initial.to_level_filter());
            log::info!("TweakShader - SF Edit OFX logging initialized ({initial:?})");
        }
    });
}
