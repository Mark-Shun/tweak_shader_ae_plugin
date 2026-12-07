use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tweak_shader_core::{CompiledShader, PipelineCache, wgpu};

use crate::audio::AudioAnalyzer;
use crate::gpu_interop::GpuBgraPipelines;
use crate::readback::WorkerPoolRegistry;
use crate::u15_conversion::U16ConversionPipelines;
use crate::window_handle::WindowAndDisplayHandle;

pub const ERROR_SHADER_SRC: &str = include_str!("resources/error.fs");
const AUTO_RELOAD_MIN_INTERVAL: Duration = Duration::from_millis(300);
const MAX_LOG_SIZE_BYTES: u64 = 2 * 1024 * 1024;

#[repr(u16)]
#[derive(Eq, PartialEq, PartialOrd, Clone, Copy, Hash, Debug)]
pub enum ParamIdx {
    LoadButton = 1,
    UnloadButton = 2,
    ReloadButton = 3,
    AutoReload = 4,
    Time = 5,
    IsImageFilter = 6,
    UseLayerTime = 7,
    AudioTopicStart = 8,
    AudioLayer = 9,
    AudioGain = 10,
    AudioSmoothing = 11,
    AutoBindAudio = 12,
    AudioTopicEnd = 13,
    LogLevel = 14,
    Dynamic(u16),
}

impl ParamIdx {
    pub const fn idx(&self) -> i32 {
        match *self {
            ParamIdx::LoadButton => 1,
            ParamIdx::UnloadButton => 2,
            ParamIdx::ReloadButton => 3,
            ParamIdx::AutoReload => 4,
            ParamIdx::Time => 5,
            ParamIdx::IsImageFilter => 6,
            ParamIdx::UseLayerTime => 7,
            ParamIdx::AudioTopicStart => 8,
            ParamIdx::AudioLayer => 9,
            ParamIdx::AudioGain => 10,
            ParamIdx::AudioSmoothing => 11,
            ParamIdx::AutoBindAudio => 12,
            ParamIdx::AudioTopicEnd => 13,
            ParamIdx::LogLevel => 14,
            ParamIdx::Dynamic(x) => x as i32,
        }
    }
}

impl From<u16> for ParamIdx {
    fn from(value: u16) -> Self {
        match value {
            1 => ParamIdx::LoadButton,
            2 => ParamIdx::UnloadButton,
            3 => ParamIdx::ReloadButton,
            4 => ParamIdx::AutoReload,
            5 => ParamIdx::Time,
            6 => ParamIdx::IsImageFilter,
            7 => ParamIdx::UseLayerTime,
            8 => ParamIdx::AudioTopicStart,
            9 => ParamIdx::AudioLayer,
            10 => ParamIdx::AudioGain,
            11 => ParamIdx::AudioSmoothing,
            12 => ParamIdx::AutoBindAudio,
            13 => ParamIdx::AudioTopicEnd,
            14 => ParamIdx::LogLevel,
            other => ParamIdx::Dynamic(other),
        }
    }
}

impl From<ParamIdx> for u16 {
    fn from(value: ParamIdx) -> Self {
        value.idx() as u16
    }
}

#[derive(Eq, PartialEq, Clone, Copy, Hash, Debug)]
pub enum BitDepth {
    U8,
    U16,
    F32,
}

impl BitDepth {
    pub fn to_texture_format(self) -> wgpu::TextureFormat {
        match self {
            BitDepth::U8 => wgpu::TextureFormat::Rgba8Unorm,
            BitDepth::U16 => wgpu::TextureFormat::Rgba16Float,
            BitDepth::F32 => wgpu::TextureFormat::Rgba32Float,
        }
    }
}

impl From<i16> for BitDepth {
    fn from(value: i16) -> Self {
        match value {
            8 => BitDepth::U8,
            16 => BitDepth::U16,
            32 => BitDepth::F32,
            _ => BitDepth::U8,
        }
    }
}

#[repr(u8)]
#[derive(Eq, PartialEq, Clone, Copy, Debug)]
pub enum LogVerbosity {
    Off = 0,
    Errors = 1,
    Info = 2,
    Trace = 3,
}

impl LogVerbosity {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => LogVerbosity::Off,
            1 => LogVerbosity::Errors,
            3 => LogVerbosity::Trace,
            _ => LogVerbosity::Info,
        }
    }

    pub fn from_ae_choice(choice: i32) -> Self {
        match choice {
            1 => LogVerbosity::Off,
            2 => LogVerbosity::Errors,
            4 => LogVerbosity::Trace,
            _ => LogVerbosity::Info,
        }
    }

    fn as_level_filter(self) -> log::LevelFilter {
        match self {
            LogVerbosity::Off => log::LevelFilter::Off,
            LogVerbosity::Errors => log::LevelFilter::Warn,
            LogVerbosity::Info => log::LevelFilter::Info,
            LogVerbosity::Trace => log::LevelFilter::Debug,
        }
    }
}

static LOG_VERBOSITY: AtomicU8 = AtomicU8::new(LogVerbosity::Info as u8);
static ENV_TRACE_FORCED: OnceLock<bool> = OnceLock::new();
static LAST_RENDER_LOG_KEY: AtomicU64 = AtomicU64::new(0);

fn is_trace_env_forced() -> bool {
    *ENV_TRACE_FORCED.get_or_init(|| {
        std::env::var("TWEAKSHADER_TRACE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

pub fn set_log_verbosity(verbosity: LogVerbosity) {
    let effective = if is_trace_env_forced() {
        LogVerbosity::Trace
    } else {
        verbosity
    };
    let prev = LOG_VERBOSITY.swap(effective as u8, Ordering::Relaxed);
    if LOG_INIT.get().is_some() {
        log::set_max_level(effective.as_level_filter());
        if prev != effective as u8 {
            log::info!("Log verbosity set to {effective:?}");
        }
    }
}

pub fn log_render_path_once(
    shader_id: u64,
    bit_depth: i16,
    is_gpu: bool,
    width: u32,
    height: u32,
    has_audio: bool,
) {
    let packed = (1u64 << 63)
        | ((shader_id & 0xFFFF_FFFF) << 16)
        | ((bit_depth as u64 & 0xFF) << 8)
        | (is_gpu as u64);
    if LAST_RENDER_LOG_KEY.swap(packed, Ordering::Relaxed) != packed {
        let mode = if is_gpu {
            "GPU CUDA-Vulkan"
        } else {
            "CPU SmartRender"
        };
        log::info!(
            "Render path: {mode} {width}x{height} {bit_depth}-bpc (shader_id={shader_id}, audio={has_audio})"
        );
    }
}

struct DualLogger {
    file: Mutex<Option<BufWriter<File>>>,
}

impl DualLogger {
    fn open_log_file() -> Option<BufWriter<File>> {
        let base_dir = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("HOME"))
            .or_else(|| std::env::var_os("TMPDIR"))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);

        let log_dir = base_dir.join("TweakShaderSFEdit");
        if std::fs::create_dir_all(&log_dir).is_err() {
            return None;
        }
        let log_path = log_dir.join("tweakshader_sf_edit.log");
        let truncate = std::fs::metadata(&log_path)
            .map(|m| m.len() > MAX_LOG_SIZE_BYTES)
            .unwrap_or(false);

        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(truncate)
            .append(!truncate)
            .open(&log_path)
            .ok()?;

        Some(BufWriter::new(file))
    }

    fn format_timestamp() -> (u64, u64, u64, u32) {
        let dur = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let day_secs = dur.as_secs() % 86_400;
        let hours = day_secs / 3_600;
        let mins = (day_secs % 3_600) / 60;
        let secs = day_secs % 60;
        let millis = dur.subsec_millis();
        (hours, mins, secs, millis)
    }
}

impl log::Log for DualLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        let verbosity = LogVerbosity::from_u8(LOG_VERBOSITY.load(Ordering::Relaxed));
        let max_level = match verbosity {
            LogVerbosity::Off => return false,
            LogVerbosity::Errors => log::Level::Warn,
            LogVerbosity::Info => log::Level::Info,
            LogVerbosity::Trace => log::Level::Debug,
        };
        let target = metadata.target();
        if target.starts_with("tweak_shader") {
            metadata.level() <= max_level
        } else {
            metadata.level() <= log::Level::Warn.min(max_level)
        }
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }

        #[cfg(target_os = "windows")]
        win_dbg_logger::DEBUGGER_LOGGER.log(record);

        if let Some(mut guard) = self.file.try_lock() {
            if let Some(writer) = guard.as_mut() {
                let (h, m, s, ms) = Self::format_timestamp();
                let _ = writeln!(
                    writer,
                    "[{h:02}:{m:02}:{s:02}.{ms:03}] [{}] {}: {}",
                    record.level(),
                    record.target(),
                    record.args()
                );
                if record.level() <= log::Level::Info {
                    let _ = writer.flush();
                }
            }
        }
    }

    fn flush(&self) {
        if let Some(mut guard) = self.file.try_lock() {
            if let Some(writer) = guard.as_mut() {
                let _ = writer.flush();
            }
        }
    }
}

static DUAL_LOGGER: OnceLock<DualLogger> = OnceLock::new();
static LOG_INIT: OnceLock<()> = OnceLock::new();

pub fn init_logging() {
    LOG_INIT.get_or_init(|| {
        if is_trace_env_forced() {
            LOG_VERBOSITY.store(LogVerbosity::Trace as u8, Ordering::Relaxed);
        }
        let logger = DUAL_LOGGER.get_or_init(|| DualLogger {
            file: Mutex::new(DualLogger::open_log_file()),
        });
        let _ = log::set_logger(logger);
        let initial = LogVerbosity::from_u8(LOG_VERBOSITY.load(Ordering::Relaxed));
        log::set_max_level(initial.as_level_filter());
        log_panics::init();
        log::info!("TweakShader - SF Edit logging initialized (verbosity={initial:?})");
    });
}

pub struct InnerGlobal {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline_cache: PipelineCache,
    pub worker_pools: WorkerPoolRegistry,
    pub u16_pipelines: Arc<U16ConversionPipelines>,
    pub gpu_bgra_pipelines: Arc<GpuBgraPipelines>,
    pub audio_analyzer: AudioAnalyzer,
    pub supports_vulkan_external_mem: bool,
}

#[derive(Default)]
pub struct TweakShaderGlobal {
    inner: Option<Arc<InnerGlobal>>,
}

impl TweakShaderGlobal {
    pub fn as_init(&self) -> Option<&Arc<InnerGlobal>> {
        self.inner.as_ref()
    }

    pub fn init(&mut self) {
        if self.inner.is_some() {
            return;
        }
        init_logging();

        let (adapter, device, queue) = match Self::create_wgpu_device() {
            Some(parts) => parts,
            None => {
                log::error!("Failed to acquire any compatible WebGPU adapter/device");
                return;
            }
        };

        log::info!(
            "Initialized WebGPU adapter '{}' on backend {:?}",
            adapter.get_info().name,
            adapter.get_info().backend
        );

        device.on_uncaptured_error(Arc::new(|err| {
            log::error!("wgpu uncaptured error: {err}");
        }));

        let supports_vulkan_external_mem = crate::gpu_interop::supports_vulkan_external_memory(&device);
        log::info!(
            "CUDA-Vulkan external memory win32 support: {supports_vulkan_external_mem}"
        );
        let u16_pipelines = Arc::new(U16ConversionPipelines::new(&device));
        let gpu_bgra_pipelines = Arc::new(GpuBgraPipelines::new(&device));

        self.inner = Some(Arc::new(InnerGlobal {
            device,
            queue,
            pipeline_cache: PipelineCache::new(),
            worker_pools: WorkerPoolRegistry::new(),
            u16_pipelines,
            gpu_bgra_pipelines,
            audio_analyzer: AudioAnalyzer::new(),
            supports_vulkan_external_mem,
        }));
    }

    fn create_wgpu_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
        let backends_to_try = if cfg!(target_os = "windows") {
            vec![wgpu::Backends::VULKAN, wgpu::Backends::PRIMARY]
        } else {
            vec![wgpu::Backends::PRIMARY]
        };

        for backends in backends_to_try {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });

            let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .ok() else {
                continue;
            };

            let adapter_features = adapter.features();
            let mut required_features = wgpu::Features::empty();
            if adapter_features.contains(wgpu::Features::IMMEDIATES) {
                required_features |= wgpu::Features::IMMEDIATES;
            }
            if adapter_features.contains(wgpu::Features::FLOAT32_FILTERABLE) {
                required_features |= wgpu::Features::FLOAT32_FILTERABLE;
            }

            let adapter_limits = adapter.limits();
            let required_limits = wgpu::Limits {
                max_immediate_size: adapter_limits.max_immediate_size.min(128),
                ..adapter_limits
            };

            let desc = wgpu::DeviceDescriptor {
                label: Some("TweakShaderSFEdit WebGPU Device"),
                required_features,
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                default_queue: wgpu::QueueDescriptor::default(),
            };

            if let Ok((device, queue)) = pollster::block_on(adapter.request_device(&desc)) {
                return Some((adapter, device, queue));
            }
        }

        None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SavedParamValue {
    Float(f64),
    Int(i32),
    Point(f32, f32),
    Bool(bool),
    Color(u8, u8, u8, u8),
}

pub struct LocalInit {
    pub compiled: Arc<CompiledShader>,
    pub fmt: wgpu::TextureFormat,
    pub build_error: Option<String>,
    pub param_visibility_dirty: bool,
}

#[derive(Default)]
pub struct Local {
    pub src: Option<String>,
    pub src_path: Option<PathBuf>,
    pub saved_params: HashMap<(String, u8), SavedParamValue>,
    pub local_init: Option<LocalInit>,
    pub visible_cache: Vec<bool>,
    pub last_file_mtime: Option<SystemTime>,
    pub last_mtime_check: Option<Instant>,
    pub last_ui_shader_id: Option<u64>,
}

impl Local {
    pub fn queue_param_visibility_reset(&mut self) {
        if let Some(init) = self.local_init.as_mut() {
            init.param_visibility_dirty = true;
        }
    }

    pub fn unload_scene(&mut self) {
        self.src = None;
        self.src_path = None;
        self.local_init = None;
        self.last_file_mtime = None;
        self.last_mtime_check = None;
        self.last_ui_shader_id = None;
    }

    pub fn init_or_update(&mut self, global: &InnerGlobal, bit_depth: BitDepth) {
        let Some(src) = self.src.as_deref() else {
            self.local_init = None;
            return;
        };

        let target_fmt = bit_depth.to_texture_format();
        let lang_hint = self.src_path.as_ref().and_then(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .and_then(|ext| match ext.to_ascii_lowercase().as_str() {
                    "wgsl" => Some(tweak_shader_core::ShaderLanguage::Wgsl),
                    "glsl" | "frag" | "fs" | "comp" => Some(tweak_shader_core::ShaderLanguage::Glsl),
                    _ => None,
                })
        });
        let mut build_error = None;

        let compiled = match global.pipeline_cache.get_or_compile(
            src,
            target_fmt,
            lang_hint,
            &global.device,
        ) {
            Ok(shader) => shader,
            Err(err) => {
                let err_msg = err.to_string();
                log::error!("Shader compile error: {err_msg}");
                build_error = Some(err_msg);
                match global.pipeline_cache.get_or_compile(
                    ERROR_SHADER_SRC,
                    target_fmt,
                    Some(tweak_shader_core::ShaderLanguage::Glsl),
                    &global.device,
                ) {
                    Ok(fallback) => fallback,
                    Err(fallback_err) => {
                        log::error!("Failed to compile fallback error shader: {fallback_err}");
                        self.local_init = None;
                        return;
                    }
                }
            }
        };

        let same_shader = self
            .local_init
            .as_ref()
            .is_some_and(|prev| prev.compiled.id == compiled.id);

        self.local_init = Some(LocalInit {
            compiled,
            fmt: target_fmt,
            build_error,
            param_visibility_dirty: !same_shader,
        });

        if !same_shader {
            global.audio_analyzer.invalidate_cache();
        }
    }

    pub fn launch_shader_selection_dialog(
        &mut self,
        global: &InnerGlobal,
        bit_depth: BitDepth,
    ) -> Option<String> {
        let mut dialog = rfd::FileDialog::new()
            .add_filter(
                "Shader Files",
                &["glsl", "fs", "frag", "wgsl", "comp", "txt"],
            )
            .set_title("Load TweakShader - SF Edit File");

        if let Some(dir) = self.src_path.as_ref().and_then(|p| p.parent()) {
            dialog = dialog.set_directory(dir);
        }
        if let Ok(parent) = WindowAndDisplayHandle::try_get_main_handles() {
            dialog = dialog.set_parent(&parent);
        }

        let path = dialog.pick_file()?;
        self.load_from_path(path, global, bit_depth)
    }

    pub fn reload_last_path(
        &mut self,
        global: &InnerGlobal,
        bit_depth: BitDepth,
    ) -> Option<String> {
        let path = self.src_path.clone()?;
        self.load_from_path(path, global, bit_depth)
    }

    pub fn check_auto_reload(
        &mut self,
        global: &InnerGlobal,
        bit_depth: BitDepth,
    ) -> (bool, Option<String>) {
        let Some(path) = self.src_path.as_ref() else {
            return (false, None);
        };

        let now = Instant::now();
        if self
            .last_mtime_check
            .is_some_and(|prev| now.duration_since(prev) < AUTO_RELOAD_MIN_INTERVAL)
        {
            return (false, None);
        }
        self.last_mtime_check = Some(now);

        let Ok(meta) = std::fs::metadata(path) else {
            return (false, None);
        };
        let Ok(modified) = meta.modified() else {
            return (false, None);
        };

        if self.last_file_mtime == Some(modified) {
            return (false, None);
        }

        let path_owned = path.clone();
        let err = self.load_from_path(path_owned, global, bit_depth);
        (true, err)
    }

    fn load_from_path(
        &mut self,
        path: PathBuf,
        global: &InnerGlobal,
        bit_depth: BitDepth,
    ) -> Option<String> {
        let Ok(contents) = std::fs::read_to_string(&path) else {
            let msg = format!("Could not read shader file: {}", path.display());
            log::error!("{msg}");
            return Some(msg);
        };

        self.last_file_mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        self.last_mtime_check = Some(Instant::now());
        let display_path = path.display().to_string();
        self.src = Some(contents);
        self.src_path = Some(path);
        self.last_ui_shader_id = None;
        let compile_start = Instant::now();
        self.init_or_update(global, bit_depth);
        let compile_ms = compile_start.elapsed().as_secs_f32() * 1000.0;

        if let Some(init) = self.local_init.as_ref() {
            if let Some(err) = init.build_error.as_ref() {
                log::warn!("Shader '{display_path}' failed compile in {compile_ms:.1} ms: {err}");
            } else {
                log::info!(
                    "Loaded shader '{}' (id={}, lang={:?}, inputs={}, fmt={:?}, compiled in {compile_ms:.1} ms)",
                    display_path,
                    init.compiled.id,
                    init.compiled.language,
                    init.compiled.document.inputs.len(),
                    init.fmt,
                );
            }
        }

        self.local_init
            .as_ref()
            .and_then(|init| init.build_error.clone())
    }
}
