use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};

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

#[repr(u8)]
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
    Dynamic(u8),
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
            ParamIdx::Dynamic(x) => x as i32,
        }
    }
}

impl From<u8> for ParamIdx {
    fn from(value: u8) -> Self {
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
            other => ParamIdx::Dynamic(other),
        }
    }
}

impl From<ParamIdx> for u8 {
    fn from(value: ParamIdx) -> Self {
        value.idx() as u8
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

        let log_dir = base_dir.join("TweakShader2");
        if std::fs::create_dir_all(&log_dir).is_err() {
            return None;
        }
        let log_path = log_dir.join("tweakshader2.log");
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
}

impl log::Log for DualLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        let target = metadata.target();
        if target.starts_with("tweak_shader") {
            metadata.level() <= log::Level::Info
        } else {
            metadata.level() <= log::Level::Warn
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
                let _ = writeln!(
                    writer,
                    "[{}] {}: {}",
                    record.level(),
                    record.target(),
                    record.args()
                );
                if record.level() <= log::Level::Warn {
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
        let logger = DUAL_LOGGER.get_or_init(|| DualLogger {
            file: Mutex::new(DualLogger::open_log_file()),
        });
        let _ = log::set_logger(logger);
        log::set_max_level(log::LevelFilter::Info);
        log_panics::init();
        log::info!("TweakShader 2 logging initialized");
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
                label: Some("TweakShader2 WebGPU Device"),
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
            .set_title("Load TweakShader 2 File");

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
        self.src = Some(contents);
        self.src_path = Some(path);
        self.last_ui_shader_id = None;
        self.init_or_update(global, bit_depth);

        self.local_init
            .as_ref()
            .and_then(|init| init.build_error.clone())
    }
}
