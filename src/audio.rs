use after_effects as ae;
use after_effects_sys as ae_sys;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::Arc;
pub use tweak_shader_audio::{
    AUDIO_TEXTURE_HEIGHT, AUDIO_TEXTURE_WIDTH, AudioEngine, AudioFrame, DEFAULT_SAMPLE_RATE,
    FFT_SIZE,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AudioCacheKey {
    param_index: i32,
    current_time: i32,
    time_scale: u32,
    gain_bits: u32,
    smoothing_bits: u32,
}

struct CheckedOutAudio {
    effect_ref: ae_sys::PF_ProgPtr,
    checkin_fn:
        Option<unsafe extern "C" fn(ae_sys::PF_ProgPtr, ae_sys::PF_LayerAudio) -> ae_sys::PF_Err>,
    audio: ae_sys::PF_LayerAudio,
}

impl Drop for CheckedOutAudio {
    fn drop(&mut self) {
        if !self.audio.is_null() {
            if let Some(checkin) = self.checkin_fn {
                unsafe {
                    let _ = checkin(self.effect_ref, self.audio);
                }
            }
        }
    }
}

pub struct AudioAnalyzer {
    engine: AudioEngine,
    cache: Mutex<VecDeque<(AudioCacheKey, Arc<AudioFrame>)>>,
}

impl std::fmt::Debug for AudioAnalyzer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioAnalyzer")
            .field("fft_size", &FFT_SIZE)
            .finish()
    }
}

impl Default for AudioAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioAnalyzer {
    const CACHE_CAPACITY: usize = 32;

    pub fn new() -> Self {
        Self {
            engine: AudioEngine::new(),
            cache: Mutex::new(VecDeque::with_capacity(Self::CACHE_CAPACITY)),
        }
    }

    pub fn invalidate_cache(&self) {
        self.cache.lock().clear();
    }

    pub fn analyze_window(
        &self,
        pcm_mono: &[f32],
        sample_rate: f32,
        gain: f32,
        smoothing: f32,
    ) -> AudioFrame {
        self.engine
            .analyze_window(pcm_mono, sample_rate, gain, smoothing)
    }

    pub fn checkout_and_analyze(
        &self,
        in_data: &ae::InData,
        audio_param_index: i32,
        gain: f32,
        smoothing: f32,
    ) -> Arc<AudioFrame> {
        let current_time = in_data.current_time();
        let time_scale = in_data.time_scale().max(1);
        let key = AudioCacheKey {
            param_index: audio_param_index,
            current_time,
            time_scale,
            gain_bits: gain.to_bits(),
            smoothing_bits: smoothing.to_bits(),
        };

        {
            let guard = self.cache.lock();
            if let Some((_, frame)) = guard.iter().find(|(k, _)| *k == key) {
                return Arc::clone(frame);
            }
        }

        let frame = Arc::new(
            Self::checkout_ae_pcm(in_data, audio_param_index, smoothing)
                .map(|(pcm, sr)| self.engine.analyze_window(&pcm, sr, gain, smoothing))
                .unwrap_or_else(|| AudioFrame::silent(DEFAULT_SAMPLE_RATE)),
        );

        let mut guard = self.cache.lock();
        if guard.len() >= Self::CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((key, Arc::clone(&frame)));
        frame
    }

    fn checkout_ae_pcm(
        in_data: &ae::InData,
        audio_param_index: i32,
        smoothing: f32,
    ) -> Option<(Vec<f32>, f32)> {
        let raw_in = unsafe { &*in_data.as_ptr() };
        let checkout_fn = raw_in.inter.checkout_layer_audio?;
        let get_data_fn = raw_in.inter.get_audio_data?;
        let checkin_fn = raw_in.inter.checkin_layer_audio;

        let current_time = in_data.current_time();
        let time_scale = in_data.time_scale().max(1);

        // Window ends at current_time. Minimum 1024 samples (~23.2 ms), scaling up to 200 ms
        // when smoothing > 0 so exponential smoothing across hops is deterministic.
        let window_secs = AudioEngine::lookback_secs(smoothing);
        let duration_ticks = ((window_secs * time_scale as f64).ceil() as i32).max(1);
        let start_ticks = current_time.saturating_sub(duration_ticks);

        let target_rate_ufixed = (DEFAULT_SAMPLE_RATE as u32) << 16;
        let mut audio_handle: ae_sys::PF_LayerAudio = std::ptr::null_mut();

        let err = unsafe {
            checkout_fn(
                raw_in.effect_ref,
                audio_param_index,
                start_ticks,
                duration_ticks,
                time_scale,
                target_rate_ufixed,
                ae_sys::PF_SSS_4 as i32,
                ae_sys::PF_Channels_STEREO as i32,
                ae_sys::PF_SIGNED_FLOAT as i32,
                &mut audio_handle,
            )
        };

        if err != 0 || audio_handle.is_null() {
            return None;
        }

        let _guard = CheckedOutAudio {
            effect_ref: raw_in.effect_ref,
            checkin_fn,
            audio: audio_handle,
        };

        let mut data_ptr: ae_sys::PF_SndSamplePtr = std::ptr::null_mut();
        let mut num_samples: ae_sys::A_long = 0;
        let mut rate_ufixed: ae_sys::PF_UFixed = 0;
        let mut bytes_per_sample: ae_sys::A_long = 0;
        let mut num_channels: ae_sys::A_long = 0;
        let mut fmt_signed: ae_sys::A_long = 0;

        let data_err = unsafe {
            get_data_fn(
                raw_in.effect_ref,
                audio_handle,
                &mut data_ptr,
                &mut num_samples,
                &mut rate_ufixed,
                &mut bytes_per_sample,
                &mut num_channels,
                &mut fmt_signed,
            )
        };

        if data_err != 0 || data_ptr.is_null() || num_samples <= 0 || num_channels <= 0 {
            return None;
        }

        let sample_rate = if rate_ufixed > 0 {
            (rate_ufixed as f32) / 65536.0
        } else {
            DEFAULT_SAMPLE_RATE
        };

        let n_frames = num_samples as usize;
        let channels = num_channels as usize;
        let total_elements = n_frames * channels;
        let mut mono = Vec::with_capacity(n_frames);

        match (bytes_per_sample, fmt_signed as u32) {
            (4, x) if x == ae_sys::PF_SIGNED_FLOAT as u32 => {
                let slice =
                    unsafe { std::slice::from_raw_parts(data_ptr as *const f32, total_elements) };
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().copied().sum();
                    mono.push(sum / channels as f32);
                }
            }
            (4, _) => {
                let slice =
                    unsafe { std::slice::from_raw_parts(data_ptr as *const i32, total_elements) };
                let inv = 1.0 / (i32::MAX as f32);
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().map(|&v| v as f32 * inv).sum();
                    mono.push(sum / channels as f32);
                }
            }
            (2, _) => {
                let slice =
                    unsafe { std::slice::from_raw_parts(data_ptr as *const i16, total_elements) };
                let inv = 1.0 / 32768.0;
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().map(|&v| v as f32 * inv).sum();
                    mono.push(sum / channels as f32);
                }
            }
            (1, _) => {
                let slice =
                    unsafe { std::slice::from_raw_parts(data_ptr as *const i8, total_elements) };
                let inv = 1.0 / 128.0;
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().map(|&v| v as f32 * inv).sum();
                    mono.push(sum / channels as f32);
                }
            }
            _ => return None,
        }

        Some((mono, sample_rate))
    }
}
