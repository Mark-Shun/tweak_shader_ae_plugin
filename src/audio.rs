use after_effects as ae;
use after_effects_sys as ae_sys;
use parking_lot::Mutex;
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use tweak_shader_core::AudioBandKind;

pub const AUDIO_TEXTURE_WIDTH: u32 = 512;
pub const AUDIO_TEXTURE_HEIGHT: u32 = 2;
pub const FFT_SIZE: usize = 1024;
const DEFAULT_SAMPLE_RATE: f32 = 44100.0;
const HOP_SIZE: usize = 256;
const MIN_DB: f32 = -70.0;
const MAX_DB: f32 = 0.0;

#[derive(Debug, Clone, Copy, Default)]
pub struct AudioBands {
    pub sub_bass: f32,
    pub bass: f32,
    pub low_mid: f32,
    pub mid: f32,
    pub high_mid: f32,
    pub treble: f32,
    pub volume: f32,
}

#[derive(Debug, Clone)]
pub struct AudioFrame {
    /// 512x2 RGBA8 Shadertoy-compatible audio texture:
    /// - Row 0: log-scaled FFT magnitude spectrum [0..255]
    /// - Row 1: time-domain PCM waveform mapped [-1..1] -> [0..255]
    pub texture_rgba8: Vec<u8>,
    pub spectrum: [f32; 512],
    pub sample_rate: f32,
    pub bands: AudioBands,
    pub content_hash: u64,
}

impl AudioFrame {
    pub fn silent(sample_rate: f32) -> Self {
        let mut texture_rgba8 = vec![0u8; (AUDIO_TEXTURE_WIDTH * AUDIO_TEXTURE_HEIGHT * 4) as usize];
        // Row 0: alpha = 255, rgb = 0
        for x in 0..AUDIO_TEXTURE_WIDTH as usize {
            texture_rgba8[x * 4 + 3] = 255;
        }
        // Row 1: waveform midpoint = 128, alpha = 255
        let row1_offset = (AUDIO_TEXTURE_WIDTH * 4) as usize;
        for x in 0..AUDIO_TEXTURE_WIDTH as usize {
            let base = row1_offset + x * 4;
            texture_rgba8[base] = 128;
            texture_rgba8[base + 1] = 128;
            texture_rgba8[base + 2] = 128;
            texture_rgba8[base + 3] = 255;
        }
        Self {
            texture_rgba8,
            spectrum: [0.0; 512],
            sample_rate,
            bands: AudioBands::default(),
            content_hash: 0,
        }
    }

    pub fn band_value(&self, kind: AudioBandKind) -> f32 {
        match kind {
            AudioBandKind::SubBass => self.bands.sub_bass,
            AudioBandKind::Bass => self.bands.bass,
            AudioBandKind::LowMid => self.bands.low_mid,
            AudioBandKind::Mid => self.bands.mid,
            AudioBandKind::HighMid => self.bands.high_mid,
            AudioBandKind::Treble => self.bands.treble,
            AudioBandKind::Volume => self.bands.volume,
            AudioBandKind::CustomHz { min_hz, max_hz } => self.band_energy_hz(min_hz, max_hz),
        }
    }

    pub fn band_energy_hz(&self, min_hz: f32, max_hz: f32) -> f32 {
        let bin_hz = self.sample_rate / FFT_SIZE as f32;
        if bin_hz <= 0.0 {
            return 0.0;
        }
        let start_bin = ((min_hz / bin_hz).floor() as isize).clamp(1, 511) as usize;
        let end_bin = ((max_hz / bin_hz).ceil() as isize).clamp(start_bin as isize, 511) as usize;

        let mut sum = 0.0f32;
        let mut count = 0usize;
        for bin in start_bin..=end_bin {
            sum += self.spectrum[bin];
            count += 1;
        }
        if count > 0 {
            (sum / count as f32).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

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
    checkin_fn: Option<unsafe extern "C" fn(ae_sys::PF_ProgPtr, ae_sys::PF_LayerAudio) -> ae_sys::PF_Err>,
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
    fft: Arc<dyn Fft<f32>>,
    hann_window: Vec<f32>,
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
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let hann_window: Vec<f32> = (0..FFT_SIZE)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (FFT_SIZE - 1) as f32).cos())
            })
            .collect();

        Self {
            fft,
            hann_window,
            cache: Mutex::new(VecDeque::with_capacity(Self::CACHE_CAPACITY)),
        }
    }

    pub fn invalidate_cache(&self) {
        self.cache.lock().clear();
    }

    /// Deterministically analyzes a mono PCM buffer ending at the current timeline instant.
    /// Running overlapping Hann-windowed hops forward across the lookback window ensures
    /// identical output regardless of MFR render thread ordering or timeline scrubbing.
    pub fn analyze_window(
        &self,
        pcm_mono: &[f32],
        sample_rate: f32,
        gain: f32,
        smoothing: f32,
    ) -> AudioFrame {
        if pcm_mono.is_empty() || sample_rate <= 0.0 {
            return AudioFrame::silent(DEFAULT_SAMPLE_RATE);
        }

        let gain = gain.max(0.0);
        let smooth = smoothing.clamp(0.0, 0.95);
        let alpha = 1.0 - smooth;

        // Window normalization compensation for Hann window coherent gain (0.5).
        let norm_scale = 2.0 / FFT_SIZE as f32;

        let mut smoothed_spectrum = [0.0f32; 512];
        let mut scratch = vec![Complex::new(0.0f32, 0.0f32); self.fft.get_inplace_scratch_len()];
        let mut buffer = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE];

        let mut hop_starts = Vec::new();
        if pcm_mono.len() <= FFT_SIZE {
            hop_starts.push(0usize);
        } else {
            let mut end = pcm_mono.len();
            while end >= FFT_SIZE {
                hop_starts.push(end - FFT_SIZE);
                if end < FFT_SIZE + HOP_SIZE {
                    break;
                }
                end -= HOP_SIZE;
            }
            hop_starts.reverse();
        }

        for (hop_idx, &start) in hop_starts.iter().enumerate() {
            let slice = &pcm_mono[start..(start + FFT_SIZE).min(pcm_mono.len())];
            // Right-align if shorter than FFT_SIZE so the most recent samples sit at the end.
            let pad = FFT_SIZE.saturating_sub(slice.len());
            for (i, slot) in buffer.iter_mut().enumerate() {
                let sample = if i >= pad { slice[i - pad] } else { 0.0 };
                *slot = Complex::new(sample * self.hann_window[i], 0.0);
            }

            self.fft.process_with_scratch(&mut buffer, &mut scratch);

            for (bin, c) in buffer.iter().take(512).enumerate() {
                let mag = c.norm() * norm_scale;
                let db = 20.0 * mag.max(1e-7).log10();
                let normalized = ((db - MIN_DB) / (MAX_DB - MIN_DB)).clamp(0.0, 1.0);
                let gained = (normalized * gain).clamp(0.0, 1.0);

                if hop_idx == 0 {
                    smoothed_spectrum[bin] = gained;
                } else {
                    smoothed_spectrum[bin] = alpha * gained + smooth * smoothed_spectrum[bin];
                }
            }
        }

        // Compute RMS volume from the latest up to 1024 samples.
        let rms_tail_start = pcm_mono.len().saturating_sub(FFT_SIZE);
        let rms_slice = &pcm_mono[rms_tail_start..];
        let rms = if !rms_slice.is_empty() {
            let sum_sq: f32 = rms_slice.iter().map(|&s| s * s).sum();
            ((sum_sq / rms_slice.len() as f32).sqrt() * gain * 2.0).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut texture_rgba8 = vec![0u8; (AUDIO_TEXTURE_WIDTH * AUDIO_TEXTURE_HEIGHT * 4) as usize];
        // Row 0: FFT spectrum
        for (x, &val) in smoothed_spectrum.iter().enumerate() {
            let byte = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let idx = x * 4;
            texture_rgba8[idx] = byte;
            texture_rgba8[idx + 1] = byte;
            texture_rgba8[idx + 2] = byte;
            texture_rgba8[idx + 3] = 255;
        }

        // Row 1: latest 512 waveform samples
        let wf_start = pcm_mono.len().saturating_sub(AUDIO_TEXTURE_WIDTH as usize);
        let wf_slice = &pcm_mono[wf_start..];
        let wf_pad = (AUDIO_TEXTURE_WIDTH as usize).saturating_sub(wf_slice.len());
        let row1_offset = (AUDIO_TEXTURE_WIDTH * 4) as usize;
        for x in 0..AUDIO_TEXTURE_WIDTH as usize {
            let s = if x >= wf_pad { wf_slice[x - wf_pad] } else { 0.0 };
            let norm = (s * gain * 0.5 + 0.5).clamp(0.0, 1.0);
            let byte = (norm * 255.0 + 0.5) as u8;
            let idx = row1_offset + x * 4;
            texture_rgba8[idx] = byte;
            texture_rgba8[idx + 1] = byte;
            texture_rgba8[idx + 2] = byte;
            texture_rgba8[idx + 3] = 255;
        }

        let mut frame = AudioFrame {
            texture_rgba8,
            spectrum: smoothed_spectrum,
            sample_rate,
            bands: AudioBands::default(),
            content_hash: 0,
        };

        frame.bands = AudioBands {
            sub_bass: frame.band_energy_hz(20.0, 60.0),
            bass: frame.band_energy_hz(60.0, 250.0),
            low_mid: frame.band_energy_hz(250.0, 500.0),
            mid: frame.band_energy_hz(500.0, 2000.0),
            high_mid: frame.band_energy_hz(2000.0, 6000.0),
            treble: frame.band_energy_hz(6000.0, 16000.0),
            volume: rms,
        };

        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        frame.texture_rgba8.hash(&mut hasher);
        frame.bands.volume.to_bits().hash(&mut hasher);
        frame.content_hash = hasher.finish();

        frame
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
                .map(|(pcm, sr)| self.analyze_window(&pcm, sr, gain, smoothing))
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
        let smooth = smoothing.clamp(0.0, 0.95);
        let window_secs = 0.025 + (smooth as f64) * 0.18;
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
                let slice = unsafe { std::slice::from_raw_parts(data_ptr as *const f32, total_elements) };
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().copied().sum();
                    mono.push(sum / channels as f32);
                }
            }
            (4, _) => {
                let slice = unsafe { std::slice::from_raw_parts(data_ptr as *const i32, total_elements) };
                let inv = 1.0 / (i32::MAX as f32);
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().map(|&v| v as f32 * inv).sum();
                    mono.push(sum / channels as f32);
                }
            }
            (2, _) => {
                let slice = unsafe { std::slice::from_raw_parts(data_ptr as *const i16, total_elements) };
                let inv = 1.0 / 32768.0;
                for frame in slice.chunks_exact(channels) {
                    let sum: f32 = frame.iter().map(|&v| v as f32 * inv).sum();
                    mono.push(sum / channels as f32);
                }
            }
            (1, _) => {
                let slice = unsafe { std::slice::from_raw_parts(data_ptr as *const i8, total_elements) };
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

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_sine(freq_hz: f32, sample_rate: f32, num_samples: usize) -> Vec<f32> {
        (0..num_samples)
            .map(|i| {
                let t = i as f32 / sample_rate;
                (2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.8
            })
            .collect()
    }

    #[test]
    fn fft_isolates_bass_mid_treble_sines() {
        let analyzer = AudioAnalyzer::new();
        let sr = 44100.0;

        let bass_pcm = generate_sine(100.0, sr, 4096);
        let bass_frame = analyzer.analyze_window(&bass_pcm, sr, 1.0, 0.3);
        assert!(
            bass_frame.bands.bass > bass_frame.bands.mid * 2.0
                && bass_frame.bands.bass > bass_frame.bands.treble * 2.0,
            "expected bass dominance, got {:?}",
            bass_frame.bands
        );
        // Bin ~ 100 * 1024 / 44100 ~= 2
        let peak_bin = bass_frame
            .spectrum
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!((1..=4).contains(&peak_bin), "unexpected bass peak bin {peak_bin}");

        let mid_pcm = generate_sine(1000.0, sr, 4096);
        let mid_frame = analyzer.analyze_window(&mid_pcm, sr, 1.0, 0.3);
        assert!(
            mid_frame.bands.mid > mid_frame.bands.bass * 2.0
                && mid_frame.bands.mid > mid_frame.bands.treble * 2.0,
            "expected mid dominance, got {:?}",
            mid_frame.bands
        );

        let treble_pcm = generate_sine(10000.0, sr, 4096);
        let treble_frame = analyzer.analyze_window(&treble_pcm, sr, 1.0, 0.3);
        assert!(
            treble_frame.bands.treble > treble_frame.bands.bass * 2.0
                && treble_frame.bands.treble > treble_frame.bands.mid * 2.0,
            "expected treble dominance, got {:?}",
            treble_frame.bands
        );
    }

    #[test]
    fn audio_texture_format_and_mfr_determinism() {
        let analyzer = AudioAnalyzer::new();
        let sr = 44100.0;
        let pcm = generate_sine(440.0, sr, 8192);

        let frame_a = analyzer.analyze_window(&pcm, sr, 1.2, 0.5);
        let frame_b = analyzer.analyze_window(&pcm, sr, 1.2, 0.5);

        assert_eq!(frame_a.texture_rgba8.len(), 512 * 2 * 4);
        assert_eq!(frame_a.texture_rgba8, frame_b.texture_rgba8);
        assert_eq!(frame_a.content_hash, frame_b.content_hash);
        // Alpha must always be 255 in both rows
        assert!(frame_a.texture_rgba8.chunks_exact(4).all(|px| px[3] == 255));
    }
}
