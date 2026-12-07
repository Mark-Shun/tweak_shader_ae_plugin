use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use tweak_shader_core::AudioBandKind;

pub const AUDIO_TEXTURE_WIDTH: u32 = 512;
pub const AUDIO_TEXTURE_HEIGHT: u32 = 2;
pub const FFT_SIZE: usize = 1024;
pub const DEFAULT_SAMPLE_RATE: f32 = 44100.0;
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
        let mut texture_rgba8 =
            vec![0u8; (AUDIO_TEXTURE_WIDTH * AUDIO_TEXTURE_HEIGHT * 4) as usize];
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

pub struct AudioEngine {
    fft: Arc<dyn Fft<f32>>,
    hann_window: Vec<f32>,
}

impl std::fmt::Debug for AudioEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioEngine")
            .field("fft_size", &FFT_SIZE)
            .finish()
    }
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioEngine {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let hann_window: Vec<f32> = (0..FFT_SIZE)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (FFT_SIZE - 1) as f32).cos())
            })
            .collect();

        Self { fft, hann_window }
    }

    /// Lookback duration in seconds needed to keep hop smoothing deterministic across hosts.
    pub fn lookback_secs(smoothing: f32) -> f64 {
        let smooth = smoothing.clamp(0.0, 0.95);
        0.025 + (smooth as f64) * 0.18
    }

    /// Deterministically analyzes a mono PCM buffer ending at the current timeline instant.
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

        let mut texture_rgba8 =
            vec![0u8; (AUDIO_TEXTURE_WIDTH * AUDIO_TEXTURE_HEIGHT * 4) as usize];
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
}

#[cfg(feature = "file-decoder")]
pub mod file_decoder {
    use super::{AudioEngine, AudioFrame};
    use parking_lot::Mutex;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::SystemTime;
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    #[derive(Debug, Clone)]
    pub struct DecodedAudio {
        pub mono_pcm: Vec<f32>,
        pub sample_rate: f32,
    }

    #[derive(Debug, Default)]
    pub struct AudioFileCache {
        cached: Mutex<Option<(PathBuf, Option<SystemTime>, Arc<DecodedAudio>)>>,
    }

    impl AudioFileCache {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn invalidate(&self) {
            *self.cached.lock() = None;
        }

        pub fn load_or_get(&self, path: &Path) -> Result<Arc<DecodedAudio>, String> {
            let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
            {
                let guard = self.cached.lock();
                if let Some((cached_path, cached_mtime, audio)) = guard.as_ref() {
                    if cached_path == path && *cached_mtime == mtime {
                        return Ok(Arc::clone(audio));
                    }
                }
            }

            let decoded = Arc::new(decode_audio_file_mono(path)?);
            *self.cached.lock() = Some((path.to_path_buf(), mtime, Arc::clone(&decoded)));
            Ok(decoded)
        }

        pub fn analyze_at_time(
            &self,
            engine: &AudioEngine,
            path: &Path,
            time_secs: f64,
            gain: f32,
            smoothing: f32,
        ) -> Result<AudioFrame, String> {
            let decoded = self.load_or_get(path)?;
            if decoded.mono_pcm.is_empty() || decoded.sample_rate <= 0.0 || time_secs < 0.0 {
                return Ok(AudioFrame::silent(decoded.sample_rate.max(1.0)));
            }

            let sr = decoded.sample_rate as f64;
            let end_sample = ((time_secs * sr).round() as usize).min(decoded.mono_pcm.len());
            if end_sample == 0 {
                return Ok(AudioFrame::silent(decoded.sample_rate));
            }
            let lookback_samples =
                (AudioEngine::lookback_secs(smoothing) * sr).ceil() as usize;
            let start_sample = end_sample.saturating_sub(lookback_samples);

            Ok(engine.analyze_window(
                &decoded.mono_pcm[start_sample..end_sample],
                decoded.sample_rate,
                gain,
                smoothing,
            ))
        }
    }

    pub fn decode_audio_file_mono(path: &Path) -> Result<DecodedAudio, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Failed opening audio file '{}': {e}", path.display()))?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            hint.with_extension(ext);
        }

        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| format!("Failed probing audio format '{}': {e}", path.display()))?;

        let mut format = probed.format;
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| format!("No supported audio tracks in '{}'", path.display()))?;

        let track_id = track.id;
        let sample_rate = track
            .codec_params
            .sample_rate
            .unwrap_or(44100) as f32;

        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| format!("Unsupported audio codec in '{}': {e}", path.display()))?;

        let mut mono_pcm = Vec::new();

        loop {
            let packet = match format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    decoder.reset();
                    continue;
                }
                Err(_) => break,
            };

            if packet.track_id() != track_id {
                continue;
            }

            let decoded = match decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(_) => break,
            };

            let spec = *decoded.spec();
            let channels = spec.channels.count().max(1);
            let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
            sample_buf.copy_interleaved_ref(decoded);
            for frame in sample_buf.samples().chunks_exact(channels) {
                let sum: f32 = frame.iter().copied().sum();
                mono_pcm.push(sum / channels as f32);
            }
        }

        Ok(DecodedAudio {
            mono_pcm,
            sample_rate,
        })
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
        let engine = AudioEngine::new();
        let sr = 44100.0;

        let bass_pcm = generate_sine(100.0, sr, 4096);
        let bass_frame = engine.analyze_window(&bass_pcm, sr, 1.0, 0.3);
        assert!(
            bass_frame.bands.bass > bass_frame.bands.mid * 2.0
                && bass_frame.bands.bass > bass_frame.bands.treble * 2.0,
            "expected bass dominance, got {:?}",
            bass_frame.bands
        );
        let peak_bin = bass_frame
            .spectrum
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!((1..=4).contains(&peak_bin), "unexpected bass peak bin {peak_bin}");

        let mid_pcm = generate_sine(1000.0, sr, 4096);
        let mid_frame = engine.analyze_window(&mid_pcm, sr, 1.0, 0.3);
        assert!(
            mid_frame.bands.mid > mid_frame.bands.bass * 2.0
                && mid_frame.bands.mid > mid_frame.bands.treble * 2.0,
            "expected mid dominance, got {:?}",
            mid_frame.bands
        );

        let treble_pcm = generate_sine(10000.0, sr, 4096);
        let treble_frame = engine.analyze_window(&treble_pcm, sr, 1.0, 0.3);
        assert!(
            treble_frame.bands.treble > treble_frame.bands.bass * 2.0
                && treble_frame.bands.treble > treble_frame.bands.mid * 2.0,
            "expected treble dominance, got {:?}",
            treble_frame.bands
        );
    }

    #[test]
    fn audio_texture_format_and_mfr_determinism() {
        let engine = AudioEngine::new();
        let sr = 44100.0;
        let pcm = generate_sine(440.0, sr, 8192);

        let frame_a = engine.analyze_window(&pcm, sr, 1.2, 0.5);
        let frame_b = engine.analyze_window(&pcm, sr, 1.2, 0.5);

        assert_eq!(frame_a.texture_rgba8.len(), 512 * 2 * 4);
        assert_eq!(frame_a.texture_rgba8, frame_b.texture_rgba8);
        assert_eq!(frame_a.content_hash, frame_b.content_hash);
        assert!(frame_a.texture_rgba8.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[cfg(feature = "file-decoder")]
    #[test]
    fn wav_file_decodes_and_analyzes_deterministically_at_time() {
        use std::io::Write;

        let sr = 44100u32;
        let num_samples = 22050u32; // 0.5 s
        let data_bytes = num_samples * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // Mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());

        for i in 0..num_samples {
            let t = i as f32 / sr as f32;
            let sample = ((2.0 * std::f32::consts::PI * 1000.0 * t).sin() * 0.75 * 32767.0) as i16;
            wav.extend_from_slice(&sample.to_le_bytes());
        }

        let tmp_path = std::env::temp_dir().join("tweak_shader_audio_test_1khz.wav");
        {
            let mut f = std::fs::File::create(&tmp_path).expect("create temp wav");
            f.write_all(&wav).expect("write temp wav");
        }

        let engine = AudioEngine::new();
        let cache = file_decoder::AudioFileCache::new();
        let f1 = cache
            .analyze_at_time(&engine, &tmp_path, 0.35, 1.0, 0.3)
            .expect("decode wav f1");
        let f2 = cache
            .analyze_at_time(&engine, &tmp_path, 0.35, 1.0, 0.3)
            .expect("decode wav f2");

        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(f1.content_hash, f2.content_hash);
        assert!(
            f1.bands.mid > f1.bands.bass * 2.0 && f1.bands.mid > f1.bands.treble * 2.0,
            "expected 1kHz WAV mid dominance, got {:?}",
            f1.bands
        );
    }
}
