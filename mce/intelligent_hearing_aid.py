
import argparse
import json
import math
import sys
import threading
import time
from typing import Optional, Tuple
from collections import deque

import numpy as np

try:
    import sounddevice as sd
except Exception as e:
    print("Error: sounddevice is required. Install with 'pip install sounddevice'", file=sys.stderr)
    raise

try:
    from flask import Flask, jsonify, send_from_directory
    from flask_cors import CORS
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("Warning: Flask not available. Web dashboard disabled. Install with 'pip install flask flask-cors'")



# ------------------------------- Configuration -------------------------------
# Default configuration values. These can be overridden via CLI arguments.
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_BLOCKSIZE = 1024  # ~21.3 ms at 48kHz. Keep small for low latency
DEFAULT_TARGET_RMS = 0.05  # Target RMS level for AGC
DEFAULT_AGC_ATTACK = 0.02  # seconds (fast attenuation when loud)
DEFAULT_AGC_RELEASE = 0.30  # seconds (slow gain-up when quiet)

# EQ band default gains in dB (shelving/peaking filters)
DEFAULT_LOW_GAIN_DB = 0.0      # Low shelf around ~200 Hz
DEFAULT_MIDLOW_GAIN_DB = 2.0   # Peaking around ~600 Hz
DEFAULT_MIDHIGH_GAIN_DB = 1.0  # Peaking around ~1500 Hz
DEFAULT_HIGH_GAIN_DB = -2.0    # High shelf around ~4000 Hz

# Safe limiter threshold
LIMITER_THRESHOLD = 0.98

# Global metrics for web dashboard
metrics = {
    'input_rms': 0.0,
    'output_rms': 0.0,
    'denoised_rms': 0.0,
    'agc_rms': 0.0,
    'agc_gain': 1.0,
    'master_volume': 1.0,
    'speech_prob': 0.0,
    'input_spectrum': [],
    'denoised_spectrum': [],
    'agc_spectrum': [],
    'output_spectrum': [],
    'input_waveform': [],
    'output_waveform': [],
    'eq_gains': [0.0, 0.0, 0.0, 0.0],
    'noise_reduction_active': False,
    'timestamp': time.time()
}
metrics_lock = threading.Lock()


# ---------------------------- Utility Functions ------------------------------
def print_devices() -> None:
    """Print available audio devices using sounddevice."""
    try:
        devices = sd.query_devices()
    except Exception as e:
        print(f"Failed querying devices: {e}", file=sys.stderr)
        return
    for idx, dev in enumerate(devices):
        print(f"[{idx}] {dev['name']} | inputs={dev['max_input_channels']} outputs={dev['max_output_channels']}")


def auto_select_devices() -> Tuple[Optional[int], Optional[int]]:
    """Attempt to auto-select reasonable input/output devices.

    Prefers USB devices for input/output; falls back to system defaults.
    Returns (input_device_index, output_device_index). Can be None to use defaults.
    """
    try:
        devices = sd.query_devices()
    except Exception:
        return (None, None)

    input_idx = None
    output_idx = None

    # Prefer devices containing 'USB' for input
    for idx, dev in enumerate(devices):
        if dev.get('max_input_channels', 0) > 0:
            name = (dev.get('name') or '').lower()
            if 'usb' in name:
                input_idx = idx
                break
    
    if input_idx is None:
        for idx, dev in enumerate(devices):
            if dev.get('max_input_channels', 0) > 0:
                input_idx = idx
                break

    candidates = []
    for idx, dev in enumerate(devices):
        if dev.get('max_output_channels', 0) > 0:
            name = (dev.get('name') or '').lower()
            score = 0
            if 'hands-free' in name or 'hf audio' in name:
                score -= 100
            if 'boat' in name or 'stone' in name:
                score += 50
            if 'bluetooth' in name:
                score += 40
            if 'stereo' in name:
                score += 30
            if 'usb' in name:
                score += 20
            if 'headphone' in name:
                score += 10
            if 'speaker' in name:
                score += 5
            candidates.append((score, idx))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        output_idx = candidates[0][1]
    # Fallback: first device with output channels
    if output_idx is None:
        for idx, dev in enumerate(devices):
            if dev.get('max_output_channels', 0) > 0:
                output_idx = idx
                break

    return (input_idx, output_idx)


# ------------------------------- DSP: Filters --------------------------------
class Biquad:
    """Simple biquad IIR filter supporting low/high shelf and peaking EQ.

    Uses RBJ Audio EQ Cookbook formulas.
    Maintains internal state across blocks for real-time processing.
    """

    def __init__(self, kind: str, freq: float, q: float, gain_db: float, sample_rate: float):
        self.kind = kind
        self.freq = max(10.0, float(freq))
        self.q = max(0.05, float(q))
        self.gain_db = float(gain_db)
        self.fs = float(sample_rate)
        self.b0 = self.b1 = self.b2 = 0.0
        self.a0 = self.a1 = self.a2 = 1.0
        self.z1 = 0.0
        self.z2 = 0.0
        self._compute_coeffs()

    def update(self, gain_db: Optional[float] = None):
        if gain_db is not None:
            self.gain_db = float(gain_db)
        self._compute_coeffs()

    def _compute_coeffs(self):
        A = 10 ** (self.gain_db / 40.0)
        w0 = 2 * math.pi * self.freq / self.fs
        alpha = math.sin(w0) / (2 * self.q)
        cosw0 = math.cos(w0)

        if self.kind == 'lowshelf':
            sqrtA = math.sqrt(A)
            b0 = A * ((A + 1) - (A - 1) * cosw0 + 2 * sqrtA * alpha)
            b1 = 2 * A * ((A - 1) - (A + 1) * cosw0)
            b2 = A * ((A + 1) - (A - 1) * cosw0 - 2 * sqrtA * alpha)
            a0 = (A + 1) + (A - 1) * cosw0 + 2 * sqrtA * alpha
            a1 = -2 * ((A - 1) + (A + 1) * cosw0)
            a2 = (A + 1) + (A - 1) * cosw0 - 2 * sqrtA * alpha
        elif self.kind == 'highshelf':
            sqrtA = math.sqrt(A)
            b0 = A * ((A + 1) + (A - 1) * cosw0 + 2 * sqrtA * alpha)
            b1 = -2 * A * ((A - 1) + (A + 1) * cosw0)
            b2 = A * ((A + 1) + (A - 1) * cosw0 - 2 * sqrtA * alpha)
            a0 = (A + 1) - (A - 1) * cosw0 + 2 * sqrtA * alpha
            a1 = 2 * ((A - 1) - (A + 1) * cosw0)
            a2 = (A + 1) - (A - 1) * cosw0 - 2 * sqrtA * alpha
        elif self.kind == 'peaking':
            b0 = 1 + alpha * A
            b1 = -2 * cosw0
            b2 = 1 - alpha * A
            a0 = 1 + alpha / A
            a1 = -2 * cosw0
            a2 = 1 - alpha / A
        else:
            # Pass-through if unknown kind
            b0, b1, b2 = 1.0, 0.0, 0.0
            a0, a1, a2 = 1.0, 0.0, 0.0

        # Normalize
        self.b0 = b0 / a0
        self.b1 = b1 / a0
        self.b2 = b2 / a0
        self.a1 = a1 / a0
        self.a2 = a2 / a0

    def process(self, x: np.ndarray) -> np.ndarray:
        y = np.empty_like(x)
        z1 = self.z1
        z2 = self.z2
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        for i in range(x.shape[0]):
            w = x[i] - a1 * z1 - a2 * z2
            y[i] = b0 * w + b1 * z1 + b2 * z2
            z2 = z1
            z1 = w
        self.z1 = z1
        self.z2 = z2
        return y


# --------------------------- DSP: Simplified Spectral Subtract ---------------------------
class SpectralSubtractor:
    """Simplified spectral subtraction - minimal processing to avoid artifacts."""

    def __init__(self, blocksize: int, sample_rate: int, reduction: float = 0.2, floor_frac: float = 0.2, smooth_alpha: float = 0.8, freq_smooth: bool = False):
        self.N = int(blocksize)
        self.fs = int(sample_rate)
        # Very gentle reduction to prevent artifacts
        self.reduction = float(reduction)
        self.floor_frac = max(0.0, min(1.0, float(floor_frac)))
        self.smooth_alpha = max(0.0, min(0.99, float(smooth_alpha)))
        self.freq_smooth = bool(freq_smooth)
        
        # Simple window - no overlap-add to avoid block size issues
        self.window = np.ones(self.N, dtype=np.float32)  # Rectangular window for minimal artifacts
        
        self.noise_mag = np.zeros(self.N // 2 + 1, dtype=np.float32)
        self.initialized = False
        self.prev_sub_mag = np.zeros(self.N // 2 + 1, dtype=np.float32)

    def _estimate_noise(self, mag: np.ndarray, speech_prob: float) -> None:
        # Very slow, gentle noise update
        beta = 0.98 if speech_prob > 0.5 else 0.95
        self.noise_mag = beta * self.noise_mag + (1 - beta) * mag
        self.initialized = True

    def process(self, x: np.ndarray, speech_prob: float) -> np.ndarray:
        # Ensure correct size - no padding/truncation that changes block size
        if x.shape[0] != self.N:
            # Only pad if absolutely necessary, maintain original size
            if x.shape[0] < self.N:
                x_padded = np.zeros(self.N, dtype=np.float32)
                x_padded[:x.shape[0]] = x
                x = x_padded
            else:
                x = x[:self.N]
        
        # Minimal windowing to preserve signal
        xw = x * self.window
        X = np.fft.rfft(xw)
        mag = np.abs(X)
        phase = np.angle(X)

        # Only update noise when clearly non-speech
        if not self.initialized or speech_prob < 0.2:
            self._estimate_noise(mag, speech_prob)

        # Very gentle subtraction - preserve most of the signal
        noise_estimate = self.reduction * self.noise_mag
        # Use higher floor to preserve speech
        sub_mag = np.maximum(mag - noise_estimate, self.floor_frac * mag)
        
        # Disable temporal smoothing to prevent echo/reverb artifacts
        # Temporal smoothing can cause delayed response that sounds like echo
        # if self.smooth_alpha > 0.0:
        #     sub_mag = self.smooth_alpha * self.prev_sub_mag + (1.0 - self.smooth_alpha) * sub_mag
        #     self.prev_sub_mag = sub_mag
        
        # Preserve original phase completely
        Y = sub_mag * np.exp(1j * phase)
        y = np.fft.irfft(Y, n=self.N)
        
        # Return same size as input to avoid block size mismatches
        if y.shape[0] > x.shape[0]:
            y = y[:x.shape[0]]
        elif y.shape[0] < x.shape[0]:
            y = np.pad(y, (0, x.shape[0] - y.shape[0]), mode='constant')
        
        return y.astype(np.float32)


# ----------------------------- DSP: AGC (RMS) --------------------------------
class AGC:
    """Automatic Gain Control targeting a desired RMS with attack/release."""

    def __init__(self, target_rms: float, attack: float, release: float, sample_rate: int, blocksize: int, min_gain: float = 0.5, max_gain: float = 3.0):
        self.target = float(target_rms)
        self.attack = float(attack)
        self.release = float(release)
        self.fs = int(sample_rate)
        self.N = int(blocksize)
        self.gain = 1.0
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)

    def process(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        rms = math.sqrt(float(np.mean(x * x)) + 1e-12)
        desired_gain = self.target / max(rms, 1e-8)
        desired_gain = max(self.min_gain, min(self.max_gain, desired_gain))

        block_dt = self.N / self.fs
        if desired_gain < self.gain:
            tau = max(self.attack, 1e-4)
        else:
            tau = max(self.release, 1e-4)
        alpha = math.exp(-block_dt / tau)
        self.gain = alpha * self.gain + (1 - alpha) * desired_gain
        y = x * self.gain
        return y, rms


# --------------------------- DSP: Limiter & Volume ----------------------------
def soft_limit(x: np.ndarray, threshold: float = LIMITER_THRESHOLD) -> np.ndarray:
    """Soft limiter to prevent clipping. Applies gentle compression near threshold."""
    y = np.copy(x)
    th = float(threshold)
    absx = np.abs(y)
    # Soft knee compression when exceeding threshold
    over = absx > th
    if np.any(over):
        delta = absx[over] - th
        # Smooth compression curve
        comp = th + delta / (1.0 + (delta / 0.05))
        y[over] = np.sign(y[over]) * comp
    # Hard clip safety
    y = np.clip(y, -1.0, 1.0)
    return y


# --------------------------- Speech Presence (VAD) ----------------------------
class SimpleVAD:
    """Simple speech presence estimation using band-limited energy ratio."""

    def __init__(self, sample_rate: int, blocksize: int):
        self.fs = int(sample_rate)
        self.N = int(blocksize)
        self.window = np.hanning(self.N).astype(np.float32)

    def speech_probability(self, x: np.ndarray) -> float:
        X = np.fft.rfft(x * self.window)
        mag2 = np.abs(X) ** 2
        freqs = np.fft.rfftfreq(self.N, 1.0 / self.fs)
        speech_band = (freqs >= 300.0) & (freqs <= 3400.0)
        speech_energy = float(np.sum(mag2[speech_band]) + 1e-12)
        total_energy = float(np.sum(mag2) + 1e-12)
        ratio = speech_energy / total_energy
        # Map ratio to probability with simple shaping
        prob = max(0.0, min(1.0, 2.5 * (ratio - 0.05)))
        return prob


# ------------------------------ Main Processing -------------------------------
class HearingAidProcessor:
    """End-to-end processing chain: noise reduction, AGC, EQ, limiter, volume."""

    def __init__(
        self,
        sample_rate: int,
        blocksize: int,
        target_rms: float,
        agc_attack: float,
        agc_release: float,
        band_gains_db: Tuple[float, float, float, float],
        nr_strength: float,
        nr_floor: float,
        nr_smooth: float,
        nr_freq_smooth: bool,
        use_agc: bool,
        use_eq: bool,
        use_volume: bool,
        agc_min_gain: float,
        agc_max_gain: float,
    ):
        self.fs = int(sample_rate)
        self.N = int(blocksize)

        # Modules
        self.vad = SimpleVAD(self.fs, self.N)
        self.ssub = SpectralSubtractor(self.N, self.fs, reduction=nr_strength, floor_frac=nr_floor, smooth_alpha=nr_smooth, freq_smooth=nr_freq_smooth)
        self.agc = AGC(target_rms, agc_attack, agc_release, self.fs, self.N, min_gain=agc_min_gain, max_gain=agc_max_gain)

        
        low_g, midlow_g, midhigh_g, high_g = band_gains_db
        self.eq_low = Biquad('lowshelf', freq=200.0, q=0.707, gain_db=low_g, sample_rate=self.fs)
        self.eq_midlow = Biquad('peaking', freq=600.0, q=1.0, gain_db=midlow_g, sample_rate=self.fs)
        self.eq_midhigh = Biquad('peaking', freq=1500.0, q=1.0, gain_db=midhigh_g, sample_rate=self.fs)
        self.eq_high = Biquad('highshelf', freq=4000.0, q=0.707, gain_db=high_g, sample_rate=self.fs)

        # Master volume scalar adjusts with input intensity
        self.master_volume = 1.0
        self.use_agc = bool(use_agc)
        self.use_eq = bool(use_eq)
        self.use_volume = bool(use_volume)

    def _adaptive_eq(self, speech_prob: float):
        # When speech likely present, gently boost mids; when not, cut highs
        if speech_prob > 0.6:
            self.eq_midlow.update(gain_db=min(self.eq_midlow.gain_db + 0.5, 6.0))
            self.eq_midhigh.update(gain_db=min(self.eq_midhigh.gain_db + 0.3, 6.0))
            self.eq_high.update(gain_db=min(self.eq_high.gain_db + 0.0, 6.0))
        else:
            self.eq_midlow.update(gain_db=max(self.eq_midlow.gain_db - 0.2, -6.0))
            self.eq_midhigh.update(gain_db=max(self.eq_midhigh.gain_db - 0.2, -6.0))
            self.eq_high.update(gain_db=max(self.eq_high.gain_db - 0.5, -12.0))

    def _dynamic_volume(self, rms_after_agc: float):
        # Adjust master volume modestly based on loudness
        target = self.agc.target
        loud_ratio = (rms_after_agc - target) / max(target, 1e-8)
        loud_ratio = max(-1.0, min(1.0, loud_ratio))
        # Map ratio to small volume change (±20%)
        desired = 1.0 - 0.2 * loud_ratio
        desired = max(0.6, min(1.4, desired))
        # Smooth towards desired
        alpha = 0.8
        self.master_volume = alpha * self.master_volume + (1 - alpha) * desired

    def process_block(self, x_mono: np.ndarray) -> np.ndarray:
        # Speech presence probability
        speech_prob = self.vad.speech_probability(x_mono)

        # Only apply noise reduction if enabled and reduction > 0
        if self.ssub.reduction > 0.01:
            x_denoised = self.ssub.process(x_mono, speech_prob=speech_prob)
            # Ensure output size matches input to prevent echo
            if x_denoised.shape[0] != x_mono.shape[0]:
                if x_denoised.shape[0] < x_mono.shape[0]:
                    x_denoised = np.pad(x_denoised, (0, x_mono.shape[0] - x_denoised.shape[0]), mode='constant')
                else:
                    x_denoised = x_denoised[:x_mono.shape[0]]
        else:
            x_denoised = x_mono.copy()

        x_agc, in_rms = (x_denoised, 0.0)
        if self.use_agc:
            x_agc, in_rms = self.agc.process(x_denoised)

        x_eq = x_agc
        if self.use_eq:
            self._adaptive_eq(speech_prob)
            x_eq = self.eq_low.process(x_eq)
            x_eq = self.eq_midlow.process(x_eq)
            x_eq = self.eq_midhigh.process(x_eq)
            x_eq = self.eq_high.process(x_eq)

        out_rms = math.sqrt(float(np.mean(x_eq * x_eq)) + 1e-12)
        if self.use_volume:
            self._dynamic_volume(out_rms)
        x_vol = x_eq * self.master_volume

        # Safe limiter
        y = soft_limit(x_vol, threshold=LIMITER_THRESHOLD)
        
        # Update metrics for web dashboard
        with metrics_lock:
            metrics['input_rms'] = float(in_rms)
            metrics['output_rms'] = float(out_rms)
            metrics['agc_gain'] = float(self.agc.gain)
            metrics['master_volume'] = float(self.master_volume)
            metrics['speech_prob'] = float(speech_prob)
            metrics['eq_gains'] = [
                float(self.eq_low.gain_db),
                float(self.eq_midlow.gain_db),
                float(self.eq_midhigh.gain_db),
                float(self.eq_high.gain_db)
            ]
            
            # Compute spectra for visualization (downsampled)
            if len(x_mono) >= 256:
                X_in = np.abs(np.fft.rfft(x_mono[:256] * np.hanning(256)))[:128]
                X_out = np.abs(np.fft.rfft(y[:256] * np.hanning(256)))[:128]
                # Also compute after noise reduction and after AGC for comparison
                if len(x_denoised) >= 256:
                    X_denoised = np.abs(np.fft.rfft(x_denoised[:256] * np.hanning(256)))[:128]
                else:
                    X_denoised = X_in.copy()
                if len(x_agc) >= 256:
                    X_agc = np.abs(np.fft.rfft(x_agc[:256] * np.hanning(256)))[:128]
                else:
                    X_agc = X_denoised.copy()
                metrics['input_spectrum'] = X_in.tolist()
                metrics['denoised_spectrum'] = X_denoised.tolist()
                metrics['agc_spectrum'] = X_agc.tolist()
                metrics['output_spectrum'] = X_out.tolist()
            
            # Waveform (downsampled) - input and output for comparison
            if len(x_mono) > 0:
                step = max(1, len(x_mono) // 200)
                metrics['input_waveform'] = x_mono[::step].tolist()[:200]
            if len(y) > 0:
                step = max(1, len(y) // 200)
                metrics['output_waveform'] = y[::step].tolist()[:200]
            
            # Processing stage RMS values
            metrics['denoised_rms'] = float(math.sqrt(float(np.mean(x_denoised * x_denoised)) + 1e-12))
            metrics['agc_rms'] = float(math.sqrt(float(np.mean(x_agc * x_agc)) + 1e-12))
            metrics['noise_reduction_active'] = bool(self.ssub.reduction > 0.01)
            
            metrics['timestamp'] = time.time()
        
        return y.astype(np.float32)


# ------------------------------ Audio Callback --------------------------------
class RealTimeHearingAid:
    """Real-time audio engine integrating sounddevice with the processing chain."""

    def __init__(
        self,
        sample_rate: int,
        blocksize: int,
        target_rms: float,
        agc_attack: float,
        agc_release: float,
        eq_gains_db: Tuple[float, float, float, float],
        input_device: Optional[int],
        output_device: Optional[int],
        tone_test: bool = False,
        tone_freq: float = 440.0,
        tone_amp: float = 0.2,
        nr_strength: float = 0.2,
        nr_floor: float = 0.2,
        nr_smooth: float = 0.8,
        nr_freq_smooth: bool = False,
        use_agc: bool = True,
        use_eq: bool = True,
        use_volume: bool = True,
        agc_min_gain: float = 0.5,
        agc_max_gain: float = 3.0,
    ):
        self.fs = int(sample_rate)
        self.N = int(blocksize)
        self.proc = HearingAidProcessor(sample_rate, blocksize, target_rms, agc_attack, agc_release, eq_gains_db, nr_strength, nr_floor, nr_smooth, nr_freq_smooth, use_agc, use_eq, use_volume, agc_min_gain, agc_max_gain)

        self.input_device = input_device
        self.output_device = output_device
        self.tone_test = bool(tone_test)
        self.tone_freq = float(tone_freq)
        self.tone_amp = float(tone_amp)
        self._tone_phase = 0.0

        # Determine I/O channel counts based on devices
        in_ch = 1
        out_ch = 2
        try:
            if input_device is not None:
                dev_in = sd.query_devices(input_device)
                in_ch = max(1, min(2, int(dev_in['max_input_channels'])))
            else:
                dev_in = sd.query_devices(sd.default.device[0])
                in_ch = max(1, min(2, int(dev_in['max_input_channels'])))
        except Exception:
            in_ch = 1
        dev_out = None
        try:
            if output_device is not None:
                dev_out = sd.query_devices(output_device)
                out_ch = max(1, min(2, int(dev_out['max_output_channels'])))
            else:
                dev_out = sd.query_devices(sd.default.device[1])
                out_ch = max(1, min(2, int(dev_out['max_output_channels'])))
        except Exception:
            out_ch = 2

        self.in_channels = in_ch
        self.out_channels = out_ch

        # Use a common channel count supported by both input and output
        common_channels = max(1, min(self.in_channels, self.out_channels))
        self.channels = common_channels

        # Set defaults proactively
        sd.default.samplerate = self.fs
        sd.default.dtype = 'float32'

        # Resolve a compatible samplerate using device defaults when possible
        try:
            rates = []
            if self.input_device is not None:
                rates.append(float(sd.query_devices(self.input_device)['default_samplerate']))
            if self.output_device is not None:
                rates.append(float(sd.query_devices(self.output_device)['default_samplerate']))
            if rates:
                self.fs = int(min(rates))
        except Exception:
            pass

        # Validate device/channel configuration and apply safe fallbacks
        try:
            sd.check_input_settings(device=self.input_device, channels=self.channels, samplerate=self.fs)
            sd.check_output_settings(device=self.output_device, channels=self.channels, samplerate=self.fs)
        except Exception:
            # Fall back to default devices and mono
            self.input_device = None
            self.output_device = None
            self.channels = 1

        self.stream = None
        self.input_stream = None
        self.output_stream = None
        self._out_buf = deque(maxlen=2)  # Small buffer to minimize delay
        prefer_split = False
        try:
            name_out = (dev_out.get('name') or '').lower() if dev_out else ''
            if ('bluetooth' in name_out) or ('boat' in name_out) or ('stone' in name_out):
                prefer_split = True
        except Exception:
            prefer_split = False

        if not prefer_split:
            try:
                self.stream = sd.Stream(
                    samplerate=self.fs,
                    blocksize=self.N,
                    dtype='float32',
                    channels=self.channels,
                    device=(self.input_device, self.output_device),
                    callback=self._callback,
                )
            except Exception:
                prefer_split = True

        if prefer_split:
            def _in_cb(indata, frames, time_info, status):
                if status:
                    pass
                if indata.ndim == 2 and indata.shape[1] > 1:
                    x_mono = np.mean(indata[:, :self.in_channels], axis=1)
                else:
                    x_mono = indata[:, 0]
                y_mono = self.proc.process_block(x_mono)
                self._out_buf.append(y_mono)

            def _out_cb(outdata, frames, time_info, status):
                if status:
                    pass
                if self.tone_test:
                    t = (np.arange(frames, dtype=np.float32) + 0.0)
                    inc = (2.0 * math.pi * self.tone_freq) / float(self.fs)
                    phase0 = self._tone_phase
                    y_mono = self.tone_amp * np.sin(phase0 + inc * t).astype(np.float32)
                    self._tone_phase = (phase0 + inc * frames) % (2.0 * math.pi)
                else:
                    if self._out_buf:
                        y_mono = self._out_buf.popleft()
                        if y_mono.shape[0] != frames:
                            y_mono = np.resize(y_mono, frames)
                    else:
                        y_mono = np.zeros(frames, dtype=np.float32)
                for ch in range(outdata.shape[1]):
                    outdata[:, ch] = y_mono

            self.input_stream = sd.InputStream(
                samplerate=self.fs,
                blocksize=self.N,
                dtype='float32',
                channels=self.in_channels,
                device=self.input_device,
                callback=_in_cb,
            )
            # Match output blocksize to input to prevent delay/echo
            out_bs = self.N
            self.output_stream = sd.OutputStream(
                samplerate=self.fs,
                blocksize=out_bs,
                dtype='float32',
                channels=self.out_channels,
                device=self.output_device,
                callback=_out_cb,
                latency='low',
            )

    def _callback(self, indata, outdata, frames, time_info, status):
        if status:
            # Dropouts or errors; keep processing
            pass

        if self.tone_test:
            t = (np.arange(frames, dtype=np.float32) + 0.0)
            inc = (2.0 * math.pi * self.tone_freq) / float(self.fs)
            phase0 = self._tone_phase
            y_mono = self.tone_amp * np.sin(phase0 + inc * t).astype(np.float32)
            self._tone_phase = (phase0 + inc * frames) % (2.0 * math.pi)
        else:
            if indata.ndim == 2 and indata.shape[1] > 1:
                x_mono = np.mean(indata[:, :self.in_channels], axis=1)
            else:
                x_mono = indata[:, 0]
            y_mono = self.proc.process_block(x_mono)

        # Replicate to all output channels used by the stream
        for ch in range(outdata.shape[1]):
            outdata[:, ch] = y_mono

    def run(self):
        print(f"Starting real-time hearing aid @ {self.fs} Hz, blocksize={self.N}")
        print(f"Input device: {self.input_device} | Output device: {self.output_device}")
        print(f"Channels: in={self.in_channels} out={self.out_channels}")
        if self.stream is not None:
            with self.stream:
                print("Running... Press Ctrl+C to stop.")
                try:
                    while True:
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    print("\nStopped.")
        else:
            # Run split streams
            with self.input_stream, self.output_stream:
                print("Running (split streams)... Press Ctrl+C to stop.")
                try:
                    while True:
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    print("\nStopped.")


def print_hostapis():
    try:
        hostapis = sd.query_hostapis()
        for idx, api in enumerate(hostapis):
            print(f"[{idx}] {api['name']}")
    except Exception as e:
        print(f"Failed querying host APIs: {e}", file=sys.stderr)

def find_output_device_by_name(substr: str) -> Optional[int]:
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    s = substr.strip().lower()
    best = None
    best_score = -1e9
    for idx, dev in enumerate(devices):
        if dev.get('max_output_channels', 0) > 0:
            name = (dev.get('name') or '').lower()
            if s in name:
                score = 0
                if 'hands-free' in name or 'hf audio' in name:
                    score -= 100
                if 'stereo' in name:
                    score += 30
                if 'bluetooth' in name:
                    score += 20
                score += len(name)
                if score > best_score:
                    best_score = score
                    best = idx
    return best


# ------------------------------ Web Server --------------------------------
def create_web_server(web_dir: str = 'web'):
    """Create Flask web server for dashboard."""
    if not FLASK_AVAILABLE:
        return None
    
    import os
    web_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), web_dir) if '__file__' in globals() else web_dir
    
    app = Flask(__name__, static_folder=web_path, static_url_path='')
    CORS(app)
    
    @app.route('/')
    def index():
        return send_from_directory(web_path, 'index.html')
    
    @app.route('/<path:filename>')
    def serve_static(filename):
        """Serve static files (CSS, JS, etc.)"""
        return send_from_directory(web_path, filename)
    
    @app.route('/api/metrics')
    def get_metrics():
        with metrics_lock:
            return jsonify(metrics)
    
    return app


# --------------------------------- CLI / Main --------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Intelligent Hearing Aid (Real-Time)")
    p.add_argument('--list-devices', action='store_true', help='Print available devices and exit')
    p.add_argument('--list-hostapis', action='store_true', help='Print available host APIs and exit')
    p.add_argument('--input-device', type=int, default=None, help='Input device index')
    p.add_argument('--output-device', type=int, default=None, help='Output device index')
    p.add_argument('--output-name', type=str, default=None, help='Output device name substring')
    p.add_argument('--use-default-output', action='store_true', help='Use system default output device')
    p.add_argument('--hostapi-index', type=int, default=None, help='Optional host API index')

    p.add_argument('--samplerate', type=int, default=DEFAULT_SAMPLE_RATE, help='Sample rate in Hz')
    p.add_argument('--blocksize', type=int, default=DEFAULT_BLOCKSIZE, help='Frames per block')
    p.add_argument('--target-rms', type=float, default=DEFAULT_TARGET_RMS, help='AGC target RMS')
    p.add_argument('--agc-attack', type=float, default=DEFAULT_AGC_ATTACK, help='AGC attack time (s)')
    p.add_argument('--agc-release', type=float, default=DEFAULT_AGC_RELEASE, help='AGC release time (s)')

    p.add_argument('--low-gain', type=float, default=DEFAULT_LOW_GAIN_DB, help='Low shelf gain (dB)')
    p.add_argument('--midlow-gain', type=float, default=DEFAULT_MIDLOW_GAIN_DB, help='Mid-low peaking gain (dB)')
    p.add_argument('--midhigh-gain', type=float, default=DEFAULT_MIDHIGH_GAIN_DB, help='Mid-high peaking gain (dB)')
    p.add_argument('--high-gain', type=float, default=DEFAULT_HIGH_GAIN_DB, help='High shelf gain (dB)')
    p.add_argument('--tone-test', action='store_true', help='Generate test tone to output')
    p.add_argument('--tone-freq', type=float, default=440.0, help='Test tone frequency (Hz)')
    p.add_argument('--tone-amp', type=float, default=0.2, help='Test tone amplitude (0..1)')
    p.add_argument('--nr-strength', type=float, default=0.2, help='Noise reduction strength (0..1)')
    p.add_argument('--nr-floor', type=float, default=0.2, help='Residual noise floor fraction (0..1)')
    p.add_argument('--no-web', action='store_true', help='Disable web dashboard')
    p.add_argument('--web-port', type=int, default=5000, help='Web dashboard port')
    p.add_argument('--web-dir', type=str, default='web', help='Web dashboard directory')
    p.add_argument('--disable-nr', action='store_true', help='Disable noise reduction completely')
    p.add_argument('--disable-agc', action='store_true', help='Disable AGC')
    p.add_argument('--disable-eq', action='store_true', help='Disable EQ')
    p.add_argument('--disable-volume', action='store_true', help='Disable dynamic volume')
    p.add_argument('--profile', type=str, default=None, help='Quality preset: flat | soft-nr | speech')
    p.add_argument('--nr-smooth', type=float, default=0.6, help='Temporal smoothing (0..0.99)')
    p.add_argument('--nr-freq-smooth', action='store_true', help='Enable frequency smoothing')
    p.add_argument('--agc-min-gain', type=float, default=0.5, help='Minimum AGC gain')
    p.add_argument('--agc-max-gain', type=float, default=3.0, help='Maximum AGC gain')
    return p.parse_args()


def main():
    args = parse_args()
    if args.list_devices:
        print_devices()
        return
    if args.list_hostapis:
        print_hostapis()
        return

    # Device selection
    in_dev = args.input_device
    out_dev = args.output_device
    if in_dev is None or out_dev is None:
        auto_in, auto_out = auto_select_devices()
        in_dev = auto_in if in_dev is None else in_dev
        out_dev = auto_out if out_dev is None else out_dev

    if args.output_name:
        by_name = find_output_device_by_name(args.output_name)
        if by_name is not None:
            out_dev = by_name

    if args.use_default_output:
        out_dev = None

    eq_gains = (args.low_gain, args.midlow_gain, args.midhigh_gain, args.high_gain)

    # Start web server if enabled
    web_app = None
    web_thread = None
    if not args.no_web and FLASK_AVAILABLE:
        web_app = create_web_server(args.web_dir)
        if web_app:
            def run_server():
                try:
                    web_app.run(host='127.0.0.1', port=args.web_port, debug=False, use_reloader=False, threaded=True)
                except Exception as e:
                    print(f"Web server error: {e}", file=sys.stderr)
            web_thread = threading.Thread(target=run_server, daemon=True)
            web_thread.start()
            time.sleep(0.5)  # Give server time to start
            print(f"Web dashboard available at http://localhost:{args.web_port}")
            print(f"Make sure the 'web' directory exists with index.html, script.js, and styles.css")

    # Apply disable-nr flag
    if args.disable_nr:
        args.nr_strength = 0.0
    
    if args.profile:
        prof = (args.profile or '').strip().lower()
        if prof == 'flat':
            args.blocksize = 256
            args.disable_agc = True
            args.disable_eq = True
            args.disable_volume = True
            args.nr_strength = 0.0
            args.nr_floor = 0.25
            args.nr_smooth = 0.5
            args.nr_freq_smooth = False
        elif prof == 'soft-nr':
            args.blocksize = 512
            args.disable_agc = False
            args.disable_eq = False
            args.disable_volume = False
            args.nr_strength = 0.5
            args.nr_floor = 0.12
            args.agc_attack = 0.05
            args.agc_release = 0.5
            args.nr_smooth = 0.7
            args.nr_freq_smooth = True
        elif prof == 'speech':
            args.blocksize = 512
            args.disable_agc = False
            args.disable_eq = False
            args.disable_volume = False
            args.nr_strength = 0.6
            args.nr_floor = 0.1
            args.agc_attack = 0.03
            args.agc_release = 0.35
            args.nr_smooth = 0.75
            args.nr_freq_smooth = True
    
    try:
        if args.hostapi_index is not None:
            sd.default.hostapi = args.hostapi_index
    except Exception:
        pass

    engine = RealTimeHearingAid(
        sample_rate=args.samplerate,
        blocksize=args.blocksize,
        target_rms=args.target_rms,
        agc_attack=args.agc_attack,
        agc_release=args.agc_release,
        eq_gains_db=eq_gains,
        input_device=in_dev,
        output_device=out_dev,
        tone_test=args.tone_test,
        tone_freq=args.tone_freq,
        tone_amp=args.tone_amp,
        nr_strength=args.nr_strength,
        nr_floor=args.nr_floor,
        nr_smooth=args.nr_smooth,
        nr_freq_smooth=args.nr_freq_smooth,
        use_agc=(not args.disable_agc),
        use_eq=(not args.disable_eq),
        use_volume=(not args.disable_volume),
        agc_min_gain=args.agc_min_gain,
        agc_max_gain=args.agc_max_gain,
    )
    engine.run()


if __name__ == '__main__':
    main()
