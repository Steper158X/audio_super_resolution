"""Signal processing used by AudioSR: I/O, resampling, mel features, cutoff
detection, low-pass conditioning and spectral merging.

All feature parameters match the ones the released checkpoints were trained
with (48 kHz, n_fft 2048, hop 480, 256 slaney mel bins from 20 Hz to 24 kHz).
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal

log = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
N_FFT = 2048
HOP_LENGTH = 480
WIN_LENGTH = 2048
N_MELS = 256
MEL_FMIN = 20.0
MEL_FMAX = 24_000.0
FRAMES_PER_SECOND = SAMPLE_RATE // HOP_LENGTH  # 100
# Model inputs must be a multiple of this many seconds (latent T divisible by 8 * 2^3).
SEGMENT_SECONDS = 5.12
SEGMENT_SAMPLES = int(SEGMENT_SECONDS * SAMPLE_RATE)
# Log-mel value the model uses for "silence"; also the unconditional embedding offset.
LOG_MEL_FLOOR = math.log(1e-5)
INPUT_PEAK = 0.5  # the model was trained on clips peak-normalised to 0.5


# --------------------------------------------------------------------------- I/O


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 ``[channels, samples]``.

    Uses libsndfile (WAV/FLAC/MP3/OGG/AIFF...); other containers (M4A/AAC/MP4/WEBM/...)
    are decoded through ``ffmpeg`` when it is on PATH.
    """
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as err:
        data, sr = _load_with_ffmpeg(Path(path), err)
    if data.shape[0] == 0:
        raise ValueError(f"{path}: file contains no audio samples")
    return np.ascontiguousarray(data.T), int(sr)


def _load_with_ffmpeg(path: Path, original_error: Exception) -> tuple[np.ndarray, int]:
    import shutil
    import subprocess
    import tempfile

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError(f"cannot decode {path.name} ({original_error}); install ffmpeg or convert it to WAV/FLAC/MP3"
                         ) from original_error
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "decoded.wav"
        proc = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-c:a", "pcm_f32le",
                               str(wav)], capture_output=True, text=True)
        if proc.returncode != 0 or not wav.exists():
            raise ValueError(f"cannot decode {path.name}: {proc.stderr.strip() or original_error}")
        data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return data, sr


def save_audio(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE, subtype: str | None = None) -> None:
    """Save ``[channels, samples]`` float audio. Defaults to 24-bit PCM for WAV/FLAC."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if subtype is None and path.suffix.lower() in {".wav", ".flac"}:
        subtype = "PCM_24"
    sf.write(str(path), np.ascontiguousarray(audio.T), sr, subtype=subtype)


def resample(audio: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    """Polyphase resampling along the last axis."""
    if sr_in == sr_out:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(sr_in, sr_out)
    out = signal.resample_poly(audio, sr_out // g, sr_in // g, axis=-1)
    return out.astype(np.float32, copy=False)


# ------------------------------------------------------------------ mel features


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    """Slaney mel scale (librosa ``htk=False``)."""
    f = np.asanyarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asanyarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


def mel_band_edges(n_mels: int = N_MELS, fmin: float = MEL_FMIN, fmax: float = MEL_FMAX) -> np.ndarray:
    """``n_mels + 2`` frequencies (Hz): band ``i`` spans ``edges[i]..edges[i + 2]``."""
    return _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))


@lru_cache(maxsize=None)
def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = MEL_FMIN, fmax: float = MEL_FMAX) -> np.ndarray:
    """Slaney-normalised triangular mel filterbank, identical to ``librosa.filters.mel``."""
    fft_freqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    edges = mel_band_edges(n_mels, fmin, fmax)
    fdiff = np.diff(edges)
    ramps = edges[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights.astype(np.float32)


class MelExtractor(torch.nn.Module):
    """Log-mel + linear magnitude spectrogram exactly as used during training."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mel_basis", torch.from_numpy(mel_filterbank()), persistent=False)
        self.register_buffer("window", torch.hann_window(WIN_LENGTH), persistent=False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``wav [B, T]`` -> ``(log_mel [B, frames, 256], magnitude [B, frames, 1024])``.

        ``frames = T / 480`` for T a multiple of 480 (the reflect padding makes
        the frame count independent of the window size).
        """
        pad = (N_FFT - HOP_LENGTH) // 2
        x = F.pad(wav.float().unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(x, N_FFT, HOP_LENGTH, WIN_LENGTH, window=self.window,
                          center=False, normalized=False, onesided=True, return_complex=True)
        mag = spec.abs()  # [B, 1025, frames]
        log_mel = torch.log(torch.clamp(self.mel_basis @ mag, min=1e-5))
        # The original pipeline drops the Nyquist bin so the spectrogram width is even.
        return log_mel.transpose(1, 2), mag[:, :-1].transpose(1, 2)


# ------------------------------------------------------------- cutoff detection


def stft_magnitude(audio: np.ndarray, sr: int, hop: int, *, boundary: str | None) -> np.ndarray:
    """Mean STFT magnitude across channels as [frequency, frame]."""
    channels = np.atleast_2d(np.asarray(audio, dtype=np.float32))
    if channels.ndim != 2 or not channels.size:
        raise ValueError("expected non-empty audio shaped [channels, samples]")
    window = min(N_FFT, channels.shape[-1])
    magnitude = None
    for channel in channels:
        _, _, z = signal.stft(channel, fs=sr, nperseg=window, noverlap=max(0, window - hop),
                              nfft=N_FFT, boundary=boundary, padded=boundary is not None)
        if magnitude is None:
            magnitude = np.abs(z)
        else:
            magnitude += np.abs(z)
    magnitude /= len(channels)
    return magnitude


def detect_cutoff_hz(audio: np.ndarray, sr: int = SAMPLE_RATE, energy_percentile: float = 0.985) -> float:
    """Estimate the effective bandwidth of ``audio`` (any shape ``[..., T]``).

    Returns the highest frequency below which ``energy_percentile`` of the
    spectral magnitude lies -- the same statistic the original implementation
    used per clip, but computed over the whole track so every chunk and channel
    is conditioned consistently.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size:
        raise ValueError("empty audio")
    if np.max(np.abs(audio)) < 1e-6:
        return sr / 2
    magnitude = stft_magnitude(audio.reshape(-1, audio.shape[-1]), sr, HOP_LENGTH, boundary=None)
    energy = np.cumsum(magnitude.sum(axis=1)[:-1])  # drop Nyquist like the training features
    below = int(np.count_nonzero(energy < energy[-1] * energy_percentile)) - 1
    if below < 1:
        return sr / 2
    cutoff = below / len(energy) * (sr / 2)
    return float(cutoff)


# ------------------------------------------------------- low-pass conditioning

FILTER_TYPES = ("butter", "cheby1", "ellip", "bessel")


def _design_lowpass(kind: str, order: int, wn: float) -> np.ndarray:
    if kind == "butter":
        return signal.butter(order, wn, btype="low", output="sos")
    if kind == "cheby1":
        return signal.cheby1(order, 0.1, wn, btype="low", output="sos")
    if kind == "ellip":
        return signal.ellip(order, 0.1, 60, wn, btype="low", output="sos")
    if kind == "bessel":
        return signal.bessel(order, wn, btype="low", output="sos")
    raise ValueError(f"unknown filter type {kind!r}")


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    if y.shape[-1] >= n:
        return y[..., :n]
    return np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])])


def simulate_lowpass(audio: np.ndarray, cutoff_hz: float, kind: str = "butter", order: int = 8,
                     sr: int = SAMPLE_RATE) -> np.ndarray:
    """Re-create the low-pass pattern the model was trained on.

    Zero-phase IIR -> brick-wall (resample down/up) -> zero-phase IIR, the
    same chain used to synthesise training pairs. This also "cleans up" odd
    cutoff patterns such as MP3 spectral holes before conditioning.
    """
    wn = cutoff_hz / (sr / 2)
    if wn >= 0.99:  # already full band: nothing to simulate
        return audio.astype(np.float32, copy=True)
    n = audio.shape[-1]
    sos = _design_lowpass(kind, order, wn)
    y = signal.sosfiltfilt(sos, audio, axis=-1)
    sr_down = int(wn * sr)
    g = math.gcd(sr_down, sr)
    y = signal.resample_poly(y, sr_down // g, sr // g, axis=-1)
    y = _fit_length(signal.resample_poly(y, sr // g, sr_down // g, axis=-1), n)
    y = signal.sosfiltfilt(sos, y, axis=-1)
    return y.astype(np.float32, copy=False)


def mel_bins_below(cutoff_hz: float) -> int:
    """Number of mel bands that lie entirely below ``cutoff_hz``."""
    edges = mel_band_edges()
    return int(np.count_nonzero(edges[2:] <= cutoff_hz))


# ------------------------------------------------------------------ limiting


def peak_limit(audio: np.ndarray, ceiling: float = 0.989, window_ms: float = 5.0,
               sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Transparent lookahead peak limiter (channel-linked).

    Gain = moving-average( min-filter( ceiling / |x| ) ). Because both filters
    use the same centred window, the smoothed gain never exceeds the gain
    required at any peak, so the output is guaranteed <= ``ceiling`` while only
    the few milliseconds around overs are attenuated (unlike global scaling,
    which would lower the loudness of the whole track).

    Returns the limited audio and the number of samples that needed limiting.
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    level = np.abs(audio).max(axis=0)
    overs = int(np.count_nonzero(level > ceiling))
    if overs == 0:
        return audio, 0
    w = max(3, int(sr * window_ms / 1000) | 1)
    gain = np.minimum(1.0, ceiling / np.maximum(level, 1e-12))
    gain = uniform_filter1d(minimum_filter1d(gain, w, mode="nearest"), w, mode="nearest")
    out = audio * gain[None].astype(audio.dtype)
    # Guard against float round-off in the smoothing.
    return np.clip(out, -ceiling, ceiling), overs


# -------------------------------------------------------------- band merging


class BandMerger(torch.nn.Module):
    """Keep the original audio below the cutoff and the generated audio above it.

    Improvements over the original post-processing:
    * the *unfiltered* input is used for the low band, so it passes through bit-exact
      (up to STFT round-off) instead of carrying the simulated filter's ripple;
    * a raised-cosine crossfade over a few bins replaces the hard bin switch;
    * the *generated* high band is level-matched to the input at the boundary,
      rather than rescaling the original low band.
    """

    def __init__(self, n_fft: int = 2048, hop: int = 512, fade_bins: int = 8, guard_bins: int = 2):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.fade_bins, self.guard_bins = fade_bins, guard_bins
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(x, self.n_fft, self.hop, window=self.window, center=True, return_complex=True)

    @torch.no_grad()
    def forward(self, generated: torch.Tensor, reference: torch.Tensor, cutoff_hz: float,
                max_gain_db: float = 2.0) -> torch.Tensor:
        """``generated, reference: [B, T]`` at 48 kHz -> merged ``[B, T]``."""
        n = generated.shape[-1]
        n_bins = self.n_fft // 2 + 1
        bin_hz = SAMPLE_RATE / self.n_fft
        end = int(cutoff_hz / bin_hz) - self.guard_bins
        if end <= self.fade_bins or end >= n_bins - 1:
            return reference.clone() if end >= n_bins - 1 else generated
        start = end - self.fade_bins

        g = self._stft(generated.float())
        r = self._stft(reference.float())

        # Level-match the generated spectrum to the reference just below the cutoff.
        band = slice(max(start - self.fade_bins, 1), end)
        ratio = r[:, band].abs().sum(dim=(1, 2)) / g[:, band].abs().sum(dim=(1, 2)).clamp_min(1e-8)
        lim = 10 ** (max_gain_db / 20)
        ratio = ratio.clamp(1 / lim, lim).view(-1, 1, 1)

        w = torch.zeros(n_bins, device=g.device)
        w[:start] = 1.0
        t = torch.linspace(0, 1, self.fade_bins + 2, device=g.device)[1:-1]
        w[start:end] = 0.5 * (1 + torch.cos(math.pi * t))
        w = w.view(1, -1, 1)
        merged = w * r + (1 - w) * g * ratio
        return torch.istft(merged, self.n_fft, self.hop, window=self.window, center=True, length=n)
