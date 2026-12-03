"""High-level AudioSR inference: any length, any channel count, any sample rate in -> 48 kHz out."""

from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch

from . import audio as A
from .models.diffusion import AudioSRModel, NUM_TIMESTEPS, WeightSet

log = logging.getLogger(__name__)

Precision = Literal["fp32", "fp16", "bf16"]
_DTYPES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


@dataclass(frozen=True)
class SRConfig:
    steps: int = 50
    guidance_scale: float = 3.5
    eta: float = 1.0
    seed: int | None = 42
    chunk_seconds: float = 10.24
    overlap_seconds: float = 1.0
    batch_size: int = 2
    cutoff_hz: float | None = None  # None -> detect from the input
    filter_type: str | None = None  # None -> picked from FILTER_TYPES by the seed
    link_channels: bool = True  # same diffusion noise for every channel of a chunk
    precision: Precision = "fp32"

    def validate(self) -> None:
        if not isinstance(self.steps, int) or not 1 <= self.steps <= NUM_TIMESTEPS:
            raise ValueError(f"steps must be an integer in [1, {NUM_TIMESTEPS}]")
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if self.chunk_seconds < A.SEGMENT_SECONDS:
            raise ValueError(f"chunk_seconds must be >= {A.SEGMENT_SECONDS}")
        if not 0 <= self.overlap_seconds < self.chunk_seconds / 2:
            raise ValueError("overlap_seconds must be in [0, chunk_seconds / 2)")
        if self.filter_type is not None and self.filter_type not in A.FILTER_TYPES:
            raise ValueError(f"filter_type must be one of {A.FILTER_TYPES}")
        if self.precision not in _DTYPES:
            raise ValueError(f"precision must be one of {list(_DTYPES)}")


def pick_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    import shutil

    if shutil.which("nvidia-smi"):
        log.warning(
            "An NVIDIA GPU is present but PyTorch %s cannot use it (%s). Running on CPU will be VERY slow. "
            "Install the CUDA build: pip install torch --index-url https://download.pytorch.org/whl/cu126",
            torch.__version__, "CPU-only build" if torch.version.cuda is None else "CUDA unavailable")
    return torch.device("cpu")


# ------------------------------------------------------------------ planning


@dataclass(frozen=True)
class _Chunk:
    start: int
    length: int  # samples of real audio inside the (padded) model window


def plan_chunks(n: int, window: int, overlap: int) -> list[_Chunk]:
    """Cover ``n`` samples with windows of ``window`` samples overlapping by at least ``overlap``.

    Windows are spaced evenly from 0 to ``n - window`` so none needs zero
    padding (the model always sees real audio) and every seam gets the same,
    possibly larger than requested, overlap.
    """
    if n <= window:
        return [_Chunk(0, n)]
    count = 1 + math.ceil((n - window) / (window - overlap))
    starts = np.round(np.linspace(0, n - window, count)).astype(int)
    return [_Chunk(int(s), window) for s in starts]


def overlap_add_weights(chunks: list[_Chunk], n: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Per-chunk raised-cosine tapers over each seam, plus their sum for normalisation."""
    weights = [np.ones(c.length, dtype=np.float32) for c in chunks]
    for k in range(len(chunks) - 1):
        a, b = chunks[k], chunks[k + 1]
        ov = min(a.start + a.length - b.start, a.length // 2)
        if ov <= 0:
            continue
        t = (np.arange(ov, dtype=np.float32) + 0.5) / ov
        fade_in = np.sin(0.5 * np.pi * t) ** 2
        weights[k][-ov:] *= 1.0 - fade_in
        weights[k + 1][:ov] *= fade_in
    total = np.zeros(n, dtype=np.float32)
    for c, w in zip(chunks, weights):
        total[c.start:c.start + c.length] += w
    return weights, np.maximum(total, 1e-6)


class _GroupNoise:
    """Reproducible Gaussian noise where items sharing a group id get identical noise.

    Each group owns its own generator, so results do not depend on batch size
    or on which other chunks share the batch.
    """

    def __init__(self, groups: list[int], seed: int, device: torch.device, shape: tuple[int, ...]):
        uniq = sorted(set(groups))
        self.index = torch.tensor([uniq.index(g) for g in groups], device=device)
        gen_device = device if device.type == "cuda" else torch.device("cpu")
        self.gens = [torch.Generator(gen_device).manual_seed(seed * 1_000_003 + g) for g in uniq]
        self.shape, self.device, self.gen_device = shape, device, gen_device

    def __call__(self) -> torch.Tensor:
        noise = torch.stack([torch.randn(self.shape, generator=g, device=self.gen_device) for g in self.gens])
        return noise.to(self.device)[self.index]


# ------------------------------------------------------------------ pipeline


class AudioSR:
    """Versatile audio super-resolution to 48 kHz.

    >>> sr = AudioSR("basic")
    >>> out = sr.enhance(audio, sample_rate)        # [channels, samples] @ 48 kHz
    >>> sr.enhance_file("in.mp3", "out.wav")
    """

    def __init__(self, model: str = "basic", device: str = "auto", weights: WeightSet = "raw",
                 config: SRConfig | None = None):
        self.device = pick_device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.config = config or SRConfig()
        self.config.validate()
        self.model = AudioSRModel.from_pretrained(model, device=self.device, weights=weights)
        self.mel = A.MelExtractor().to(self.device)
        self.merger = A.BandMerger().to(self.device)
        log.info("AudioSR ready on %s", self.device)

    # ------------------------------------------------------------- public

    def enhance_file(self, src: str | Path, dst: str | Path, subtype: str | None = None, **overrides) -> np.ndarray:
        audio, sr = A.load_audio(src)
        out = self.enhance(audio, sr, **overrides)
        A.save_audio(dst, out, A.SAMPLE_RATE, subtype=subtype)
        return out

    @torch.no_grad()
    def enhance(self, audio: np.ndarray, sr: int, progress: Callable[[int, int], None] | None = None,
                **overrides) -> np.ndarray:
        """``audio [channels, samples]`` (or ``[samples]``) at ``sr`` -> ``[channels, samples]`` at 48 kHz."""
        cfg = replace(self.config, **overrides) if overrides else self.config
        cfg.validate()
        audio = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        x = A.resample(audio, sr, A.SAMPLE_RATE)
        n_ch, n = x.shape
        if n == 0:
            raise ValueError("empty audio")

        cutoff = cfg.cutoff_hz or A.detect_cutoff_hz(x)
        log.info("Input: %d ch, %.2f s @ %d Hz, bandwidth %.0f Hz", n_ch, n / A.SAMPLE_RATE, sr, cutoff)
        if cutoff >= 0.97 * A.SAMPLE_RATE / 2:
            log.warning("Input already has (almost) full 24 kHz bandwidth; returning it resampled only. "
                        "Pass cutoff_hz to force processing.")
            return x
        if cutoff < 1000:
            log.warning("Detected bandwidth %.0f Hz is too low to be meaningful (silence?); "
                        "returning input resampled only.", cutoff)
            return x

        seed = cfg.seed if cfg.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
        kind = cfg.filter_type or A.FILTER_TYPES[np.random.default_rng(seed).integers(len(A.FILTER_TYPES))]
        log.info("Conditioning low-pass: %s @ %.0f Hz, seed %d", kind, cutoff, seed)

        window = A.SEGMENT_SAMPLES * math.ceil(min(cfg.chunk_seconds * A.SAMPLE_RATE, n) / A.SEGMENT_SAMPLES)
        overlap = int(cfg.overlap_seconds * A.SAMPLE_RATE)
        chunks = plan_chunks(n, window, overlap)
        weights, weight_sum = overlap_add_weights(chunks, n)

        items = [(ci, ch) for ci in range(len(chunks)) for ch in range(n_ch)]
        per_batch = cfg.batch_size
        out = np.zeros_like(x)
        total_steps = math.ceil(len(items) / per_batch) * cfg.steps
        done = 0

        for b0 in range(0, len(items), per_batch):
            batch = items[b0:b0 + per_batch]
            segs, gains = [], []
            for ci, ch in batch:
                c = chunks[ci]
                seg = np.zeros(window, dtype=np.float32)
                seg[:c.length] = x[ch, c.start:c.start + c.length]
                seg[:c.length] -= seg[:c.length].mean()
                peak = float(np.abs(seg).max())
                gain = A.INPUT_PEAK / peak if peak > 1e-6 else 0.0
                segs.append(seg * gain)
                gains.append(gain)

            def _progress(step: int, total: int) -> None:
                if progress is not None:
                    progress(done + step, total_steps)

            groups = [ci if cfg.link_channels else ci * n_ch + ch for ci, ch in batch]
            gen_items = self._run_batch(np.stack(segs), cutoff, kind, cfg, seed, groups, _progress)
            done += cfg.steps

            for (ci, ch), wav, gain in zip(batch, gen_items, gains):
                c = chunks[ci]
                if gain == 0.0:  # digital silence: pass through
                    wav = np.zeros(c.length, dtype=np.float32)
                else:
                    wav = wav[:c.length] / gain
                out[ch, c.start:c.start + c.length] += wav * weights[ci]

        out /= weight_sum
        out, overs = A.peak_limit(out)
        if overs:
            log.info("Peak limiter engaged on %d samples (%.3f%% of the track)", overs, 100 * overs / n)
        return out

    # ------------------------------------------------------------ internal

    def _run_batch(self, segs: np.ndarray, cutoff: float, kind: str, cfg: SRConfig, seed: int,
                   groups: list[int], progress: Callable[[int, int], None]) -> np.ndarray:
        dev = self.device
        ref = torch.from_numpy(segs).to(dev)
        lowpass = torch.from_numpy(A.simulate_lowpass(segs, cutoff, kind)).to(dev)
        lp_mel, _ = self.mel(lowpass)  # [B, frames, 256]
        frames = lp_mel.shape[1]
        latent_shape = self.model.latent_shape(frames)

        cond_noise = _GroupNoise(groups, seed, dev, latent_shape)
        # Encode one item at a time: the VAE encoder runs at full mel resolution.
        noise = cond_noise()
        cond = torch.cat([self.model.encode_condition(lp_mel[i:i + 1], noise[i:i + 1]) for i in range(len(segs))])

        diffusion_noise = _GroupNoise(groups, seed + 1, dev, latent_shape)
        latents = self.model.sample(cond, steps=cfg.steps, guidance_scale=cfg.guidance_scale, eta=cfg.eta,
                                    randn=diffusion_noise, autocast_dtype=_DTYPES[cfg.precision],
                                    progress=progress)

        keep = A.mel_bins_below(cutoff)
        wavs = []
        for i in range(len(segs)):
            mel = self.model.decode_mel(latents[i:i + 1])
            mel[..., :keep] = lp_mel[i:i + 1, :, :keep]  # trust the input below the cutoff
            wav = self.model.vocode(mel)[..., :ref.shape[-1]]
            wavs.append(self.merger(wav, ref[i:i + 1], cutoff))
        result = torch.cat(wavs).float().cpu().numpy()
        del cond, latents, lowpass, lp_mel
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        return result
