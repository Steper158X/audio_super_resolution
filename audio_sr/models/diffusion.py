"""AudioSR latent diffusion model: weights, noise schedule and DDIM sampler."""

from __future__ import annotations

import logging
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
import torch.nn as nn

from .unet import UNetModel
from .vae import AutoencoderKL
from .vocoder import HiFiGAN

log = logging.getLogger(__name__)

CHECKPOINTS = {
    "basic": "haoheliu/audiosr_basic",
    "speech": "haoheliu/audiosr_speech",
}
NUM_TIMESTEPS = 1000
# Value of an all-silent latent the model was trained to treat as "no conditioning".
UNCONDITIONAL_VALUE = -11.4981

NoiseFn = Callable[[], torch.Tensor]
WeightSet = Literal["raw", "ema"]


def cosine_alphas_cumprod(n: int = NUM_TIMESTEPS, s: float = 8e-3) -> torch.Tensor:
    """Cumulative alphas of the (unclipped) cosine schedule used in training."""
    t = torch.arange(n + 1, dtype=torch.float64) / n + s
    f = torch.cos(t / (1 + s) * math.pi / 2) ** 2
    f = f / f[0]
    betas = 1 - f[1:] / f[:-1]
    return torch.cumprod(1 - betas, dim=0).float()


def resolve_checkpoint(name_or_path: str) -> Path:
    path = Path(name_or_path)
    if path.is_file():
        return path
    if name_or_path not in CHECKPOINTS:
        raise ValueError(f"unknown model {name_or_path!r}; choose {list(CHECKPOINTS)} or pass a .bin/.pt file")
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(CHECKPOINTS[name_or_path], "pytorch_model.bin")
    if isinstance(cached, str):  # already downloaded: no network round-trip, works offline
        return Path(cached)
    log.info("Downloading %s (~6 GB, first run only)", CHECKPOINTS[name_or_path])
    return Path(hf_hub_download(CHECKPOINTS[name_or_path], "pytorch_model.bin"))


def _remap_state_dict(sd: dict[str, torch.Tensor], weights: WeightSet) -> dict[str, torch.Tensor]:
    """Pick the tensors the inference model needs out of the training checkpoint."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("model.diffusion_model."):
            out["unet." + k[len("model.diffusion_model."):]] = v
        elif k.startswith("first_stage_model.vocoder."):
            out["vocoder." + k[len("first_stage_model.vocoder."):]] = v
        elif k.startswith("first_stage_model."):
            out["vae." + k[len("first_stage_model."):]] = v
    out["scale_factor"] = sd["scale_factor"].reshape(())
    if weights == "ema":
        # EMA params are stored flattened: "model_ema.diffusion_model" + key without dots.
        for k in [k for k in out if k.startswith("unet.")]:
            ema_key = "model_ema.diffusion_model" + k[len("unet."):].replace(".", "")
            out[k] = sd[ema_key]
    return out


class AudioSRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = UNetModel()
        self.vae = AutoencoderKL()
        self.vocoder = HiFiGAN()
        self.register_buffer("scale_factor", torch.tensor(1.0))
        self.register_buffer("alphas_cumprod", cosine_alphas_cumprod(), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.scale_factor.device

    @classmethod
    def from_pretrained(cls, name_or_path: str = "basic", device: str | torch.device = "cpu",
                        weights: WeightSet = "raw") -> "AudioSRModel":
        ckpt = resolve_checkpoint(name_or_path)
        log.info("Loading checkpoint %s (%s weights)", ckpt, weights)
        raw = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        sd = _remap_state_dict(raw.get("state_dict", raw), weights)
        model = cls()
        model.load_state_dict(sd, strict=True)
        del raw, sd
        return model.eval().requires_grad_(False).to(device)

    # ------------------------------------------------------------- stages

    def encode_condition(self, lowpass_mel: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """``[B, T, 256]`` log-mel of the low-passed input -> conditioning latent."""
        return self.vae.encode(lowpass_mel.unsqueeze(1), noise=noise)

    def latent_shape(self, frames: int) -> tuple[int, int, int]:
        f = self.vae.cfg.downsample_factor
        return self.vae.cfg.embed_dim, frames // f, 256 // f

    def decode_mel(self, latent: torch.Tensor) -> torch.Tensor:
        """Latent -> log-mel ``[B, T, 256]``."""
        return self.vae.decode(latent / self.scale_factor).squeeze(1)

    def vocode(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Log-mel ``[B, T, 256]`` -> waveform ``[B, T * 480]``."""
        return self.vocoder(log_mel.transpose(1, 2))

    # ------------------------------------------------------------ sampling

    def ddim_schedule(self, steps: int, eta: float) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 1 <= steps <= NUM_TIMESTEPS:
            raise ValueError(f"steps must be in [1, {NUM_TIMESTEPS}]")
        ts = np.arange(steps) * NUM_TIMESTEPS // steps
        if steps < NUM_TIMESTEPS:
            ts += 1  # preserve the existing schedule when steps divides NUM_TIMESTEPS
        ac = self.alphas_cumprod.cpu().double()
        a = ac[ts]
        a_prev = torch.cat([ac[:1], ac[ts[:-1]]])
        sigma = eta * torch.sqrt((1 - a_prev) / (1 - a) * (1 - a / a_prev))
        return ts, a.float(), a_prev.float(), sigma.float()

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        steps: int = 50,
        guidance_scale: float = 3.5,
        eta: float = 1.0,
        randn: NoiseFn | None = None,
        autocast_dtype: torch.dtype | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        """DDIM (v-prediction) with classifier-free guidance.

        Conditional and unconditional branches are evaluated in a single UNet
        call (batch concatenation), halving kernel launches vs. the original.
        """
        randn = randn or (lambda: torch.randn_like(cond))
        ts, a, a_prev, sigma = self.ddim_schedule(steps, eta)
        cond_scaled = cond * self.scale_factor
        use_cfg = guidance_scale != 1.0
        if use_cfg:
            uncond_scaled = torch.full_like(cond, UNCONDITIONAL_VALUE) * self.scale_factor
            cond_in = torch.cat([cond_scaled, uncond_scaled])
        else:
            cond_in = cond_scaled
        amp = (torch.autocast(self.device.type, dtype=autocast_dtype)
               if autocast_dtype is not None else nullcontext())

        x = randn()
        b = x.shape[0]
        n = len(ts)
        for step, i in enumerate(reversed(range(n))):
            t = torch.full((b * (2 if use_cfg else 1),), int(ts[i]), device=x.device, dtype=torch.long)
            x_in = torch.cat([x, x]) if use_cfg else x
            with amp:
                v = self.unet(torch.cat([x_in, cond_in], dim=1), t).float()
            if use_cfg:
                v_c, v_u = v.chunk(2)
                v = v_u + guidance_scale * (v_c - v_u)
            sa, s1a = a[i].sqrt().item(), (1 - a[i]).sqrt().item()
            eps = sa * v + s1a * x
            x0 = sa * x - s1a * v
            x = a_prev[i].sqrt().item() * x0 + (1 - a_prev[i] - sigma[i] ** 2).clamp_min(0).sqrt().item() * eps
            if sigma[i] > 0:
                x = x + sigma[i].item() * randn()
            if progress is not None:
                progress(step + 1, n)
        return x
