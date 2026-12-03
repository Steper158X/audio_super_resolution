"""Fast tests that need no checkpoint download."""

import numpy as np
import pytest
import torch

from audio_sr import audio as A
from audio_sr.models.diffusion import AudioSRModel, cosine_alphas_cumprod
from audio_sr.pipeline import SRConfig, _GroupNoise, overlap_add_weights, plan_chunks


def test_mel_filterbank_matches_librosa():
    librosa = pytest.importorskip("librosa")
    ref = librosa.filters.mel(sr=48000, n_fft=2048, n_mels=256, fmin=20, fmax=24000)
    np.testing.assert_allclose(A.mel_filterbank(), ref, atol=1e-6)


def test_mel_extractor_shapes():
    wav = torch.randn(2, A.SEGMENT_SAMPLES) * 0.1
    log_mel, mag = A.MelExtractor()(wav)
    frames = A.SEGMENT_SAMPLES // A.HOP_LENGTH
    assert log_mel.shape == (2, frames, 256)
    assert mag.shape == (2, frames, 1024)
    assert log_mel.min() >= A.LOG_MEL_FLOOR - 1e-4


@pytest.mark.parametrize("cutoff", [4000, 8000, 16000])
def test_cutoff_detection_tracks_lowpass(cutoff):
    rng = np.random.default_rng(0)
    x = A.simulate_lowpass(rng.standard_normal(48000 * 4).astype(np.float32), cutoff)
    est = A.detect_cutoff_hz(x)
    assert 0.85 * cutoff < est <= cutoff


def test_cutoff_detection_full_band_and_silence():
    rng = np.random.default_rng(0)
    assert A.detect_cutoff_hz(rng.standard_normal(48000).astype(np.float32)) > 23000
    assert A.detect_cutoff_hz(np.zeros(48000, np.float32)) == 24000


def test_resample_roundtrip_length():
    x = np.random.default_rng(0).standard_normal((2, 16000)).astype(np.float32)
    assert A.resample(x, 16000).shape == (2, 48000)
    assert A.resample(x, 48000) is not None


@pytest.mark.parametrize("n", [1000, 491520, 491521, 700000, 48000 * 31, 48000 * 95])
def test_chunks_cover_signal_and_weights_sum_to_one(n):
    window, overlap = 491520, 48000
    chunks = plan_chunks(n, window, overlap)
    assert chunks[0].start == 0
    assert chunks[-1].start + chunks[-1].length == n
    for a, b in zip(chunks, chunks[1:]):
        assert a.start + a.length - b.start >= overlap  # requested overlap is honoured
    weights, total = overlap_add_weights(chunks, n)
    acc = np.zeros(n)
    for c, w in zip(chunks, weights):
        acc[c.start:c.start + c.length] += w
    np.testing.assert_allclose(acc / total, 1.0, atol=1e-6)


def test_overlap_add_reconstructs_identity():
    n, window, overlap = 1_300_000, 491520, 48000
    x = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    chunks = plan_chunks(n, window, overlap)
    weights, total = overlap_add_weights(chunks, n)
    y = np.zeros(n, np.float32)
    for c, w in zip(chunks, weights):
        y[c.start:c.start + c.length] += x[c.start:c.start + c.length] * w
    np.testing.assert_allclose(y / total, x, atol=1e-5)


def test_band_merger_keeps_low_band_exactly():
    rng = np.random.default_rng(2)
    ref = torch.from_numpy(A.simulate_lowpass(rng.standard_normal(96000).astype(np.float32), 8000))[None]
    gen = torch.randn(1, 96000) * 0.1
    out = A.BandMerger()(gen, ref, 8000.0)
    lo = A.simulate_lowpass(out[0].numpy(), 6000)
    want = A.simulate_lowpass(ref[0].numpy(), 6000)
    np.testing.assert_allclose(lo[2000:-2000], want[2000:-2000], atol=2e-3)  # skip filtfilt edges
    assert out.shape == ref.shape


def test_peak_limiter():
    x = np.zeros((2, 48000), np.float32)
    x[:, 1000] = 1.8
    x[0, 20000:20100] = 0.5
    y, overs = A.peak_limit(x)
    assert overs == 1
    assert np.abs(y).max() <= 0.989 + 1e-6
    np.testing.assert_array_equal(y[0, 20000:20100], x[0, 20000:20100])  # untouched away from the peak
    same, overs = A.peak_limit(x * 0.1)
    assert overs == 0 and same is not None


def test_group_noise_links_and_is_batch_independent():
    dev = torch.device("cpu")
    a = _GroupNoise([0, 0, 1, 1], seed=3, device=dev, shape=(2, 4))()
    assert torch.equal(a[0], a[1]) and not torch.equal(a[0], a[2])
    b = _GroupNoise([1, 1], seed=3, device=dev, shape=(2, 4))()
    assert torch.equal(a[2], b[0])  # chunk 1 gets the same noise whatever else is in the batch


def test_schedule_matches_training():
    ac = cosine_alphas_cumprod()
    assert ac.shape == (1000,) and torch.all(ac[1:] <= ac[:-1])


def test_config_validation():
    with pytest.raises(ValueError):
        SRConfig(chunk_seconds=2).validate()
    with pytest.raises(ValueError):
        SRConfig(overlap_seconds=6).validate()
    SRConfig().validate()


@pytest.mark.slow
def test_model_forward_shapes():
    model = AudioSRModel().eval()
    frames = 256
    lp_mel = torch.randn(1, frames, 256) - 6
    with torch.no_grad():
        cond = model.encode_condition(lp_mel)
        assert cond.shape == (1, *model.latent_shape(frames))
        latent = model.sample(cond, steps=2, guidance_scale=2.0)
        mel = model.decode_mel(latent)
        assert mel.shape == (1, frames, 256)
        wav = model.vocode(mel)
        # Transposed-conv upsampling adds a few samples (as in the original); the pipeline crops them.
        assert wav.shape[0] == 1 and 0 <= wav.shape[-1] - frames * A.HOP_LENGTH < A.HOP_LENGTH
