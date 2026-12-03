import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import quote

import numpy as np
import pytest
import torch

from audio_sr import AudioSR, SRConfig, audio as A, cli
from audio_sr.models.diffusion import AudioSRModel, NUM_TIMESTEPS, cosine_alphas_cumprod


@pytest.fixture
def tone():
    def make(n):
        return (0.2 * np.sin(2 * np.pi * 4000 * np.arange(n) / A.SAMPLE_RATE)).astype(np.float32)

    return make


def test_cutoff_detects_short_and_opposite_polarity_stereo(tone):
    x = tone(500)
    mono = A.detect_cutoff_hz(x)
    assert 3500 < mono < 4500
    assert A.detect_cutoff_hz(np.stack([x, -x])) == mono
    assert np.isfinite(A.detect_cutoff_hz(np.array([0.25], np.float32)))


@pytest.mark.parametrize("steps", [1, 49, 50, NUM_TIMESTEPS - 1, NUM_TIMESTEPS])
def test_schedule_uses_requested_number_of_unique_timesteps(steps):
    sampler = SimpleNamespace(alphas_cumprod=cosine_alphas_cumprod())
    ts, *_ = AudioSRModel.ddim_schedule(sampler, steps, 1.0)
    assert len(ts) == steps
    assert (np.diff(ts) > 0).all()
    assert 0 <= ts[0] <= ts[-1] < NUM_TIMESTEPS
    if steps == 50:
        np.testing.assert_array_equal(ts, np.arange(0, NUM_TIMESTEPS, 20) + 1)


def test_stereo_single_item_batches_reach_total_progress(tone):
    sampler = SimpleNamespace(alphas_cumprod=cosine_alphas_cumprod())
    batches = []

    def run_batch(segs, cutoff, kind, cfg, seed, groups, progress):
        batches.append((len(segs), groups))
        ts, *_ = AudioSRModel.ddim_schedule(sampler, cfg.steps, cfg.eta)
        for i in range(len(ts)):
            progress(i + 1, len(ts))
        return segs

    pipeline = SimpleNamespace(config=SRConfig(batch_size=1, steps=49), _run_batch=run_batch)
    x = tone(4800)
    audio = np.stack([x, -x])
    seen = []
    out = AudioSR.enhance(pipeline, audio, A.SAMPLE_RATE, progress=lambda done, total: seen.append((done, total)))
    assert batches == [(1, [0]), (1, [0])]
    assert seen == [(i, 98) for i in range(1, 99)]
    np.testing.assert_allclose(out, audio, atol=1e-6)


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"steps": NUM_TIMESTEPS + 1}])
def test_invalid_batch_size_or_steps(kwargs):
    with pytest.raises(ValueError):
        SRConfig(**kwargs).validate()


@pytest.mark.parametrize("overwrite", [[], ["--overwrite"]])
def test_cli_saves_colliding_names_without_losing_audio(tmp_path, monkeypatch, overwrite):
    model = SimpleNamespace(enhance=lambda audio, rate, **kwargs: audio)
    monkeypatch.setattr("audio_sr.pipeline.AudioSR", lambda *args, **kwargs: model)
    inputs = [tmp_path / "a/song.wav", tmp_path / "b/song.wav", tmp_path / "c/song_2.wav"]
    for i, path in enumerate(inputs, 1):
        A.save_audio(path, np.full((1, 100), i / 10, np.float32))
    out = tmp_path / "out"
    assert cli.main([*(str(p) for p in inputs), "-o", str(out), "--suffix", "", *overwrite]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["song.wav", "song_2.wav", "song_3.wav"]
    for name, amplitude in [("song.wav", 0.1), ("song_2.wav", 0.3), ("song_3.wav", 0.2)]:
        np.testing.assert_allclose(A.load_audio(out / name)[0], amplitude, atol=1e-6)


@pytest.fixture
def web():
    pytest.importorskip("gradio")
    import app

    return app


def test_web_spectrogram_renders_short_stereo_without_phase_cancellation(web, tone):
    x = tone(500)
    mono = web.spectrogram_image(x, A.SAMPLE_RATE)
    np.testing.assert_array_equal(web.spectrogram_image(np.stack([x, -x]), A.SAMPLE_RATE), mono)
    assert mono.shape[0] == 320 and mono.shape[2] == 3


def test_model_cache_recovers_when_switching_back_after_failure(web, monkeypatch):
    first, reloaded = object(), object()
    monkeypatch.setattr(web, "_model", None)
    monkeypatch.setattr(web, "_model_key", None)
    monkeypatch.setattr(web, "AudioSR", Mock(side_effect=[first, RuntimeError("unavailable"), reloaded]))
    assert web.get_model("basic", "raw") is first
    with pytest.raises(RuntimeError, match="unavailable"):
        web.get_model("speech", "raw")
    assert web.get_model("basic", "raw") is reloaded


def test_gradio_serves_result_copy_but_denies_archive(web, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from gradio.routes import App

    cache = tmp_path / "cache"
    archive = tmp_path / "archive"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(cache))
    monkeypatch.setattr(web, "OUT_DIR", archive)
    monkeypatch.setattr(sys, "argv", ["app.py", "--share"])
    launches = []
    monkeypatch.setattr(web.gr.Blocks, "launch", lambda self, **kwargs: launches.append((self, kwargs)))
    web.main()
    (demo, config), = launches
    assert config["share"] and not config.get("allowed_paths")
    demo.blocked_paths = config["blocked_paths"]

    audio = np.zeros((1, 100), np.float32)
    old, new = archive / "old.wav", archive / "new.wav"
    A.save_audio(old, audio)
    A.save_audio(new, audio)
    preview = Path(web._preview_file(new))
    assert preview.is_relative_to(cache)
    client = TestClient(App.create_app(demo))

    def request_file(path):
        return client.get(f"/gradio_api/file={quote(path.as_posix(), safe='/')}")

    assert request_file(old).status_code == 403
    assert request_file(new).status_code == 403
    response = request_file(preview)
    assert response.status_code == 200
    assert response.content == new.read_bytes()


@pytest.fixture(params=["AudioSR_Colab.ipynb", "AudioSR_Colab_TH.ipynb"])
def notebook_cells(request):
    path = Path(__file__).resolve().parents[1] / request.param
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = {cell["metadata"]["id"]: "".join(cell["source"])
             for cell in notebook["cells"] if cell["cell_type"] == "code"}
    for source in cells.values():
        compile(source, str(path), "exec")
    return cells


def test_colab_does_not_launch_web_ui_without_opt_in(web, tmp_path, monkeypatch, notebook_cells):
    build = Mock()
    monkeypatch.setattr(web, "build_ui", build)
    monkeypatch.setattr(web, "OUT_DIR", tmp_path)
    previous_demo = Mock()
    cell = notebook_cells["webui"]
    scope = {"IN_COLAB": True, "OUT_DIR": tmp_path, "demo": previous_demo}
    exec(cell, scope)
    previous_demo.close.assert_called_once()
    build.assert_not_called()
    exec(cell.replace("share_publicly = False", "share_publicly = True", 1), scope)
    _, kwargs = build.return_value.queue.return_value.launch.call_args
    assert kwargs["share"] and kwargs["blocked_paths"] == [str(tmp_path.resolve())]
    assert not kwargs.get("allowed_paths")


def test_colab_recovers_when_switching_back_after_model_load_failure(monkeypatch, notebook_cells):
    import audio_sr

    first, reloaded = SimpleNamespace(device="cpu"), SimpleNamespace(device="cpu")
    monkeypatch.setattr(audio_sr, "AudioSR", Mock(side_effect=[first, RuntimeError("unavailable"), reloaded]))
    cell = notebook_cells["load"]
    scope = {"torch": torch}
    exec(cell, scope)
    assert scope["sr_model"] is first
    with pytest.raises(RuntimeError, match="unavailable"):
        exec(cell.replace('model = "basic"', 'model = "speech"', 1), scope)
    exec(cell, scope)
    assert scope["sr_model"] is reloaded
