"""Gradio web UI for AudioSR.

    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # public gradio.live link
    python app.py --port 7861 --device cpu
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage telemetry
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import gradio as gr  # noqa: E402
import numpy as np
import torch

from audio_sr import AudioSR, SRConfig
from audio_sr import audio as A
from ui_text import DEFAULT_LANG, LANGUAGES, t

log = logging.getLogger("audio_sr.app")
OUT_DIR = Path(__file__).resolve().parent / "output"  # results are kept here automatically


def _unique_path(path: Path) -> Path:
    """``name.wav`` -> ``name_2.wav``, ``name_3.wav``... so earlier results are never overwritten."""
    if not path.exists():
        return path
    for i in range(2, 10_000):
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
    raise FileExistsError(path)

# ------------------------------------------------------------------ model cache

_model: AudioSR | None = None
_model_key: tuple[str, str] | None = None
_lock = threading.Lock()  # one GPU job at a time
DEVICE = "auto"


def get_model(name: str, weights: str) -> AudioSR:
    global _model, _model_key
    key = (name, weights)
    if _model_key != key:
        _model, _model_key = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _model = AudioSR(name, device=DEVICE, weights=weights)
        _model_key = key
    return _model


# ----------------------------------------------------------------- spectrogram

_CMAP = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66],
                  [245, 125, 21], [250, 193, 39], [252, 255, 164]], dtype=np.float32)  # inferno-like


def spectrogram_image(audio: np.ndarray, sr: int, max_width: int = 1200, height: int = 320) -> np.ndarray:
    """RGB spectrogram (0..sr/2 Hz, 80 dB range) with a frequency axis at 0..24 kHz scale."""
    magnitude = A.stft_magnitude(audio, sr, hop=512, boundary="zeros")
    db = 20 * np.log10(magnitude + 1e-9)
    db = np.clip((db - (db.max() - 80)) / 80, 0, 1)
    # Show every input on the same 0-24 kHz axis so before/after line up.
    n_bins = int(round(db.shape[0] * 24000 / (sr / 2)))
    if n_bins > db.shape[0]:
        db = np.pad(db, ((0, n_bins - db.shape[0]), (0, 0)))
    db = db[:n_bins]
    if db.shape[1] > max_width:  # max-pool time so transients stay visible
        k = int(np.ceil(db.shape[1] / max_width))
        db = np.pad(db, ((0, 0), (0, (-db.shape[1]) % k))).reshape(db.shape[0], -1, k).max(-1)
    rows = np.linspace(0, db.shape[0] - 1, height).astype(int)
    img = db[rows][::-1]
    pos = img * (len(_CMAP) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(_CMAP) - 1)
    frac = (pos - lo)[..., None]
    rgb = _CMAP[lo] * (1 - frac) + _CMAP[hi] * frac
    for khz in range(4, 24, 4):  # faint grid line every 4 kHz
        y = height - 1 - int(khz / 24 * (height - 1))
        rgb[y, ::4] = 255
    return rgb.astype(np.uint8)


def _device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return f"GPU ({torch.cuda.get_device_name(device)})"
    return device.type.upper()


# ---------------------------------------------------------------------- action


def run(audio_path, model_name, weights, steps, guidance, seed, cutoff_khz, chunk_s, overlap_s,
        precision, batch_size, link_channels, lang, progress=gr.Progress()):
    """Gradio handler: shows the real cause of any failure instead of a bare "Error"."""
    lang = lang or DEFAULT_LANG
    try:
        return _run(audio_path, model_name, weights, steps, guidance, seed, cutoff_khz, chunk_s, overlap_s,
                    precision, batch_size, link_channels, lang, progress)
    except gr.Error:
        raise
    except Exception as e:
        log.exception("processing failed")
        raise gr.Error(f"{type(e).__name__}: {e}", duration=None) from e


def _run(audio_path, model_name, weights, steps, guidance, seed, cutoff_khz, chunk_s, overlap_s,
         precision, batch_size, link_channels, lang, progress):
    if not audio_path:
        raise gr.Error(t(lang, "err_no_file"))
    try:
        audio, sr = A.load_audio(audio_path)
    except ValueError as e:
        raise gr.Error(t(lang, "err_read", e=e), duration=None) from e
    duration = audio.shape[-1] / sr
    detected = A.detect_cutoff_hz(A.resample(audio, sr))
    cutoff = float(cutoff_khz) * 1000 if cutoff_khz and cutoff_khz > 0 else None

    if not _lock.acquire(blocking=False):
        raise gr.Error(t(lang, "err_busy"))
    try:
        progress(0, desc=t(lang, "loading"))
        model = get_model(model_name, weights)
        cfg = SRConfig(steps=int(steps), guidance_scale=float(guidance),
                       seed=None if int(seed) < 0 else int(seed), chunk_seconds=float(chunk_s),
                       overlap_seconds=float(overlap_s), batch_size=int(batch_size), cutoff_hz=cutoff,
                       link_channels=bool(link_channels), precision=precision)
        try:
            cfg.validate()
        except ValueError as e:
            raise gr.Error(str(e)) from e

        def on_progress(done, total):
            progress(done / total, desc=t(lang, "diffusion", done=done, total=total))

        t0 = time.perf_counter()
        out = model.enhance(audio, sr, progress=on_progress, **cfg.__dict__)
        elapsed = time.perf_counter() - t0
    except torch.cuda.OutOfMemoryError as e:
        raise gr.Error(t(lang, "err_oom")) from e
    finally:
        _lock.release()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = _unique_path(OUT_DIR / f"{Path(audio_path).stem}_SR48k.wav")
    A.save_audio(dst, out)

    stats = {"file": Path(audio_path).name, "sr": sr, "channels": audio.shape[0], "duration": duration,
             "detected": detected, "forced": cutoff, "elapsed": elapsed,
             "device": _device_label(model.device), "cpu": model.device.type == "cpu", "saved": str(dst)}
    return (_preview_file(dst), spectrogram_image(audio, sr), spectrogram_image(out, A.SAMPLE_RATE),
            format_info(lang, stats), stats)


def _preview_file(path: Path) -> str:
    # Copy only this result into Gradio's cache; the archive is blocked at launch.
    return gr.processing_utils.save_file_to_cache(path, gr.utils.get_upload_folder())


def format_info(lang: str, s: dict | None) -> str:
    """Result summary; re-rendered from ``s`` when the language changes."""
    if not s:
        return ""
    T = lambda k: t(lang, k)  # noqa: E731
    used = s["forced"] or s["detected"]
    info = (
        f"**{T('info_file')}:** {s['file']}  \n"
        f"**{T('info_source')}:** {s['sr']} Hz, {s['channels']} {T('info_channels')}, "
        f"{s['duration']:.2f} {T('info_seconds')}  \n"
        f"**{T('info_bandwidth')}:** {s['detected'] / 1000:.1f} kHz"
        + (f" ({T('info_forced')} {used / 1000:.1f} kHz)" if s["forced"] else "") + "  \n"
        f"**{T('info_result')}:** 48000 Hz, 24-bit WAV  \n"
        f"**{T('info_time')}:** {s['elapsed']:.1f} s ({s['duration'] / s['elapsed']:.2f}x realtime)  \n"
        f"**{T('info_device')}:** {s['device']}  \n"
        f"**{T('info_saved')}:** `{s['saved']}`"
    )
    if used >= 0.97 * 24000:
        info += "\n\n" + T("warn_fullband")
    if s["cpu"]:
        info += "\n\n" + T("warn_cpu")
    return info


# -------------------------------------------------------------------------- UI

CSS = """
#asr-header { align-items: center; }
#asr-header .prose h1 { margin: 0; }
#settings-btn { max-width: 52px; min-width: 52px !important; font-size: 1.35rem; padding: 6px; }
.card-head { align-items: center; gap: 8px; padding: 10px 12px 6px !important; min-height: 44px; }
.card-head .prose h3 { margin: 0; line-height: 1.5; padding: 0; }
.gr-group .block { border-width: 0 !important; }  /* Gradio draws a thick 3px border on media inside groups */
.info-btn { max-width: 38px; min-width: 38px !important; border-radius: 999px !important;
            font-weight: 700; padding: 2px !important; }
.asr-modal { display: none !important; }
.asr-modal.open { display: flex !important; position: fixed !important; inset: 0; z-index: 1000;
                  background: rgba(0, 0, 0, .55); align-items: center; justify-content: center;
                  padding: 16px; backdrop-filter: blur(2px); }
.asr-modal-box { width: min(680px, 94vw) !important; max-height: 86vh; overflow-y: auto;
                 flex: none !important; background: var(--background-fill-primary);
                 border: 1px solid var(--border-color-primary); border-radius: 14px;
                 padding: 20px 24px !important; box-shadow: 0 20px 60px rgba(0, 0, 0, .45); }
.asr-modal-box .prose { font-size: 0.97rem; line-height: 1.6; }
.asr-modal-box .prose h2 { margin-top: 0; }
"""

# Close popups with Esc or by clicking the dimmed backdrop.
JS = """
() => {
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') document.querySelectorAll('.asr-modal.open').forEach(m => m.classList.remove('open'));
  });
  document.addEventListener('click', (e) => {
    if (e.target.classList && e.target.classList.contains('asr-modal')) e.target.classList.remove('open');
  });
}
"""


def _open_js(modal_id: str) -> str:
    return f"() => {{ document.getElementById('{modal_id}').classList.add('open'); }}"


def _close_js(modal_id: str) -> str:
    return f"() => {{ document.getElementById('{modal_id}').classList.remove('open'); }}"


class _I18n:
    """Remembers which component property shows which text key, to re-render on language change."""

    def __init__(self) -> None:
        self.entries: list[tuple[gr.components.Component, dict[str, str]]] = []

    def __call__(self, component, **props: str):
        self.entries.append((component, props))
        return component

    def updates(self, lang: str) -> list:
        return [gr.update(**{prop: t(lang, key) for prop, key in props.items()}) for _, props in self.entries]

    @property
    def components(self) -> list:
        return [c for c, _ in self.entries]


def build_ui() -> gr.Blocks:
    L = DEFAULT_LANG
    i18n = _I18n()
    help_buttons: list[tuple[gr.Button, str]] = []

    def card_header(title_key: str, modal_id: str) -> None:
        with gr.Row(elem_classes="card-head"):
            i18n(gr.Markdown(t(L, title_key)), value=title_key)
            btn = gr.Button("ⓘ", size="sm", scale=0, min_width=38, elem_classes="info-btn")
            help_buttons.append((btn, modal_id))

    with gr.Blocks(title="AudioSR - Audio Super Resolution") as demo:
        lang_state = gr.BrowserState(DEFAULT_LANG, storage_key="audiosr_lang")
        last_stats = gr.State(None)  # last result, so its summary can be re-rendered in another language

        with gr.Row(elem_id="asr-header"):
            i18n(gr.Markdown(t(L, "title")), value="title")
            settings_btn = gr.Button("⚙️", scale=0, min_width=52, elem_id="settings-btn")
        i18n(gr.Markdown(t(L, "subtitle")), value="subtitle")

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group():
                    card_header("card_input", "modal-input")
                    inp = i18n(gr.Audio(label=t(L, "input_label"), type="filepath",
                                        sources=["upload", "microphone"]), label="input_label")
                with gr.Group():
                    card_header("card_model", "modal-model")
                    with gr.Row():
                        model_name = i18n(gr.Dropdown(["basic", "speech"], value="basic", label=t(L, "model_label"),
                                                      info=t(L, "model_info")), label="model_label", info="model_info")
                        weights = i18n(gr.Radio(["raw", "ema"], value="raw", label=t(L, "weights_label"),
                                                info=t(L, "weights_info")), label="weights_label", info="weights_info")
                with gr.Group():
                    card_header("card_sampling", "modal-sampling")
                    steps = i18n(gr.Slider(10, 200, value=50, step=1, label=t(L, "steps_label"),
                                           info=t(L, "steps_info")), label="steps_label", info="steps_info")
                    guidance = i18n(gr.Slider(1.0, 10.0, value=3.5, step=0.1, label=t(L, "guidance_label"),
                                              info=t(L, "guidance_info")), label="guidance_label", info="guidance_info")
                with gr.Group():
                    card_header("card_seed", "modal-seed")
                    with gr.Row():
                        seed = i18n(gr.Number(value=42, precision=0, label=t(L, "seed_label")), label="seed_label")
                        cutoff = i18n(gr.Number(value=0, label=t(L, "cutoff_label"), info=t(L, "cutoff_info")),
                                      label="cutoff_label", info="cutoff_info")
                with gr.Group():
                    card_header("card_advanced", "modal-advanced")
                    with gr.Row():
                        precision = i18n(gr.Radio(["fp32", "bf16", "fp16"], value="fp32",
                                                  label=t(L, "precision_label"), info=t(L, "precision_info")),
                                         label="precision_label", info="precision_info")
                        batch_size = i18n(gr.Slider(1, 8, value=2, step=1, label=t(L, "batch_label"),
                                                    info=t(L, "batch_info")), label="batch_label", info="batch_info")
                    with gr.Row():
                        chunk_s = i18n(gr.Slider(5.12, 20.48, value=10.24, step=5.12, label=t(L, "chunk_label")),
                                       label="chunk_label")
                        overlap_s = i18n(gr.Slider(0.0, 2.5, value=1.0, step=0.25, label=t(L, "overlap_label")),
                                         label="overlap_label")
                    link = i18n(gr.Checkbox(value=True, label=t(L, "link_label")), label="link_label")
                btn = i18n(gr.Button(t(L, "run_button"), variant="primary", size="lg"), value="run_button")

            with gr.Column(scale=1):
                with gr.Group():
                    card_header("card_output", "modal-output")
                    out = i18n(gr.Audio(label=t(L, "output_label"), type="filepath", interactive=False),
                               label="output_label")
                    info = gr.Markdown(padding=True)
                    spec_in = i18n(gr.Image(label=t(L, "spec_in_label"), interactive=False), label="spec_in_label")
                    spec_out = i18n(gr.Image(label=t(L, "spec_out_label"), interactive=False), label="spec_out_label")

        # ---- popups (hidden until opened; pure client-side, no server round-trip)
        for modal_id, key in [("modal-input", "help_input"), ("modal-model", "help_model"),
                              ("modal-sampling", "help_sampling"), ("modal-seed", "help_seed"),
                              ("modal-advanced", "help_advanced"), ("modal-output", "help_output")]:
            with gr.Column(elem_id=modal_id, elem_classes="asr-modal"):
                with gr.Column(elem_classes="asr-modal-box"):
                    i18n(gr.Markdown(t(L, key)), value=key)
                    close = i18n(gr.Button(t(L, "close"), size="sm"), value="close")
                    close.click(None, js=_close_js(modal_id))

        with gr.Column(elem_id="modal-settings", elem_classes="asr-modal"):
            with gr.Column(elem_classes="asr-modal-box"):
                i18n(gr.Markdown(t(L, "settings_title")), value="settings_title")
                lang_radio = i18n(gr.Radio(LANGUAGES, value=DEFAULT_LANG, label=t(L, "language_label")),
                                  label="language_label")
                close = i18n(gr.Button(t(L, "close"), size="sm"), value="close")
                close.click(None, js=_close_js("modal-settings"))

        for b, modal_id in help_buttons:
            b.click(None, js=_open_js(modal_id))
        settings_btn.click(None, js=_open_js("modal-settings"))

        # ---- language switching (remembered in the browser)
        def set_language(lang, stats):
            lang = lang if lang in dict((v, k) for k, v in LANGUAGES) else DEFAULT_LANG
            return [lang, lang, format_info(lang, stats), *i18n.updates(lang)]

        lang_outputs = [lang_state, lang_radio, info, *i18n.components]
        lang_radio.change(set_language, inputs=[lang_radio, last_stats], outputs=lang_outputs,
                          show_progress="hidden")
        demo.load(set_language, inputs=[lang_state, last_stats], outputs=lang_outputs, show_progress="hidden")

        btn.click(run, inputs=[inp, model_name, weights, steps, guidance, seed, cutoff, chunk_s, overlap_s,
                               precision, batch_size, link, lang_state],
                  outputs=[out, spec_in, spec_out, info, last_stats], concurrency_limit=1)
    return demo


def main() -> None:
    global DEVICE, OUT_DIR
    p = argparse.ArgumentParser(description="AudioSR web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--output-dir", default=str(OUT_DIR), help="where finished files are saved")
    args = p.parse_args()
    DEVICE = args.device
    OUT_DIR = Path(args.output_dir).resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    build_ui().queue(max_size=8).launch(server_name=args.host, server_port=args.port, share=args.share,
                                        inbrowser=not args.no_browser, show_error=not args.share, css=CSS, js=JS,
                                        blocked_paths=[str(OUT_DIR)])


if __name__ == "__main__":
    main()
