# audio_super_resolution

English · [ภาษาไทย](readme.th.md)

An inference-only tool for audio super-resolution.
It takes audio of any type (speech, music, sound effects) at any sample rate and restores the high frequencies, up to 48 kHz.
It loads the original checkpoints (`haoheliu/audiosr_basic`, `haoheliu/audiosr_speech`) as they are, with `strict=True`.

## Run in Google Colab (no install)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Steper158X/audio_super_resolution/blob/main/AudioSR_Colab.ipynb) · [เปิด Colab ภาษาไทย](https://colab.research.google.com/github/Steper158X/audio_super_resolution/blob/main/AudioSR_Colab_TH.ipynb)

Choose a GPU under **Runtime → Change runtime type**, then run the cells in [`AudioSR_Colab.ipynb`](AudioSR_Colab.ipynb) or [`AudioSR_Colab_TH.ipynb`](AudioSR_Colab_TH.ipynb) from top to bottom:

1. **Setup**: clones this repo and installs the packages. Colab already has CUDA PyTorch.
2. **Load the model**: downloads ~6 GB the first time in each session.
3. **Enhance audio**: upload one or more files, adjust the settings in the form, then listen to before/after, see spectrograms and download the results.
4. **Web UI (optional)**: reuses the loaded model. On Colab, set `share_publicly` to opt in to a public `gradio.live` link. Use cell 3 for private processing.

Tick `save_to_drive` in cell 1 to keep results in `MyDrive/AudioSR/output`; files in `/content` disappear when the session ends. Tick `cache_model_in_drive` to keep the model in Drive (6 GB) so it isn't downloaded every session.
The notebooks also run in local Jupyter from the project folder; the Drive and upload features are Colab-only.

**GPU recommendation:** Start with a free **T4** if available (`fp16`, `batch_size=1`). For regular use on Pro, try an **L4** with `bf16` first. Consider an **A100** for larger jobs or tight deadlines, and an **H100** only if the time saved is worth the extra compute units. Availability and rates vary. Compare elapsed time and units used on the same file before upgrading.

## Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10/11 64-bit, Linux x86_64, macOS 12+ (Apple Silicon) | Windows 11 / Linux |
| Python | 3.10 – 3.14 (64-bit) | 3.12 |
| GPU | none (CPU works, but a 10 s clip takes many minutes) | NVIDIA GTX 10-series or newer with **8 GB+ VRAM** (6 GB works with precision `bf16`/`fp16` and batch size 1) |
| NVIDIA driver | 560 or newer (RTX 50-series: 570 or newer) | latest from [nvidia.com/drivers](https://www.nvidia.com/drivers) |
| RAM | 16 GB | 32 GB |
| Free disk space | ~12 GB (≈5 GB for Python packages + ≈6 GB for the model) | SSD |
| Internet | needed once, to install packages and download the model | |
| ffmpeg | optional; only needed for M4A/AAC/video input (WAV, FLAC, OGG, MP3 work without it) | |

You do **not** need to install CUDA or cuDNN separately. The PyTorch package brings its own; only the NVIDIA driver is needed.

Before you start, install:
1. **Python** from [python.org/downloads](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** in the installer.
2. **(NVIDIA only)** an up-to-date **NVIDIA driver**.
3. **(optional)** **ffmpeg**: `winget install Gyan.FFmpeg` on Windows, `sudo apt install ffmpeg` on Ubuntu, `brew install ffmpeg` on macOS.

## Installation

### Windows: one click

1. Copy the `audio_super_resolution` folder to the computer, to a **short path** such as `C:\AudioSR` (the Windows 260-character path limit breaks PyTorch's install in deeply nested folders). Leave out `.venv` and `output` if they exist; they are specific to the machine they were made on.
2. Double-click **`install.bat`**. It:
   - finds Python 3.10 – 3.14,
   - creates a private environment in `.venv` (nothing is installed system-wide),
   - installs the right PyTorch: CUDA 12.6 for most NVIDIA cards, CUDA 12.8 for RTX 50-series, or the CPU build when there's no NVIDIA GPU,
   - installs AudioSR and the web UI,
   - checks that the GPU is usable, and offers to download the model (~6 GB) right away.
3. Double-click **`run_ui.bat`** to start.

Options: `install.bat --cpu` forces the CPU build. To choose a PyTorch build yourself, run `set TORCH_INDEX=https://download.pytorch.org/whl/cu130` first, then `install.bat`. Running `install.bat` again is safe; it reuses what is already installed and repairs a CPU-only PyTorch on a machine that has an NVIDIA GPU.

### Linux / macOS

```bash
chmod +x install.sh run_ui.sh
./install.sh
./run_ui.sh
```

On Linux the default PyTorch from PyPI already includes CUDA. On Apple Silicon Macs, the Apple GPU (MPS) is used.

### Manual install (any OS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # Windows + NVIDIA; see pytorch.org for others
pip install -e .[app]
python -c "import torch; print(torch.cuda.is_available())"             # should print True on an NVIDIA machine
```

`pyproject.toml` deliberately doesn't list torch. Installing torch from plain PyPI on Windows gets the CPU-only build, which would replace your CUDA build.

On first use the checkpoint (~6 GB) downloads from Hugging Face into `~/.cache/huggingface` and is cached. After that the model loads without a network connection. To avoid downloading it again on each computer, copy that cache folder over.

### Troubleshooting

| Problem | Fix |
|---|---|
| `Python 3.10 - 3.14 was not found` | Install Python from python.org with "Add python.exe to PATH" ticked, then open a new window and run `install.bat` again. |
| `this folder's path is too long for Windows` / `No such file or directory ... torch\include\...` | Move the folder to a short path such as `C:\AudioSR` (PyTorch has very deep file paths), or [enable Windows long paths](https://pip.pypa.io/warnings/enable-long-paths). |
| The info box says **CPU** although the PC has an NVIDIA card | Update the NVIDIA driver, then run `install.bat` again (it replaces a CPU-only PyTorch). |
| `CUDA out of memory` | Choose precision `bf16` (or `fp16` on GTX/RTX 20-series), lower the batch size to 1, or use a shorter chunk length. |
| `Could not read ...` for M4A/AAC/video | Install ffmpeg (see Requirements). |
| The model download stops halfway | Run again. Hugging Face resumes the download. |
| Port 7860 is in use | `run_ui.bat --port 7861` |

## Web UI

Double-click **`run_ui.bat`**, or run:

```bash
python app.py
```

A browser opens at http://127.0.0.1:7860. Upload a file (or record from the mic), adjust the settings, then press **Start**. You can listen to the result, download it as a 24-bit WAV, and compare spectrograms before/after.

- Every card has an **ⓘ** button that opens a detailed explanation of its settings (close with the Close button, Esc, or by clicking outside).
- The **⚙️** button at the top right opens Settings, where you choose the language (English by default, or ไทย). The choice is remembered in the browser, and an existing result summary is re-translated too.
- All text is in [`ui_text.py`](ui_text.py); to add a language, add a dictionary with the same keys and an entry in `LANGUAGES`.

Every result is saved automatically to the `output/` folder next to `app.py` as `<name>_SR48k.wav`. If that name exists, `_2`, `_3`, ... is appended, so nothing is overwritten. The path is shown under the result.

The archive directory is blocked from web downloads. The UI serves a separate copy of each new result. Anyone with a public UI link can use the app; do not share it for sensitive audio.

Options: `--share` (public link), `--port 7861`, `--device cpu`, `--no-browser`, `--output-dir D:\my_results`.
Requires `pip install gradio` (or `pip install -e .[app]`).

Improvements over the original `app.py`: the model is loaded once and cached instead of on every press, there's a real progress bar (diffusion steps), stereo is processed by the new pipeline (consistent noise across channels), output level is preserved (no peak normalization), spectrograms are shown, temporary files are no longer written to the working folder, and Gradio analytics are turned off.

## Command line

```bash
# Single file
python -m audio_sr input.wav -o output

# Several files, a whole folder, or a list file
python -m audio_sr song.mp3 voice.flac my_folder/ -o output
python -m audio_sr -l batch.lst -o output

# Faster, uses less VRAM
python -m audio_sr input.wav --precision bf16 --batch-size 4

# MP3 input: set the cutoff to the encoder's actual cutoff (often 16 kHz)
python -m audio_sr input.mp3 --cutoff-hz 16000
```

Within a batch, inputs that would produce the same filename get distinct output names. Batch size counts chunk/channel pairs, so `--batch-size 1` processes stereo one channel at a time.

See `python -m audio_sr -h` for all options. The most important ones:

| option | default | meaning |
|---|---|---|
| `--model` | `basic` | `basic` (general audio) / `speech` / path to a `.bin` |
| `--steps` | 50 | number of DDIM steps |
| `-g/--guidance-scale` | 3.5 | classifier-free guidance |
| `--seed` | 42 | `-1` = random |
| `--chunk-seconds` / `--overlap-seconds` | 10.24 / 1.0 | window length and crossfade for long files |
| `--cutoff-hz` | auto | input bandwidth |
| `--weights` | `raw` | `ema` = use the EMA weights stored in the checkpoint |
| `--precision` | `fp32` | `fp16`/`bf16` for the UNet |

Python API:

```python
from audio_sr import AudioSR
sr = AudioSR("basic")                     # device="auto"
sr.enhance_file("in.wav", "out.wav")
out = sr.enhance(audio, sample_rate)      # numpy [channels, samples] -> 48 kHz
```

## What changed from the original

**Runs reliably / code quality**
- Only the code needed for inference is left: about 1,400 lines instead of about 20,000. CLAP, AudioMAE, the phoneme encoder, training code, `ipdb`, the ffmpeg subprocess and leftover global state are gone.
- Dependencies are just `torch numpy scipy soundfile huggingface_hub tqdm`. There's no librosa or transformers pin and no `numpy<=1.23`, so it works on Python 3.13 with torch 2.6.
- The CLAP model and the duplicate VAE copy are no longer built, which saves about 1.5 GB of RAM/VRAM. Weights load with `mmap` + `weights_only=True`, so pickle code can't run.
- Fixed bugs from the original:
  - full-band input crashed (`Wn=1.0`);
  - `ddim_steps` set too high indexed out of range;
  - `chunk` mode mixed stereo down to mono;
  - output depended on `np.random` without a seed.
- Logging goes through `logging`, and the CLI keeps going if one file fails.
- Has unit tests (`pytest`) and a numerical check against the original modules.

**Technique / quality**
- **Stereo / multichannel:** every channel is processed, and channels **share the same noise** in each chunk, so the generated high frequencies stay correlated and the stereo image stays intact.
- **Long files:** windows are spaced evenly so none needs zero padding, and the overlap-add uses raised-cosine crossfades normalized to sum to 1. Windows are processed as a batch.
- **Cutoff detected once for the whole file** (same statistic as the original). Every chunk and channel gets the same condition. A manual `--cutoff-hz` override is available.
- **Low band merging:** the band below the cutoff comes from the **original input**, not the low-pass-filtered copy. It's joined with a raised-cosine crossfade instead of a hard switch. The generated high band is level-matched to the input, instead of rescaling the original low band.
- **Level preserved:** the original normalized every output to a 0.5 peak. This version restores each chunk's original gain and uses a transparent lookahead peak limiter instead of turning the whole file down.
- **Faster:** the cond and uncond branches of CFG run in one batched UNet call, and attention uses `scaled_dot_product_attention` (Flash/memory-efficient). The unnecessary encode of the target mel is skipped. Optional autocast fp16/bf16.
- **Reproducible:** each chunk has its own generator, so results don't depend on batch size.

## Structure

```
audio_sr/
  audio.py          I/O, resampling, mel features, cutoff detection, low-pass simulation, band merging, limiter
  pipeline.py       AudioSR: chunking, batching, stereo, overlap-add
  cli.py            command line
  models/
    unet.py         latent diffusion UNet (SDPA)
    vae.py          mel VAE
    vocoder.py      HiFi-GAN 48 kHz
    diffusion.py    load checkpoint, cosine schedule, DDIM v-prediction + CFG
tests/              pytest (no checkpoint download needed)
app.py, ui_text.py  web UI and its texts (English / ไทย)
AudioSR_Colab.ipynb    Google Colab / Jupyter notebook (English)
AudioSR_Colab_TH.ipynb Google Colab / Jupyter notebook (ไทย)
install.bat         Windows installer        run_ui.bat   Windows launcher
install.sh          Linux/macOS installer    run_ui.sh    Linux/macOS launcher
```

## Tips (from the original authors)
- The model was trained with low-pass simulation. Input with an unusual cutoff, such as an MP3 with holes in the spectrum, may come out poorly. Set `--cutoff-hz` slightly below the real cutoff.
- Try several `--seed` values. Each seed gives a slightly different result.

License: MIT (same as the original).
