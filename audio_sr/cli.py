"""Command-line interface: ``audio-sr input.wav [more inputs/dirs] -o output/``."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from itertools import count
from pathlib import Path

from .audio import FILTER_TYPES
from .models.diffusion import CHECKPOINTS

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif", ".m4a", ".opus"}


def _collect_inputs(paths: list[str], list_file: str | None) -> list[Path]:
    items: list[Path] = []
    if list_file:
        lines = Path(list_file).read_text(encoding="utf-8").splitlines()
        items += [Path(s.strip()) for s in lines if s.strip() and not s.lstrip().startswith("#")]
    for p in map(Path, paths):
        if p.is_dir():
            items += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
        else:
            items.append(p)
    missing = [p for p in items if not p.is_file()]
    if missing:
        raise SystemExit(f"error: input not found: {', '.join(map(str, missing))}")
    return list(dict.fromkeys(p.resolve() for p in items))


def _plan_outputs(inputs: list[Path], out_dir: Path, suffix: str, fmt: str) -> list[Path]:
    preferred = [out_dir / f"{src.stem}{suffix}.{fmt}" for src in inputs]
    reserved = {p.resolve() for p in [*inputs, *preferred]}
    used = set(inputs)
    outputs = []
    for dst in preferred:
        key = dst.resolve()
        if key in used:
            for i in count(2):
                candidate = dst.with_name(f"{dst.stem}_{i}{dst.suffix}")
                key = candidate.resolve()
                if key not in reserved:
                    dst = candidate
                    reserved.add(key)
                    break
        used.add(key)
        outputs.append(dst)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audio-sr",
        description="AudioSR: upsample any audio (speech, music, effects) to 48 kHz with latent diffusion.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", nargs="*", help="audio files and/or directories")
    p.add_argument("-l", "--list", dest="list_file", help="text file with one input path per line")
    p.add_argument("-o", "--output-dir", default="output", help="where to write results")
    p.add_argument("--suffix", default="_SR48k", help="appended to the output file name")
    p.add_argument("--format", default="wav", choices=["wav", "flac"], help="output container")
    p.add_argument("--overwrite", action="store_true", help="re-process files whose output already exists")

    m = p.add_argument_group("model")
    m.add_argument("-m", "--model", default="basic",
                   help=f"checkpoint: {' | '.join(CHECKPOINTS)} or a path to a .bin file")
    m.add_argument("--weights", default="raw", choices=["raw", "ema"],
                   help="UNet weights: 'raw' (original behaviour) or the EMA copy stored in the checkpoint")
    m.add_argument("-d", "--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    m.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"],
                   help="UNet compute precision (fp16/bf16 = faster, less VRAM)")

    s = p.add_argument_group("sampling")
    s.add_argument("--steps", type=int, default=50, help="DDIM steps")
    s.add_argument("-g", "--guidance-scale", type=float, default=3.5, help="classifier-free guidance scale")
    s.add_argument("--eta", type=float, default=1.0, help="DDIM eta (0 = deterministic ODE, 1 = original)")
    s.add_argument("--seed", type=int, default=42, help="random seed (-1 = random)")
    s.add_argument("--batch-size", type=int, default=2, help="chunk/channel pairs processed in parallel (VRAM bound)")

    c = p.add_argument_group("signal")
    c.add_argument("--chunk-seconds", type=float, default=10.24, help="model window length for long audio")
    c.add_argument("--overlap-seconds", type=float, default=1.0, help="crossfade between windows")
    c.add_argument("--cutoff-hz", type=float, default=None,
                   help="input bandwidth; detected automatically if omitted (set it for MP3s, e.g. 16000)")
    c.add_argument("--filter-type", choices=FILTER_TYPES, default=None,
                   help="low-pass used to build the condition (default: chosen by seed)")
    c.add_argument("--unlink-channels", action="store_true",
                   help="independent noise per channel (default links them to keep the stereo image)")

    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.inputs and not args.list_file:
        build_parser().print_usage()
        print("error: give at least one input file/directory or --list", file=sys.stderr)
        return 2
    inputs = _collect_inputs(args.inputs, args.list_file)

    from tqdm import tqdm

    from .pipeline import AudioSR, SRConfig  # heavy imports after argument validation

    cfg = SRConfig(
        steps=args.steps, guidance_scale=args.guidance_scale, eta=args.eta,
        seed=None if args.seed < 0 else args.seed, chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds, batch_size=args.batch_size, cutoff_hz=args.cutoff_hz,
        filter_type=args.filter_type, link_channels=not args.unlink_channels, precision=args.precision,
    )
    cfg.validate()
    outputs = _plan_outputs(inputs, Path(args.output_dir), args.suffix, args.format)
    sr = AudioSR(args.model, device=args.device, weights=args.weights, config=cfg)

    failures = 0
    for src, dst in zip(inputs, outputs):
        if dst.exists() and not args.overwrite:
            logging.info("skip %s (exists)", dst)
            continue
        t0 = time.perf_counter()
        bar = tqdm(total=1, desc=src.name, unit="step", leave=False)

        def progress(done: int, total: int) -> None:
            bar.total = total
            bar.n = done
            bar.refresh()

        try:
            from .audio import load_audio, save_audio

            audio, rate = load_audio(src)
            out = sr.enhance(audio, rate, progress=progress)
            save_audio(dst, out)
        except Exception:  # keep going with the remaining files
            failures += 1
            logging.exception("failed: %s", src)
            continue
        finally:
            bar.close()
        dur = audio.shape[-1] / rate
        el = time.perf_counter() - t0
        logging.info("%s -> %s  (%.1f s audio in %.1f s, %.2fx realtime)", src, dst, dur, el, dur / el)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
