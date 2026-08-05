#!/usr/bin/env python3
"""
transcribe.py — Whisper small.en transcription on Jetson Orin Nano Super 8 GB
=============================================================================
Requires JetPack 7.x (CUDA 13.2, Python 3.12, torch +cu132). Run 01_setup.sh
first; it validates the platform and installs a GPU-verified torch build.
Usage:
    python3 transcribe.py podcast.mp3
    python3 transcribe.py podcast.mp3 -o /path/to/output
    python3 transcribe.py podcast.mp3 --format all
    python3 transcribe.py podcast.mp3 --timestamps

Outputs .txt (plain), .srt (subtitles), .tsv, and .json depending on --format.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# ── GPU memory guard ────────────────────────────────────────────────────────
# On the 8 GB Orin Nano the GPU and CPU share the same physical RAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import torch
import whisper

# PyYAML is imported at module scope, NOT inside the try/except in
# load_config(). An `import yaml` inside that try makes `yaml` a local name;
# if PyYAML is absent the ImportError propagates to an `except yaml.YAMLError`
# clause that cannot resolve `yaml`, turning a clear "install PyYAML" case
# into an UnboundLocalError. Missing PyYAML is reported explicitly below.
try:
    import yaml
    YAML_IMPORT_ERROR: str | None = None
except ImportError as _yaml_err:          # pragma: no cover - env dependent
    yaml = None                           # type: ignore[assignment]
    YAML_IMPORT_ERROR = str(_yaml_err)

# Optional pretty printing
try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    RICH = True
    console = Console()
except ImportError:
    RICH = False

# ── project root ────────────────────────────────────────────────────────────
# Everything lives beside this script: the venv, the model cache, input,
# output, and logs. Nothing is written outside this directory, so the whole
# install can be moved or deleted by moving or deleting one folder.
PROJECT_DIR = Path(__file__).resolve().parent


def resolve_dir(value: str | Path) -> Path:
    """Resolve a configured directory against the project root.

    Relative paths in config.yaml are interpreted relative to this folder
    rather than the shell's working directory, so `output_dir: output` means
    the same thing no matter where the command is run from. Absolute paths
    are honoured as given, for anyone pointing output at a larger disk.
    """
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_DIR / p)


# ── defaults (can be overridden by config.yaml next to this script) ────────
DEFAULTS = {
    "model":          "small.en",
    "model_dir":      "models",
    "input_dir":      "input",
    "output_dir":     "output",
    "device":         "cuda",          # "cuda" or "cpu"
    "fp16":           True,            # half-precision — saves ~40 % VRAM
    "beam_size":      3,               # lower than default 5 to save memory
    "best_of":        3,
    "temperature":    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "condition_on_previous_text": True,
    "word_timestamps": False,
    "verbose":         False,          # stream each segment as it is decoded
}

VALID_KEYS = set(DEFAULTS.keys())
VALID_DEVICES = {"cuda", "cpu"}


def get_valid_models() -> set[str]:
    """Return valid model names from the Whisper package itself."""
    try:
        return set(whisper.available_models())
    except AttributeError:
        # Fallback for older whisper versions without available_models()
        return {"tiny", "tiny.en", "base", "base.en", "small", "small.en",
                "medium", "medium.en", "large", "large-v2", "large-v3",
                "turbo", "large-v3-turbo"}


def load_config(path: Path | None = None) -> dict:
    """Merge YAML config (if present) over built-in defaults."""
    cfg = dict(DEFAULTS)
    candidates = [path] if path else [PROJECT_DIR / "config.yaml"]
    for p in candidates:
        if p and p.is_file():
            if yaml is None:
                print(f"Error: a config file exists at {p} but PyYAML is not "
                      f"installed, so it cannot be read ({YAML_IMPORT_ERROR}).\n"
                      f"Refusing to continue with default settings you did not "
                      f"choose. Install it with:\n"
                      f"    pip install 'pyyaml>=6.0,<7'\n"
                      f"or re-run 01_setup.sh.", file=sys.stderr)
                sys.exit(1)
            try:
                with open(p, encoding="utf-8") as f:
                    user = yaml.safe_load(f)
            except yaml.YAMLError as e:
                # A malformed config is an error, not a reason to silently
                # fall back to defaults with settings the user did not choose.
                print(f"Error: malformed YAML in {p}:\n{e}", file=sys.stderr)
                sys.exit(1)
            except OSError as e:
                print(f"Error: could not read {p}: {e}", file=sys.stderr)
                sys.exit(1)

            if user is None:
                user = {}
            if not isinstance(user, dict):
                print(f"Error: {p} must contain a YAML mapping, got "
                      f"{type(user).__name__}.", file=sys.stderr)
                sys.exit(1)

            unknown = set(user.keys()) - VALID_KEYS
            if unknown:
                log(f"Warning: unknown config keys ignored: {sorted(unknown)}")
            cfg.update({k: v for k, v in user.items() if k in VALID_KEYS})
            log(f"Loaded config from {p}")
            break
    return cfg


def validate_config(cfg: dict):
    """Validate config values. Exits on error."""
    errors = []

    # Type is checked BEFORE any membership test. `[] in some_set` raises an
    # uncaught TypeError (unhashable), which would crash instead of producing
    # the config error this function exists to report.
    valid_models = get_valid_models()
    if not isinstance(cfg["model"], str):
        errors.append(f"model must be a string, got: "
                      f"{cfg['model']!r} ({type(cfg['model']).__name__})")
    elif cfg["model"] not in valid_models:
        errors.append(f"model '{cfg['model']}' is not valid. "
                      f"Available: {sorted(valid_models)}")

    if not isinstance(cfg["device"], str):
        errors.append(f"device must be a string, got: "
                      f"{cfg['device']!r} ({type(cfg['device']).__name__})")
    elif cfg["device"] not in VALID_DEVICES:
        errors.append(f"device '{cfg['device']}' is not valid. "
                      f"Choose from: {sorted(VALID_DEVICES)}")

    # Directory settings are turned into Path objects by callers. Path(None)
    # and Path(3) raise TypeError, so they are validated here rather than at
    # the point of use.
    for key in ("model_dir", "input_dir", "output_dir"):
        value = cfg[key]
        if isinstance(value, Path):
            continue
        if not isinstance(value, str):
            errors.append(f"{key} must be a filesystem path string, got: "
                          f"{value!r} ({type(value).__name__})")
        elif not value.strip():
            errors.append(f"{key} must not be empty")

    if not isinstance(cfg["beam_size"], int) or isinstance(cfg["beam_size"], bool) \
       or cfg["beam_size"] < 1:
        errors.append(f"beam_size must be a positive integer, got: "
                      f"{cfg['beam_size']!r} ({type(cfg['beam_size']).__name__})")

    if not isinstance(cfg["best_of"], int) or isinstance(cfg["best_of"], bool) \
       or cfg["best_of"] < 1:
        errors.append(f"best_of must be a positive integer, got: "
                      f"{cfg['best_of']!r} ({type(cfg['best_of']).__name__})")

    if not isinstance(cfg["fp16"], bool):
        errors.append(f"fp16 must be true or false, got: "
                      f"{cfg['fp16']!r} ({type(cfg['fp16']).__name__})")

    if not isinstance(cfg["condition_on_previous_text"], bool):
        errors.append(f"condition_on_previous_text must be true or false, got: "
                      f"{cfg['condition_on_previous_text']!r}")

    if not isinstance(cfg["word_timestamps"], bool):
        errors.append(f"word_timestamps must be true or false, got: "
                      f"{cfg['word_timestamps']!r} ({type(cfg['word_timestamps']).__name__})")

    if not isinstance(cfg["verbose"], bool):
        errors.append(f"verbose must be true or false, got: "
                      f"{cfg['verbose']!r} ({type(cfg['verbose']).__name__})")

    # Temperature: must be a non-empty list of numbers
    temps = cfg["temperature"]
    if isinstance(temps, (int, float)) and not isinstance(temps, bool):
        cfg["temperature"] = [temps]
    elif isinstance(temps, list):
        if len(temps) == 0:
            errors.append("temperature list must not be empty")
        elif not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                     for t in temps):
            errors.append(f"temperature list must contain only numbers, got: {temps}")
    else:
        errors.append(f"temperature must be a number or list of numbers, got: "
                      f"{temps!r} ({type(temps).__name__})")

    if errors:
        for e in errors:
            log(f"Config error: {e}")
        sys.exit(1)


# ── helpers ─────────────────────────────────────────────────────────────────
def log(msg: str):
    """Emit a progress line, flushing immediately.

    Output is normally piped to a log file, where Python block-buffers by
    default. Without an explicit flush a process that dies hard — an OOM kill,
    a CUDA abort — takes its buffered output with it, and the log ends
    mid-sentence with no indication of what went wrong.
    """
    if RICH:
        console.print(f"[bold green]▸[/] {msg}")
        try:
            console.file.flush()
        except Exception:
            pass
    else:
        print(f"▸ {msg}", flush=True)


def format_timestamp(seconds: float) -> str:
    """Return SRT-style timestamp  HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def seconds_to_readable(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"


def audio_duration_seconds(audio_path: Path) -> float | None:
    """Get true audio duration via ffprobe, independent of Whisper segments."""
    try:
        import subprocess
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            capture_output=True, text=True, timeout=30
        )
        return float(result.stdout.strip())
    except Exception:
        return None


def gpu_mem_report() -> str:
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e6
        resrv = torch.cuda.memory_reserved() / 1e6
        return f"GPU mem: {alloc:.0f} MB allocated, {resrv:.0f} MB reserved"
    return "GPU: not available"


def sanitize_tsv(text: str) -> str:
    """Escape tabs and newlines so TSV structure is preserved."""
    return text.replace("\t", " ").replace("\n", " ").replace("\r", "")


def collapse_newlines(text: str) -> str:
    """Collapse embedded newlines so one segment stays one line.

    Whisper occasionally emits segment text containing a newline. Without
    this, a .txt transcript would silently gain extra lines and no longer
    map one-to-one with segments.
    """
    return " ".join(text.split())


# ── writers (all use atomic writes: write to temp, then rename) ─────────────

def _atomic_write(path: Path, write_fn):
    """Write to a temp file in the same directory, then atomically rename."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            write_fn(f)
        shutil.move(tmp, path)
    except Exception:
        os.unlink(tmp)
        raise


def write_txt(segments: list[dict], path: Path, word_ts: bool = False):
    """Plain transcript: exactly one line per segment."""
    def _write(f):
        for seg in segments:
            f.write(collapse_newlines(seg["text"]) + "\n")
    _atomic_write(path, _write)
    log(f"Wrote {path}")


def write_srt(segments: list[dict], path: Path, word_ts: bool = False):
    def _write(f):
        if word_ts:
            idx = 1
            for seg in segments:
                for word in seg.get("words", []):
                    start = format_timestamp(word["start"])
                    end   = format_timestamp(word["end"])
                    text  = word["word"].strip()
                    f.write(f"{idx}\n{start} --> {end}\n{text}\n\n")
                    idx += 1
        else:
            for i, seg in enumerate(segments, 1):
                start = format_timestamp(seg["start"])
                end   = format_timestamp(seg["end"])
                text  = collapse_newlines(seg["text"])
                f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
    _atomic_write(path, _write)
    log(f"Wrote {path}")


def write_tsv(segments: list[dict], path: Path, word_ts: bool = False):
    def _write(f):
        f.write("start\tend\ttext\n")
        if word_ts:
            for seg in segments:
                for word in seg.get("words", []):
                    text = sanitize_tsv(word["word"].strip())
                    f.write(f"{word['start']:.3f}\t{word['end']:.3f}\t{text}\n")
        else:
            for seg in segments:
                text = sanitize_tsv(seg["text"].strip())
                f.write(f"{seg['start']:.3f}\t{seg['end']:.3f}\t{text}\n")
    _atomic_write(path, _write)
    log(f"Wrote {path}")


def write_json(result: dict, path: Path, word_ts: bool = False):
    def _write(f):
        json.dump(result, f, indent=2, ensure_ascii=False)
    _atomic_write(path, _write)
    log(f"Wrote {path}")


WRITERS = {
    "txt": write_txt,
    "srt": write_srt,
    "tsv": write_tsv,
}


# ── core transcription ─────────────────────────────────────────────────────
def load_model(cfg: dict):
    """Load Whisper model and return (model, device_str, use_fp16)."""
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        log("CUDA not available — falling back to CPU (slower).")
        device = "cpu"
    use_fp16 = cfg["fp16"] and device == "cuda"

    log(f"Loading model '{cfg['model']}' on {device} (fp16={use_fp16}) …")
    t0 = time.time()
    model_dir = resolve_dir(cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model = whisper.load_model(
        cfg["model"],
        device=device,
        download_root=str(model_dir),
    )
    log(f"Model loaded in {time.time() - t0:.1f}s.  {gpu_mem_report()}")
    return model, device, use_fp16


def transcribe_file(audio_path: Path, cfg: dict, formats: list[str],
                    output_dir: Path, model=None, device: str = "cuda",
                    use_fp16: bool = True) -> dict:
    """Transcribe a single file. If model is None, loads and frees it."""
    owns_model = model is None
    if owns_model:
        model, device, use_fp16 = load_model(cfg)

    # Build decode options
    decode_opts = {
        "language":                    "en",
        "beam_size":                   cfg["beam_size"],
        "best_of":                     cfg["best_of"],
        "fp16":                        use_fp16,
        "condition_on_previous_text":  cfg["condition_on_previous_text"],
        "word_timestamps":             cfg["word_timestamps"],
        # Whisper reads verbose as three-valued: True prints every segment as
        # it is decoded, None shows only its own progress bar, False silences
        # both. None is the default here so behaviour is unchanged unless the
        # flag is given.
        "verbose":                     True if cfg["verbose"] else None,
    }
    temps = cfg["temperature"]
    if isinstance(temps, list):
        decode_opts["temperature"] = tuple(temps)
    else:
        decode_opts["temperature"] = temps

    # Get true audio duration
    true_duration = audio_duration_seconds(audio_path)

    # Transcribe
    log(f"Transcribing: {audio_path.name}")
    t1 = time.time()

    # The spinner redraws its own line, so it would overwrite segments as they
    # stream past. In verbose mode the segment output IS the progress display.
    if RICH and not cfg["verbose"]:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            progress.add_task("Transcribing …", total=None)
            result = whisper.transcribe(model, str(audio_path), **decode_opts)
    else:
        result = whisper.transcribe(model, str(audio_path), **decode_opts)

    elapsed = time.time() - t1
    if true_duration is None:
        segs = result.get("segments", [])
        true_duration = segs[-1]["end"] if segs else 0
    ratio = true_duration / elapsed if elapsed > 0 else 0

    log(f"Done in {seconds_to_readable(elapsed)}  "
        f"(audio {seconds_to_readable(true_duration)}, {ratio:.1f}× real-time)")
    log(gpu_mem_report())

    # Write outputs (atomic writes prevent partial files)
    stem = audio_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = result.get("segments", [])
    word_ts = cfg["word_timestamps"]

    for fmt in formats:
        out_path = output_dir / f"{stem}.{fmt}"
        if fmt == "json":
            write_json(result, out_path, word_ts)
        elif fmt in WRITERS:
            WRITERS[fmt](segments, out_path, word_ts)

    # Free GPU memory only if we own the model
    if owns_model:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


# ── CLI ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Transcribe audio with Whisper small.en on Jetson Orin Nano Super"
    )
    p.add_argument("audio", type=Path,
                   help="Path to an MP3 (or WAV/M4A/FLAC/OGG) file")
    p.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="Directory for output files (default: from config)")
    p.add_argument("-f", "--format", nargs="+",
                   choices=["txt", "srt", "tsv", "json", "all"],
                   default=["txt", "srt"],
                   help="Output format(s). 'all' = txt+srt+tsv+json")
    p.add_argument("-m", "--model", default=None,
                   help="Whisper model name (default: small.en)")
    p.add_argument("--cpu", action="store_true",
                   help="Force CPU even if CUDA is available")
    p.add_argument("--no-fp16", action="store_true",
                   help="Disable half-precision (uses more VRAM)")
    p.add_argument("--beam-size", type=int, default=None)
    p.add_argument("--timestamps", action="store_true",
                   help="Enable word-level timestamps (applies to SRT/TSV/JSON)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print each segment with its timing as it is decoded")
    p.add_argument("--config", type=Path, default=None,
                   help="Path to a YAML config file")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.audio.is_file():
        print(f"Error: file not found — {args.audio}", file=sys.stderr)
        sys.exit(1)

    if args.config is not None and not args.config.is_file():
        print(f"Error: config file not found — {args.config}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(args.config)

    # Apply CLI overrides BEFORE validation
    if args.model:
        cfg["model"] = args.model
    if args.cpu:
        cfg["device"] = "cpu"
    if args.no_fp16:
        cfg["fp16"] = False
    if args.beam_size is not None:
        cfg["beam_size"] = args.beam_size
    if args.timestamps:
        cfg["word_timestamps"] = True
    if args.verbose:
        cfg["verbose"] = True

    # Validate AFTER all overrides are applied, but BEFORE any config value is
    # used to build a runtime path — Path(None) would raise TypeError first.
    validate_config(cfg)

    output_dir = args.output_dir or resolve_dir(cfg["output_dir"])

    formats = args.format
    if "all" in formats:
        formats = ["txt", "srt", "tsv", "json"]

    log(f"Config: model={cfg['model']}  device={cfg['device']}  "
        f"fp16={cfg['fp16']}  beam={cfg['beam_size']}")

    transcribe_file(args.audio, cfg, formats, output_dir)

    log("All done ✓")


if __name__ == "__main__":
    main()
