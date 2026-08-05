#!/usr/bin/env python3
"""
batch_transcribe.py — Process a directory of audio files through Whisper.
=========================================================================
Loads the model ONCE and processes every file sequentially, avoiding the
cost of reloading ~461 MB of weights per file.

Usage:
    python3 batch_transcribe.py                          # uses config.yaml dirs
    python3 batch_transcribe.py /path/to/mp3s
    python3 batch_transcribe.py /path/to/mp3s -o /output
    python3 batch_transcribe.py /path/to/mp3s --format all
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import torch

# Import the transcription engine
sys.path.insert(0, str(Path(__file__).parent))
from transcribe import (
    load_config, validate_config, load_model, transcribe_file,
    log, seconds_to_readable, resolve_dir,
)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wma", ".webm"}


def find_audio_files(input_dir: Path) -> list[Path]:
    """Collect audio files, sorted by name for predictable ordering."""
    return [
        f for f in sorted(input_dir.iterdir())
        if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
    ]


MANIFEST_VERSION = 2

# Settings that change the decoded result for EVERY output format.
DECODE_KEYS = (
    "model", "device", "fp16", "beam_size", "best_of",
    "temperature", "condition_on_previous_text",
)

# Formats whose contents depend on word_timestamps. A .txt transcript is one
# line per segment regardless of timestamp mode, so flipping --timestamps must
# not invalidate an existing .txt.
TIMESTAMP_SENSITIVE_FORMATS = frozenset({"srt", "tsv", "json"})

_FINGERPRINT_CACHE: dict[tuple, str] = {}


def _manifest_path(stem: str, output_dir: Path) -> Path:
    return output_dir / f".{stem}.manifest.json"


def source_fingerprint(audio_path: Path) -> str:
    """SHA-256 of the audio file's contents.

    Name and mtime are not enough: replacing an episode with different audio
    under the same filename must invalidate its transcript. Hashing costs a
    sequential read, which is negligible beside decoding the same audio.
    Results are memoised per (path, size, mtime) for the life of the process.
    """
    st = audio_path.stat()
    key = (str(audio_path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _FINGERPRINT_CACHE.get(key)
    if cached is not None:
        return cached

    digest = hashlib.sha256()
    with open(audio_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _FINGERPRINT_CACHE[key] = value
    return value


def settings_fingerprint(cfg: dict, fmt: str) -> str:
    """Stable hash of the settings that affect this particular format."""
    relevant = {k: cfg.get(k) for k in DECODE_KEYS}
    if fmt in TIMESTAMP_SENSITIVE_FORMATS:
        relevant["word_timestamps"] = cfg.get("word_timestamps")
    payload = json.dumps(relevant, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_manifest(stem: str, output_dir: Path) -> dict:
    """Load a manifest, returning {} when absent, unreadable, or legacy."""
    path = _manifest_path(stem, output_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
        return {}
    if not isinstance(data.get("outputs"), dict):
        return {}
    return data


def outputs_complete(audio_path: Path, output_dir: Path, formats: list[str],
                     cfg: dict) -> bool:
    """Return True only if every requested format is present AND current.

    "Current" means the file on disk was produced from this exact audio
    content, with the settings now in effect, for that specific format.
    Anything else — a missing file, a replaced input, a changed model, beam
    size, temperature, or (for timestamped formats) a changed timestamp
    mode — reports incomplete so the file is transcribed again.
    """
    stem = audio_path.stem

    if not all((output_dir / f"{stem}.{fmt}").is_file() for fmt in formats):
        return False

    manifest = read_manifest(stem, output_dir)
    if not manifest:
        # No manifest, or one written by an older version whose provenance
        # cannot be trusted. Re-transcribe rather than return unknown output.
        return False

    if manifest.get("source") != source_fingerprint(audio_path):
        return False

    recorded = manifest["outputs"]
    return all(
        recorded.get(fmt) == settings_fingerprint(cfg, fmt) for fmt in formats
    )


def write_manifest(audio_path: Path, output_dir: Path, formats: list[str],
                   cfg: dict):
    """Record which settings produced which formats, per source file.

    Entries for formats written by earlier runs are preserved so that, e.g.,
    generating an SRT today does not discard the record of yesterday's TXT.
    If the source audio has changed, every previous entry is dropped.
    """
    stem = audio_path.stem
    fingerprint = source_fingerprint(audio_path)

    existing = read_manifest(stem, output_dir)
    outputs: dict[str, str] = {}
    if existing.get("source") == fingerprint:
        outputs = {
            fmt: value for fmt, value in existing["outputs"].items()
            if isinstance(value, str) and (output_dir / f"{stem}.{fmt}").is_file()
        }

    for fmt in formats:
        outputs[fmt] = settings_fingerprint(cfg, fmt)

    payload = {
        "version": MANIFEST_VERSION,
        "source": fingerprint,
        "source_name": audio_path.name,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "settings": {k: cfg.get(k) for k in DECODE_KEYS},
        "word_timestamps": cfg.get("word_timestamps"),
        "outputs": outputs,
    }

    path = _manifest_path(stem, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)

    # Remove the v1 marker so a downgrade cannot resurrect its weaker check.
    legacy = output_dir / f".{stem}.manifest"
    if legacy.is_file():
        try:
            legacy.unlink()
        except OSError:
            pass


def check_stem_collision(files: list[Path]) -> dict[str, list[Path]]:
    """Detect files that share the same stem (e.g. episode.mp3 + episode.wav)."""
    stems: dict[str, list[Path]] = {}
    for f in files:
        stems.setdefault(f.stem, []).append(f)
    return {s: ps for s, ps in stems.items() if len(ps) > 1}


def parse_args():
    p = argparse.ArgumentParser(
        description="Batch-transcribe audio files with Whisper (single model load)"
    )
    p.add_argument("input_dir", type=Path, nargs="?", default=None,
                   help="Directory containing audio files (default: input_dir from config)")
    p.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="Directory for output files (default: from config)")
    p.add_argument("-f", "--format", nargs="+",
                   choices=["txt", "srt", "tsv", "json", "all"],
                   default=["txt", "srt"],
                   help="Output format(s). 'all' = txt+srt+tsv+json")
    p.add_argument("-m", "--model", default=None,
                   help="Whisper model name override")
    p.add_argument("--cpu", action="store_true",
                   help="Force CPU even if CUDA is available")
    p.add_argument("--no-fp16", action="store_true",
                   help="Disable half-precision")
    p.add_argument("--beam-size", type=int, default=None)
    p.add_argument("--timestamps", action="store_true",
                   help="Enable word-level timestamps")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print each segment with its timing as it is decoded")
    p.add_argument("--config", type=Path, default=None,
                   help="Path to a YAML config file")
    p.add_argument("--force", action="store_true",
                   help="Re-transcribe even if outputs already exist")
    return p.parse_args()


def diagnose_failure(exc: BaseException) -> str | None:
    """Turn a low-level failure into something actionable.

    The errors that actually occur on an 8 GB Orin are memory pressure and
    architecture mismatches, and both surface as opaque runtime errors. This
    maps the recognisable ones onto the setting that fixes them.
    """
    text = f"{type(exc).__name__}: {exc}".lower()

    if "out of memory" in text or "cuda oom" in text or isinstance(exc, MemoryError):
        return ("This is a memory failure. The Orin Nano shares 8 GB between "
                "CPU and GPU, and a desktop session leaves ~6 GB. Try, in "
                "order: --beam-size 1, a smaller model (-m base.en), then "
                "--cpu. Closing the desktop session frees the most.")

    if "no kernel image" in text:
        return ("The installed torch has no kernels for this GPU. Reinstall "
                "with: FORCE_TORCH_REINSTALL=1 sudo -E ./01_setup.sh")

    if "nvml" in text or "nvmapmem" in text or "cudacachingallocator" in text:
        return ("This is a driver/allocator level failure, not a bug in the "
                "transcript code. Check free memory with 'free -h' and "
                "'tegrastats', confirm no other CUDA process is running, and "
                "verify the install with: whispertranscribectl health")

    if "ffmpeg" in text or "loading audio" in text:
        return ("Audio could not be decoded. Check the file plays: "
                f"ffprobe <file>. Re-encode with: "
                "ffmpeg -i <in> -ac 1 -ar 16000 -c:a pcm_s16le <out>.wav")

    return None


def main():
    args = parse_args()

    # Load config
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

    validate_config(cfg)

    # Resolve directories
    input_dir = args.input_dir or resolve_dir(cfg["input_dir"])
    output_dir = args.output_dir or resolve_dir(cfg["output_dir"])

    if not input_dir.is_dir():
        print(f"Error: input directory not found — {input_dir}", file=sys.stderr)
        sys.exit(1)

    formats = args.format
    if "all" in formats:
        formats = ["txt", "srt", "tsv", "json"]

    # Discover files
    files = find_audio_files(input_dir)
    if not files:
        log(f"No audio files found in {input_dir}")
        sys.exit(0)

    # Warn about stem collisions
    collisions = check_stem_collision(files)
    if collisions:
        log("ERROR: These files share the same stem and would overwrite "
            "each other's outputs:")
        for stem, paths in collisions.items():
            for p in paths:
                log(f"  {p.name}")
        log("Rename files to have unique stems, or process them into "
            "separate output directories with -o.")
        sys.exit(1)

    # Partition into pending vs already-done
    word_ts = cfg["word_timestamps"]
    pending = []
    skipped = []
    for f in files:
        if not args.force and outputs_complete(f, output_dir, formats, cfg):
            skipped.append(f)
        else:
            pending.append(f)

    total = len(files)
    log(f"Found {total} audio file(s) in {input_dir}")
    if skipped:
        log(f"Skipping {len(skipped)} already-complete file(s)  "
            f"(use --force to redo)")
    if not pending:
        log("Nothing to transcribe.")
        sys.exit(0)

    log(f"Will transcribe {len(pending)} file(s) → {output_dir}")
    log(f"Formats: {', '.join(formats)}")
    log(f"Config: model={cfg['model']}  device={cfg['device']}  "
        f"fp16={cfg['fp16']}  beam={cfg['beam_size']}  "
        f"word_timestamps={word_ts}")
    print()

    # Load model ONCE. A failure here kills the whole run, so it is reported
    # explicitly rather than dying with a bare traceback and exit code 1.
    try:
        model, device, use_fp16 = load_model(cfg)
    except Exception as e:
        log(f"FATAL: could not load model '{cfg['model']}' on {cfg['device']} "
            f"— {type(e).__name__}: {e}")
        traceback.print_exc()
        hint = diagnose_failure(e)
        if hint:
            log(hint)
        sys.stdout.flush()
        sys.exit(1)

    done = 0
    failed = 0
    start_all = time.time()

    for i, audio_path in enumerate(pending, 1):
        log(f"[{i}/{len(pending)}] {audio_path.name}")
        try:
            transcribe_file(
                audio_path, cfg, formats, output_dir,
                model=model, device=device, use_fp16=use_fp16,
            )
            write_manifest(audio_path, output_dir, formats, cfg)
            done += 1
        except Exception as e:
            # Print the whole traceback, not just str(e). A bare message like
            # "CUDA error" gives nothing to act on, and some failures (OOM in
            # particular) surface as an exception type whose str() is empty.
            log(f"FAILED: {audio_path.name} — {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()

            hint = diagnose_failure(e)
            if hint:
                log(hint)
            failed += 1
        print(flush=True)

    # Free model and GPU memory
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.time() - start_all
    print()
    log("═" * 52)
    log(f"Completed in {seconds_to_readable(elapsed)}")
    log(f"  ✓ Transcribed: {done}   ⊘ Skipped: {len(skipped)}   ✗ Failed: {failed}")
    log(f"  Outputs in: {output_dir}")
    log("═" * 52)

    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
