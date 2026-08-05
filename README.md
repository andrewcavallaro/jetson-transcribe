# Whisper on Jetson Orin Nano Super 8 GB

Transcribe NotebookLM podcast MP3s to text with OpenAI Whisper `small.en`, GPU-accelerated on the Orin's integrated sm_87 GPU.

## Scope: JetPack 7.x only

| Component | Required |
|---|---|
| JetPack | 7.x (L4T R39) |
| OS | Ubuntu 24.04 |
| CUDA | 13.2 |
| Python | 3.12 |
| GPU | Orin, compute capability 8.7 (sm_87) |
| PyTorch | `2.12.0+cu132` (pinned) |

**JetPack 5 and 6 are not supported.** They need different wheels from different indexes (`pypi.jetson-ai-lab.io/jp6/cu126` for JP6, NVIDIA redist for JP5) and a different CUDA stack. Installing the cu132 wheel there produces a torch that reports CUDA available and then dies at the first kernel launch. Rather than ship a path that fails that way, `01_setup.sh` refuses to run and tells you where to look.

## Contents

| File | Purpose |
|---|---|
| `01_setup.sh` | Setup. Runs as your user, installs into this folder only. Gates on JetPack 7 / Python 3.12 / CUDA 13.x / Orin sm_87, verifies the NVIDIA keyring package by SHA-256 before installing it, creates an isolated venv, installs pinned torch, verifies with a real GPU kernel launch. Preserves an existing `config.yaml` on rerun. |
| `02_healthcheck.sh` | Post-install verification, including that torch resolves inside the venv and runs a real matmul. Exits nonzero on any failure. |
| `03_smoke_test.sh` | Runs the unit suite, then an end-to-end transcription, a batch skip-detection check, and a stale-input check. Every command's exit status is inspected. |
| `04_tests.py` | 65 unit tests covering config validation, YAML loading, output writers, atomic writes, and batch completion/provenance logic. No GPU required. |
| `transcribe.py` | Single-file transcription engine. |
| `batch_transcribe.py` | Batch processor — one model load for the whole directory. |
| `config.yaml` | Tuning knobs with documented type constraints. |
| `monitor_gpu.sh` | Live GPU / RAM / thermal monitor. |
| `whispertranscribectl` | Single entry point. Runs from this folder; wraps the venv, CUDA paths, and tmux. |

## Quick start

Everything lives in one folder. Nothing is written to `/opt`, `/usr`, or
anywhere else on the system — deleting the folder removes the install.

```bash
scp -r jetson-whisper/ user@jetson-ip:~/whisper
ssh user@jetson-ip
cd ~/whisper && chmod +x *.sh whispertranscribectl

./01_setup.sh                    # run as YOUR user, not with sudo

./whispertranscribectl health    # exit 0 = ready
./whispertranscribectl smoke     # unit tests + end-to-end

cp ~/lectures/*.m4a input/
./whispertranscribectl start     # runs in tmux; survives disconnection
./whispertranscribectl status    # how far along
```

Do not run setup with `sudo`. It refuses, because a root-owned venv and
root-owned transcripts inside your own folder are a permissions problem waiting
to happen. The script calls `sudo` itself for the few system packages it needs
(ffmpeg, tmux, the CUDA runtime libraries) and only when they are missing — on
a machine that already has them, setup needs no privileges at all.

## Layout

```
~/whisper/                  ← the entire install, one folder
├── 01_setup.sh             ← run this once
├── whispertranscribectl    ← the command you use afterwards
├── transcribe.py  batch_transcribe.py  02_healthcheck.sh  03_smoke_test.sh
├── 04_tests.py  monitor_gpu.sh  config.yaml
├── venv/                   # isolated environment (no system site-packages)
├── models/                 # cached Whisper weights (~461 MB)
├── input/                  # drop audio here
├── output/                 # transcripts (+ hidden .*.manifest.json)
├── logs/                   # setup and run logs
├── env.sh                  # optional: CUDA paths + venv activation
└── requirements.lock       # directly installable, index directives included
```

**The scripts run in place.** There is no second copy installed elsewhere, so
what you edit in this folder is exactly what executes. Edit `transcribe.py`
here and the next run uses it.

**Moving the folder is fine.** Paths in `config.yaml` are relative to the
folder, and `whispertranscribectl` locates everything from its own position.
After a move, re-run `./01_setup.sh` to refresh `env.sh` and the venv's
activation scripts — it skips the torch download and keeps your config, models,
and transcripts.

**To uninstall:** `rm -rf ~/whisper`. That is the whole procedure.

## Running the command from anywhere

By default you run `./whispertranscribectl` from the folder. If `~/.local/bin`
is on your `PATH`, setup also drops a **symlink** there — never a copy — so
`whispertranscribectl` works from any directory while still pointing at this
folder:

```bash
whispertranscribectl status      # from anywhere
```

Point the tool at a different install with `WHISPER_JETSON_HOME`, or run a
second session under another name with `WHISPER_TMUX_SESSION`.

## whispertranscribectl

| Command | What it does |
|---|---|
| `start [DIR] [ARGS…]` | Batch-transcribe in a **detached tmux session**. Extra arguments pass through to `batch_transcribe.py`. |
| `attach` | Attach to the running session. `Ctrl-b` then `d` detaches and leaves it running. |
| `stop` | Interrupt the run. Files already finished are kept and skipped on the next start. |
| `status` | Install state, torch/whisper versions, queue depth, live progress, last run's exit code. |
| `logs [-f]` | Show or follow the current run's log. |
| `run FILE [ARGS…]` | Transcribe one file in the foreground. |
| `batch [ARGS…]` | Batch run in this terminal instead of tmux. |
| `config show \| edit \| check \| path` | View or edit `config.yaml`; `check` validates it through the same code the transcribers use. |
| `doctor` | Fast local checks (imports, CUDA, ffmpeg, tmux, permissions, disk). |
| `health` / `test` / `smoke` | Full health check / unit suite / end-to-end test. |
| `gpu` | Live GPU, RAM, and thermal monitor. |
| `shell` | Subshell with the venv and CUDA paths active. |

**Why tmux.** A long batch is measured in hours, and an SSH drop would otherwise
kill it. `start` launches the run inside a detached tmux session, so the work
continues whether or not you stay connected — close the laptop, reattach later.
The log is written to `logs/` at the same time, so `logs -f`
works without attaching at all.

**Interrupting is safe.** `stop` sends Ctrl-C. Because a manifest is written
after each file completes, only the file being decoded at that moment is lost;
everything already finished is recorded and skipped when you start again.

Point the tooling at a different install with `WHISPER_JETSON_HOME`, or run a
second session under a different name with `WHISPER_TMUX_SESSION`.

## Why the installer is strict

JetPack 7.2 has several failure modes that produce a working-looking install that breaks later. The setup script handles each explicitly:

**CUDA is installed but not on PATH.** A fresh flash ships CUDA 13.2 without setting `CUDA_HOME`, `PATH`, or `LD_LIBRARY_PATH`. Torch then fails at runtime. Setup locates the toolkit, exports it, and writes `env.sh` in the project folder. `whispertranscribectl` sets the same variables itself, so sourcing it is optional.

**NVPL and cuDSS are missing.** The cu132 wheel links against them for CPU BLAS/LAPACK and sparse solving. Without them, `import torch` fails on a missing `lib*.so` before CUDA is reached. Setup adds NVIDIA's CUDA repo for Ubuntu 24.04 and installs both.

**`--extra-index-url` lets PyPI win.** pip gives extra indexes no priority, so a generic aarch64 build without sm_87 kernels can be selected. Setup uses `--index-url` with a pinned version, making cu132 the sole source for torch.

**`torch.cuda.is_available()` is not proof.** Wrong-architecture wheels return `True` and fail on the first real operation with "no kernel image is available for execution on the device". Setup and healthcheck both run an actual matmul with `torch.cuda.synchronize()`.

**A system torch can shadow the venv.** The venv is created without `--system-site-packages`, and setup verifies `torch.__file__` resolves under the venv directory. If it doesn't, setup stops with instructions rather than looping on reruns it cannot fix.

References: [NVIDIA forum: PyTorch on JetPack 7.2](https://forums.developer.nvidia.com/t/how-do-i-correctly-install-pytorch-on-jetpack-7-2/372773) · [JP7.2 field notes](https://github.com/iuliaferoli/jetson-jp7.2-install)

## Usage

```bash
whispertranscribectl run episode.mp3                   # txt + srt
whispertranscribectl run episode.mp3 --format all      # txt + srt + tsv + json
whispertranscribectl run episode.mp3 --timestamps      # per-word timing
whispertranscribectl run episode.mp3 --beam-size 1     # faster, slightly worse
whispertranscribectl run episode.mp3 --cpu             # no GPU
whispertranscribectl run episode.mp3 -v                # stream segments live

whispertranscribectl start                             # default input dir, in tmux
whispertranscribectl start /path/to/mp3s --format all
whispertranscribectl start --force                     # redo completed files
whispertranscribectl start --verbose                   # stream each segment to the log
whispertranscribectl batch --force                     # same, in the foreground
whispertranscribectl start -v                          # stream segments into the log
```

The underlying scripts remain directly callable if you prefer
(`source env.sh` first, then `python3 batch_transcribe.py …`).

Batch mode records provenance for every file in a hidden `.stem.manifest.json`, so an interrupted run resumes without redoing finished work and without ever handing back a transcript that no longer matches its input. A file is re-transcribed when any of the following changed since it was written:

- **The audio.** The manifest stores a SHA-256 of the file's contents, so replacing an episode under the same filename invalidates its transcript. Renaming or re-saving identical bytes does not.
- **A decode setting.** Model, device, fp16, beam size, best-of, temperature, and `condition_on_previous_text` are fingerprinted together.
- **The timestamp mode, per format.** Word-level timing changes SRT, TSV, and JSON, so switching `--timestamps` redoes those. A `.txt` is one line per segment either way and is left alone.

Completion is tracked per format, so `--format txt` followed by `--format all` transcribes once more to produce the missing SRT/TSV/JSON, and the earlier `.txt` record survives. Outputs with no manifest, a corrupt one, or one from an older layout are treated as incomplete and redone — provenance that cannot be verified is not trusted. `--force` redoes everything unconditionally. Files sharing a stem (`ep.mp3` + `ep.wav`) abort the run rather than overwrite each other.

## Memory budget

| Model | VRAM (fp16) | 8 GB Orin |
|---|---|---|
| tiny.en / base.en | ~1 GB | Yes |
| **small.en** | **~2 GB** | **Yes — recommended** |
| medium.en | ~5 GB | Headless only, close everything |
| large-v3 | ~10 GB | No |

Expect ~3–5× real-time with `small.en` at fp16, beam 3 — a 30-minute episode in roughly 6–10 minutes.

## Reproducibility

`requirements.lock` is directly installable: index directives are written inside the file, so pip resolves the `+cu132` build correctly.

```bash
source env.sh
pip install -r requirements.lock
```

To test a different torch build without editing the script:

```bash
TORCH_VERSION=2.12.1 ./01_setup.sh
```

## Troubleshooting

**"Unsupported JetPack version"** — This toolkit is JP7-only. Check with `cat /etc/nv_tegra_release` (expect R39) and `dpkg -l nvidia-jetpack`.

**"Python 3.12 is required"** — The cu132 wheels are cp312 builds. `sudo apt install python3.12 python3.12-venv python3.12-dev`.

**`ModuleNotFoundError: No module named 'pkg_resources'` while installing whisper** — openai-whisper is source-only, so pip builds it, and pip's isolated build environment always pulls the newest setuptools. Releases up to `20240930` have a `setup.py` that imports `pkg_resources`, which setuptools 81 deprecated and later versions removed. Setup pins `20250625`, which uses a `pyproject.toml` and does not import it; the API is unchanged. If you pin an older release, setup retries automatically with `--no-build-isolation` against `setuptools<81`.

**"GPU kernel launch failed"** — The wheel has no sm_87 kernels. Setup removes it automatically. (A GPU that is not sm_87 is refused earlier; `ALLOW_NON_ORIN_GPU=1` overrides that at your own risk.) Check what the index offers: `pip index versions torch --index-url https://download.pytorch.org/whl/cu132`, then retry with `TORCH_VERSION=<v> ./01_setup.sh`.

**"torch is being imported from OUTSIDE the virtual environment"** — A system-wide torch is shadowing it. `sudo pip uninstall torch`, then `rm -rf venv && ./01_setup.sh`.

**CUDA out of memory** — Close the browser, set `beam_size: 1`, or boot headless with `sudo systemctl set-default multi-user.target`. A failed run now prints the specific remedy for the error it hit.

**Slow (< 1× real-time)** — Probably on CPU. Check `python3 -c "import torch; print(torch.cuda.is_available())"` and run `sudo jetson_clocks`.

**Config rejected** — `beam_size`/`best_of` must be positive integers (not `true`); `fp16`, `word_timestamps`, `condition_on_previous_text` must be real booleans (not `"false"`); `temperature` must be a non-empty list of numbers.

## Unattended runs

`whispertranscribectl start` already runs the batch inside a detached tmux
session, so this needs no setup:

```bash
./whispertranscribectl start        # detached; safe to close SSH
./whispertranscribectl status       # progress
./whispertranscribectl logs -f      # follow without attaching
./whispertranscribectl attach       # Ctrl-b then d to detach again
```

## Updating the scripts

Replace the files in this folder. That is all — they run in place, so there is
no install step and nothing can fall out of date. Re-run `./01_setup.sh` only
if dependencies changed; it skips the torch download when the pinned build is
already present.
