#!/usr/bin/env python3
"""
04_tests.py — Automated test suite for Whisper-Jetson
=====================================================
Tests pure logic (config validation, writers, completion detection) without
requiring a GPU. Safe to run anywhere Python 3.12 is available.

Usage:
    python3 04_tests.py            # run all tests
    python3 04_tests.py -v         # verbose

Exit: 0 = all passed, 1 = failures.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

# ── Stub torch/whisper so tests run without a GPU or the real packages ─────
if "torch" not in sys.modules:
    _torch = types.ModuleType("torch")
    _cuda = types.ModuleType("torch.cuda")
    _cuda.is_available = lambda: False
    _cuda.empty_cache = lambda: None
    _cuda.memory_allocated = lambda: 0
    _cuda.memory_reserved = lambda: 0
    _torch.cuda = _cuda
    sys.modules["torch"] = _torch
    sys.modules["torch.cuda"] = _cuda

if "whisper" not in sys.modules:
    _whisper = types.ModuleType("whisper")
    _whisper.__version__ = "test-stub"
    _whisper.available_models = lambda: [
        "tiny", "tiny.en", "base", "base.en", "small", "small.en",
        "medium", "medium.en", "large", "large-v2", "large-v3",
        "turbo", "large-v3-turbo",
    ]
    _whisper.load_model = lambda *a, **k: None
    _whisper.transcribe = lambda *a, **k: {"segments": []}
    sys.modules["whisper"] = _whisper

sys.path.insert(0, str(Path(__file__).parent))

from transcribe import (  # noqa: E402
    DEFAULTS, VALID_KEYS, get_valid_models, validate_config, load_config,
    format_timestamp, seconds_to_readable, sanitize_tsv, collapse_newlines,
    write_txt, write_srt, write_tsv, write_json, _atomic_write,
)
import batch_transcribe as bt  # noqa: E402


def base_cfg(**overrides) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(overrides)
    return cfg


class TestConfigValidation(unittest.TestCase):
    """validate_config must reject every malformed value."""

    def assert_rejected(self, **overrides):
        with self.assertRaises(SystemExit):
            validate_config(base_cfg(**overrides))

    def assert_accepted(self, **overrides):
        try:
            validate_config(base_cfg(**overrides))
        except SystemExit:
            self.fail(f"config wrongly rejected: {overrides}")

    def test_defaults_are_valid(self):
        self.assert_accepted()

    def test_rejects_unknown_model(self):
        self.assert_rejected(model="not-a-real-model")

    def test_accepts_all_whisper_models(self):
        for m in get_valid_models():
            self.assert_accepted(model=m)

    def test_rejects_invalid_device(self):
        self.assert_rejected(device="tpu")
        self.assert_rejected(device="CUDA")  # case-sensitive

    def test_rejects_nonpositive_beam_size(self):
        self.assert_rejected(beam_size=0)
        self.assert_rejected(beam_size=-1)

    def test_rejects_bool_as_beam_size(self):
        # bool is a subclass of int — must be caught explicitly
        self.assert_rejected(beam_size=True)
        self.assert_rejected(best_of=False)

    def test_rejects_string_as_bool(self):
        self.assert_rejected(fp16="true")
        self.assert_rejected(word_timestamps="false")
        self.assert_rejected(condition_on_previous_text="yes")
        self.assert_rejected(verbose="yes")

    def test_verbose_accepts_bools_only(self):
        self.assert_accepted(verbose=True)
        self.assert_accepted(verbose=False)
        self.assert_rejected(verbose=1)
        self.assert_rejected(verbose="true")
        self.assert_rejected(verbose=1)

    def test_verbose_accepts_bools(self):
        self.assert_accepted(verbose=True)
        self.assert_accepted(verbose=False)

    def test_rejects_empty_temperature(self):
        self.assert_rejected(temperature=[])

    def test_rejects_nonnumeric_temperature(self):
        self.assert_rejected(temperature=["hot"])
        self.assert_rejected(temperature=[0.0, True])
        self.assert_rejected(temperature="0.5")

    def test_rejects_non_string_model(self):
        # Membership tests on unhashable values used to raise TypeError
        self.assert_rejected(model=[])
        self.assert_rejected(model={"name": "small.en"})
        self.assert_rejected(model=None)

    def test_rejects_non_string_device(self):
        self.assert_rejected(device={})
        self.assert_rejected(device=["cuda"])
        self.assert_rejected(device=None)

    def test_rejects_null_or_empty_directories(self):
        self.assert_rejected(model_dir=None)
        self.assert_rejected(output_dir=None)
        self.assert_rejected(output_dir="")
        self.assert_rejected(output_dir="   ")
        self.assert_rejected(model_dir=42)

    def test_accepts_path_objects_for_directories(self):
        self.assert_accepted(output_dir=Path("/tmp/out"),
                             model_dir=Path("/tmp/models"))

    def test_scalar_temperature_normalized_to_list(self):
        cfg = base_cfg(temperature=0.4)
        validate_config(cfg)
        self.assertEqual(cfg["temperature"], [0.4])


class TestConfigLoading(unittest.TestCase):
    """load_config must fail loudly on malformed input."""

    def test_malformed_yaml_exits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("model: [unclosed\n  bracket: :::\n")
            with self.assertRaises(SystemExit):
                load_config(p)

    def test_non_mapping_yaml_exits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "list.yaml"
            p.write_text("- one\n- two\n")
            with self.assertRaises(SystemExit):
                load_config(p)

    def test_empty_yaml_uses_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.yaml"
            p.write_text("")
            cfg = load_config(p)
            self.assertEqual(cfg["model"], DEFAULTS["model"])

    def test_valid_yaml_overrides_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "good.yaml"
            p.write_text("model: base.en\nbeam_size: 1\n")
            cfg = load_config(p)
            self.assertEqual(cfg["model"], "base.en")
            self.assertEqual(cfg["beam_size"], 1)

    def test_unknown_keys_ignored_not_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "extra.yaml"
            p.write_text("model: base.en\nnonsense_key: 42\n")
            cfg = load_config(p)
            self.assertEqual(cfg["model"], "base.en")
            self.assertNotIn("nonsense_key", cfg)

    def test_missing_pyyaml_exits_cleanly(self):
        """Without PyYAML the old code raised UnboundLocalError from its own
        except clause. It must report the missing dependency instead."""
        import transcribe as tr
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text("model: base.en\n")
            saved = tr.yaml
            tr.yaml = None
            try:
                with self.assertRaises(SystemExit):
                    tr.load_config(p)
            finally:
                tr.yaml = saved

    def test_all_default_keys_are_valid_keys(self):
        self.assertEqual(set(DEFAULTS.keys()), VALID_KEYS)


class TestFormatting(unittest.TestCase):

    def test_srt_timestamp_format(self):
        self.assertEqual(format_timestamp(0), "00:00:00,000")
        self.assertEqual(format_timestamp(1.5), "00:00:01,500")
        self.assertEqual(format_timestamp(61.25), "00:01:01,250")
        self.assertEqual(format_timestamp(3661.001), "01:01:01,001")

    def test_readable_duration(self):
        self.assertEqual(seconds_to_readable(45), "0m 45s")
        self.assertEqual(seconds_to_readable(125), "2m 5s")
        self.assertEqual(seconds_to_readable(3725), "1h 2m 5s")

    def test_collapse_newlines_keeps_one_line(self):
        self.assertEqual(collapse_newlines(" Tab\there and\nnewline. "),
                         "Tab here and newline.")
        self.assertEqual(collapse_newlines("a\r\nb"), "a b")
        self.assertNotIn("\n", collapse_newlines("x\ny\nz"))

    def test_tsv_sanitization_removes_structure_breakers(self):
        self.assertEqual(sanitize_tsv("a\tb"), "a b")
        self.assertEqual(sanitize_tsv("a\nb"), "a b")
        self.assertEqual(sanitize_tsv("a\r\nb"), "a b")
        self.assertNotIn("\t", sanitize_tsv("col1\tcol2\tcol3"))


class TestWriters(unittest.TestCase):

    SEGMENTS = [
        {"start": 0.0, "end": 2.5, "text": " Hello world.",
         "words": [{"start": 0.0, "end": 1.0, "word": " Hello"},
                   {"start": 1.0, "end": 2.5, "word": " world."}]},
        {"start": 2.5, "end": 5.0, "text": " Tab\there and\nnewline.",
         "words": [{"start": 2.5, "end": 5.0, "word": " Tab\there"}]},
    ]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_txt_one_line_per_segment(self):
        p = self.d / "o.txt"
        write_txt(self.SEGMENTS, p)
        self.assertEqual(len(p.read_text(encoding="utf-8").strip().splitlines()), 2)

    def test_srt_has_no_stray_newlines_in_cue_text(self):
        p = self.d / "clean.srt"
        write_srt(self.SEGMENTS, p, word_ts=False)
        blocks = [b for b in p.read_text(encoding="utf-8").split("\n\n") if b.strip()]
        self.assertEqual(len(blocks), 2)
        for b in blocks:
            self.assertEqual(len(b.strip().splitlines()), 3)

    def test_srt_segment_mode_entry_count(self):
        p = self.d / "o.srt"
        write_srt(self.SEGMENTS, p, word_ts=False)
        body = p.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:02,500", body)
        self.assertEqual(body.count(" --> "), 2)

    def test_srt_word_mode_has_more_entries(self):
        p = self.d / "w.srt"
        write_srt(self.SEGMENTS, p, word_ts=True)
        self.assertEqual(p.read_text(encoding="utf-8").count(" --> "), 3)

    def test_tsv_columns_never_break(self):
        p = self.d / "o.tsv"
        write_tsv(self.SEGMENTS, p)
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(lines[0], "start\tend\ttext")
        for line in lines[1:]:
            self.assertEqual(len(line.split("\t")), 3)

    def test_json_roundtrips(self):
        p = self.d / "o.json"
        write_json({"segments": self.SEGMENTS, "text": "x"}, p)
        self.assertEqual(len(json.loads(p.read_text(encoding="utf-8"))["segments"]), 2)

    def test_output_is_utf8(self):
        p = self.d / "u.txt"
        write_txt([{"start": 0, "end": 1, "text": "café — naïve 日本語"}], p)
        self.assertIn("café", p.read_text(encoding="utf-8"))

    def test_atomic_write_leaves_no_temp_on_failure(self):
        p = self.d / "fail.txt"

        def boom(f):
            f.write("partial")
            raise RuntimeError("simulated failure")

        with self.assertRaises(RuntimeError):
            _atomic_write(p, boom)
        self.assertFalse(p.exists(), "no partial file should remain")
        self.assertEqual(list(self.d.glob("*.tmp")), [], "temp file must be cleaned up")

    def test_atomic_write_creates_parent_dirs(self):
        p = self.d / "nested" / "deep" / "o.txt"
        write_txt([{"start": 0, "end": 1, "text": "hi"}], p)
        self.assertTrue(p.exists())


class TestBatchCompletion(unittest.TestCase):
    """Resume logic must never return a transcript that no longer matches
    the audio, the settings, or the requested format."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.out = self.d / "out"
        self.out.mkdir()
        self.audio = self.d / "ep.mp3"
        self.audio.write_bytes(b"original audio bytes")

    def tearDown(self):
        self._tmp.cleanup()

    def outputs(self, *formats):
        for fmt in formats:
            (self.out / f"ep.{fmt}").write_text("x")

    def complete(self, formats, cfg):
        return bt.outputs_complete(self.audio, self.out, formats, cfg)

    def record(self, formats, cfg):
        bt.write_manifest(self.audio, self.out, formats, cfg)

    def test_incomplete_when_a_format_is_missing(self):
        self.outputs("txt")
        self.record(["txt", "srt"], base_cfg())
        self.assertFalse(self.complete(["txt", "srt"], base_cfg()))

    def test_complete_when_all_formats_present_and_recorded(self):
        self.outputs("txt", "srt")
        self.record(["txt", "srt"], base_cfg())
        self.assertTrue(self.complete(["txt", "srt"], base_cfg()))

    def test_outputs_without_manifest_are_incomplete(self):
        # Provenance unknown — re-transcribe rather than trust the files.
        self.outputs("txt", "srt")
        self.assertFalse(self.complete(["txt", "srt"], base_cfg()))

    def test_legacy_v1_manifest_is_not_trusted(self):
        self.outputs("txt", "srt")
        (self.out / ".ep.manifest").write_text("word_timestamps=false\n")
        self.assertFalse(self.complete(["txt", "srt"], base_cfg()))

    def test_corrupt_manifest_is_not_trusted(self):
        self.outputs("txt", "srt")
        self.record(["txt", "srt"], base_cfg())
        (self.out / ".ep.manifest.json").write_text("{not json")
        self.assertFalse(self.complete(["txt", "srt"], base_cfg()))

    # ── source fingerprinting ──────────────────────────────────────────────
    def test_replaced_audio_forces_redo(self):
        self.outputs("txt", "srt")
        self.record(["txt", "srt"], base_cfg())
        self.audio.write_bytes(b"completely different audio")
        self.assertFalse(self.complete(["txt", "srt"], base_cfg()))

    def test_identical_audio_rewritten_still_skips(self):
        # Same bytes, new mtime: content is what matters, not the timestamp.
        self.outputs("txt")
        self.record(["txt"], base_cfg())
        self.audio.write_bytes(b"original audio bytes")
        self.assertTrue(self.complete(["txt"], base_cfg()))

    # ── decode settings ────────────────────────────────────────────────────
    def test_changed_model_forces_redo(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg(model="small.en"))
        self.assertFalse(self.complete(["txt"], base_cfg(model="base.en")))

    def test_changed_beam_size_forces_redo(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg(beam_size=3))
        self.assertFalse(self.complete(["txt"], base_cfg(beam_size=5)))

    def test_changed_temperature_forces_redo(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg(temperature=[0.0]))
        self.assertFalse(self.complete(["txt"], base_cfg(temperature=[0.0, 0.4])))

    def test_changed_context_setting_forces_redo(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg(condition_on_previous_text=True))
        self.assertFalse(
            self.complete(["txt"], base_cfg(condition_on_previous_text=False)))

    def test_changed_device_or_precision_forces_redo(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg(device="cuda", fp16=True))
        self.assertFalse(self.complete(["txt"], base_cfg(device="cpu", fp16=True)))
        self.assertFalse(self.complete(["txt"], base_cfg(device="cuda", fp16=False)))

    # ── per-format metadata ────────────────────────────────────────────────
    def test_timestamp_mode_change_forces_redo_of_srt(self):
        self.outputs("srt")
        self.record(["srt"], base_cfg(word_timestamps=False))
        self.assertFalse(self.complete(["srt"], base_cfg(word_timestamps=True)))

    def test_timestamp_mode_does_not_affect_txt(self):
        # A .txt is one line per segment either way.
        self.outputs("txt")
        self.record(["txt"], base_cfg(word_timestamps=False))
        self.assertTrue(self.complete(["txt"], base_cfg(word_timestamps=True)))

    def test_txt_run_does_not_validate_a_stale_srt(self):
        """The v1 regression: a shared manifest let a TXT run mark an
        old segment-level SRT as word-level complete."""
        self.outputs("srt")
        self.record(["srt"], base_cfg(word_timestamps=False))   # segment SRT
        self.outputs("txt")
        self.record(["txt"], base_cfg(word_timestamps=True))    # TXT with --timestamps
        self.assertFalse(self.complete(["srt"], base_cfg(word_timestamps=True)))

    def test_manifest_retains_formats_from_earlier_runs(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg())
        self.outputs("srt")
        self.record(["srt"], base_cfg())
        self.assertTrue(self.complete(["txt", "srt"], base_cfg()))

    def test_manifest_drops_stale_entries_when_source_changes(self):
        self.outputs("txt")
        self.record(["txt"], base_cfg())
        self.audio.write_bytes(b"new audio entirely")
        self.outputs("srt")
        self.record(["srt"], base_cfg())
        data = json.loads((self.out / ".ep.manifest.json").read_text())
        self.assertEqual(list(data["outputs"]), ["srt"])

    def test_manifest_removes_legacy_marker(self):
        legacy = self.out / ".ep.manifest"
        legacy.write_text("word_timestamps=false\n")
        self.outputs("txt")
        self.record(["txt"], base_cfg())
        self.assertFalse(legacy.exists())

    def test_verbose_does_not_invalidate_outputs(self):
        """verbose only changes what is printed, never what is written, so
        toggling it must not force a re-transcription."""
        self.outputs("txt", "srt")
        self.record(["txt", "srt"], base_cfg(verbose=False))
        self.assertTrue(self.complete(["txt", "srt"], base_cfg(verbose=True)))

    def test_fingerprints_are_stable_across_calls(self):
        cfg = base_cfg()
        self.assertEqual(bt.settings_fingerprint(cfg, "srt"),
                         bt.settings_fingerprint(dict(cfg), "srt"))
        self.assertEqual(bt.source_fingerprint(self.audio),
                         hashlib.sha256(b"original audio bytes").hexdigest())


class TestFailureDiagnosis(unittest.TestCase):
    """A failed run must say something the user can act on."""

    def test_oom_is_recognised(self):
        msg = bt.diagnose_failure(
            RuntimeError("CUDA out of memory. Tried to allocate 1.20 GiB"))
        self.assertIsNotNone(msg)
        self.assertIn("beam-size", msg)

    def test_memoryerror_is_recognised(self):
        self.assertIsNotNone(bt.diagnose_failure(MemoryError()))

    def test_wrong_arch_wheel_is_recognised(self):
        msg = bt.diagnose_failure(
            RuntimeError("no kernel image is available for execution"))
        self.assertIn("FORCE_TORCH_REINSTALL", msg)

    def test_driver_level_failure_is_recognised(self):
        msg = bt.diagnose_failure(RuntimeError(
            "NVML_SUCCESS == r INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp"))
        self.assertIn("health", msg)

    def test_unknown_error_gets_no_invented_advice(self):
        self.assertIsNone(bt.diagnose_failure(ValueError("something else")))


class TestBatchDiscovery(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_stem_collision_detected(self):
        files = [Path("a/ep.mp3"), Path("a/ep.wav"), Path("a/other.mp3")]
        collisions = bt.check_stem_collision(files)
        self.assertIn("ep", collisions)
        self.assertNotIn("other", collisions)
        self.assertEqual(len(collisions["ep"]), 2)

    def test_no_false_collision(self):
        files = [Path("a/ep1.mp3"), Path("a/ep2.mp3")]
        self.assertEqual(bt.check_stem_collision(files), {})

    def test_audio_discovery_filters_and_sorts(self):
        for n in ["b.mp3", "a.wav", "notes.txt", "c.M4A", "img.png"]:
            (self.d / n).write_text("x")
        found = [f.name for f in bt.find_audio_files(self.d)]
        self.assertEqual(found, ["a.wav", "b.mp3", "c.M4A"])

    def test_all_audio_extensions_recognized(self):
        for ext in bt.AUDIO_EXTENSIONS:
            (self.d / f"track{ext}").write_text("x")
        self.assertEqual(len(bt.find_audio_files(self.d)), len(bt.AUDIO_EXTENSIONS))


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    verbosity = 2 if "-v" in sys.argv else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)

    print()
    print("=" * 56)
    if result.wasSuccessful():
        print(f"  All {result.testsRun} tests passed.")
        print("=" * 56)
        return 0
    print(f"  {result.testsRun} run, "
          f"{len(result.failures)} failed, {len(result.errors)} errored.")
    print("=" * 56)
    return 1


if __name__ == "__main__":
    sys.exit(main())
