"""jsonl round-trip and path resolution."""

from __future__ import annotations

from vla import paths
from vla.data.jsonl_io import read_jsonl, write_jsonl


def test_jsonl_round_trip_keeps_unicode_and_creates_dirs(tmp_path):
    target = tmp_path / "a" / "b" / "x.jsonl"
    write_jsonl(target, [{"k": "抓取"}, {"k": 2}])
    write_jsonl(target, [{"k": 3}], append=True)
    assert read_jsonl(target) == [{"k": "抓取"}, {"k": 2}, {"k": 3}]


def test_read_jsonl_skips_blank_and_invalid_lines(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"a": 1}\n\nnot json\n{"b": 2}\n', encoding="utf-8")
    assert read_jsonl(f) == [{"a": 1}, {"b": 2}]


def test_catalog_path_is_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert str(paths.atomic_instruction_catalog()).endswith("configs/atomic_instruction_catalog.json")
    assert paths.REPO_ROOT.joinpath("configs", "atomic_instruction_catalog.json").exists()


def test_gr00t_ckpt_env_override(monkeypatch):
    monkeypatch.setenv("GR00T_CKPT", "/somewhere/ckpt")
    assert str(paths.gr00t_ckpt()) == "/somewhere/ckpt"
