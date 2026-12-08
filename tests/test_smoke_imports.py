"""Every module imports and every script answers --help, with GPU libraries stubbed.

Catches renamed/moved modules and broken imports, which are the usual refactor
breakage and which unit tests of single functions would not see.
"""

from __future__ import annotations

import importlib
import pkgutil
import runpy
import sys
from pathlib import Path

import pytest

import vla

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(
    p for pattern in ("scripts/*/*.py", "experiments/*/*.py") for p in ROOT.glob(pattern)
    if not p.name.startswith("_")
)
# Setup helpers that are not python CLIs with argparse.
SCRIPTS = [p for p in SCRIPTS if "setup" not in p.parts]


def _module_names():
    return [m.name for m in pkgutil.walk_packages(vla.__path__, "vla.")]


@pytest.mark.parametrize("name", _module_names())
def test_library_module_imports(name, stub_heavy_imports):
    importlib.import_module(name)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_script_help_exits_cleanly(script, stub_heavy_imports, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [script.name, "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
