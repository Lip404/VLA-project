"""Shared test helpers.

The tests run on a plain CPU machine: no GPU, no simulator, no model weights.
Modules that import heavy libraries at the top (torch, transformers, robocasa,
...) are exercised through `stub_heavy_imports`, which swaps those libraries for
mocks for the duration of one test and then restores `sys.modules` exactly.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

# Libraries that are only installed on the GPU box. Mocked, never imported for real.
HEAVY_MODULES = [
    "torch", "transformers", "peft", "safetensors", "safetensors.torch", "datasets",
    "tqdm", "gymnasium", "robocasa", "robocasa.utils", "robocasa.utils.object_utils",
    "robocasa.utils.env_utils", "imageio", "imageio.v3", "gr00t",
]


@pytest.fixture
def stub_heavy_imports():
    """Replace the GPU-only libraries with mocks, and undo every import on exit."""
    saved = dict(sys.modules)
    for name in HEAVY_MODULES:
        sys.modules[name] = MagicMock(name=name)
    try:
        yield
    finally:
        for name in list(sys.modules):
            if name not in saved:
                del sys.modules[name]
        sys.modules.update(saved)
