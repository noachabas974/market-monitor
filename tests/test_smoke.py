"""Smoke tests for package layout."""

import importlib


def test_layers_importable() -> None:
    """Verify data, analytics, and app packages can be imported."""
    for mod in ("src.data", "src.analytics", "src.app"):
        assert importlib.import_module(mod) is not None
