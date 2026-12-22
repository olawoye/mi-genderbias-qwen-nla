"""Drive path layout and overrides (simulates Colab via COLAB_RELEASE_TAG)."""
from pathlib import Path

import pytest

from mibias import config


def test_default_drive_layout(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    for v in ("MIBIAS_DRIVE_BASE", "MIBIAS_CACHE", "MIBIAS_RESULTS"):
        monkeypatch.delenv(v, raising=False)
    cfg = config.get_config(smoke=False)
    base = Path("/content/drive/MyDrive/Research/MI")
    assert cfg.cache_dir.parent == base / "mi-genderbias_cache"
    assert cfg.results_dir.parent == base / "mi-genderbias_results"


def test_drive_base_override(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    monkeypatch.setenv("MIBIAS_DRIVE_BASE", "Papers/2027")
    assert str(config.get_config(smoke=False).cache_dir).startswith("/content/drive/MyDrive/Papers/2027/")


def test_check_drive_base_refuses_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("MIBIAS_DRIVE_BASE", str(tmp_path / "typo"))
    with pytest.raises(FileNotFoundError):
        config.check_drive_base()
    monkeypatch.setenv("MIBIAS_DRIVE_BASE", str(tmp_path))
    assert config.check_drive_base() == tmp_path
