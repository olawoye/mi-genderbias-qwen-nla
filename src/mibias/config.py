"""Single source of truth for model ids, layers and paths (Qwen + NLA repo)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DRIVE_ROOT = Path("/content/drive/MyDrive")

# ---------------------------------------------------------------------------
# WHERE THINGS GO ON GOOGLE DRIVE: edit this one line to reorganise.
# Relative to MyDrive. Override per notebook without editing code:
#   os.environ["MIBIAS_DRIVE_BASE"] = "Research/MI"   (before calling get_config())
DRIVE_BASE = "Research/MI"
PROJECT = "mi-genderbias"   # -> <DRIVE_BASE>/mi-genderbias_cache/, <DRIVE_BASE>/mi-genderbias_results/
# ---------------------------------------------------------------------------


def on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists()


def drive_base() -> Path:
    """Absolute Drive folder that holds this project's cache and results."""
    base = Path(os.environ.get("MIBIAS_DRIVE_BASE", DRIVE_BASE))
    return base if base.is_absolute() else DRIVE_ROOT / base


def check_drive_base() -> Path:
    """Fail loudly if the base folder is missing, instead of silently creating a typo'd folder."""
    base = drive_base()
    if not base.is_dir():
        raise FileNotFoundError(
            f"{base} does not exist. Create it in Google Drive, or set "
            f"os.environ['MIBIAS_DRIVE_BASE'] / edit DRIVE_BASE in config.py.")
    return base


def _drive_or_local(env_var: str, kind: str, model: str, local: Path) -> Path:
    """$env_var if set; else <drive_base>/<PROJECT>_<kind>/<model> on Colab; else repo-local."""
    env = os.environ.get(env_var)
    if env:
        return Path(env)
    return drive_base() / f"{PROJECT}_{kind}" / model if on_colab() else local


@dataclass(frozen=True)
class Config:
    # Target model
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    n_layers: int = 28
    d_model: int = 3584
    dtype: str = "bfloat16"

    # Tiny model with the same architecture family, for CPU smoke tests
    smoke_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # The released NLA reads the OUTPUT OF BLOCK 20 (= HF hidden_states[21]; our hooks: capture_resid(model, [20])).
    # Verified in the NLA training code (datagen hooks model.model.layers[20]).
    nla_layer: int = 20
    nla_av_id: str = "kitft/nla-qwen2.5-7b-L20-av"
    nla_ar_id: str = "kitft/nla-qwen2.5-7b-L20-ar"

    # Chosen from notebook 02 (activation patching), must be <= nla_layer (block index); None until then.
    steer_layer: int | None = None
    # Layers swept in notebook 04: <= 20 are NLA-visible; 21, 23 are behaviour-optimal (before the layer-25 hand-off).
    steer_layers: tuple = (10, 14, 17, 20, 21, 23)

    seed: int = 0
    # Checkpoints + results go to Drive on Colab. `checkpoint.export_results` copies the
    # final JSON/PNGs into the repo's results/ folder for committing.
    results_dir: Path = field(default_factory=lambda: _drive_or_local("MIBIAS_RESULTS", "results", "qwen", REPO_ROOT / "results"))
    cache_dir: Path = field(default_factory=lambda: _drive_or_local("MIBIAS_CACHE", "cache", "qwen", REPO_ROOT / ".cache"))


def get_config(smoke: bool | None = None) -> Config:
    """smoke=True (or env MIBIAS_SMOKE=1) swaps in the tiny model for local tests."""
    cfg = Config()
    if smoke is None:
        smoke = os.environ.get("MIBIAS_SMOKE") == "1"
    if smoke:
        from dataclasses import replace
        cfg = replace(cfg, model_id=cfg.smoke_model_id, n_layers=24, d_model=896,
                      nla_layer=16, cache_dir=REPO_ROOT / ".cache" / "smoke",
                      results_dir=REPO_ROOT / ".cache" / "smoke_results")
    return cfg
