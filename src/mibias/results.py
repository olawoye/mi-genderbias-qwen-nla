"""Write final results (JSON + PNG) to cfg.results_dir, atomically, with provenance."""
from __future__ import annotations

import datetime as dt
import io
import json
import subprocess
from pathlib import Path
from typing import Any

from .checkpoint import _dump_json, atomic_write_bytes
from .config import REPO_ROOT


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def provenance(cfg) -> dict:
    return {"model_id": cfg.model_id, "seed": cfg.seed, "dtype": cfg.dtype,
            "git_commit": git_commit(), "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def save_json(cfg, name: str, obj: Any) -> Path:
    p = Path(cfg.results_dir) / f"{name}.json"
    atomic_write_bytes(p, _dump_json({"meta": provenance(cfg), "data": obj}))
    return p


def load_json(cfg, name: str) -> Any:
    return json.loads((Path(cfg.results_dir) / f"{name}.json").read_text())["data"]


def save_fig(cfg, name: str, fig, dpi: int = 200) -> Path:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    p = Path(cfg.results_dir) / f"{name}.png"
    atomic_write_bytes(p, buf.getvalue())
    return p
