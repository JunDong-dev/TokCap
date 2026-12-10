"""Helper to register TokCap subpackages on sys.path and safely resolve runtime paths."""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBDIRS = ("models", "geometry", "multiperson")


def setup_paths():
    for sub in SUBDIRS:
        p = str(REPO_ROOT / "tokcap" / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    for env_key in ("TOKCAP_CAMERAHMR_REPO", "TOKCAP_MOGE_REPO", "TOKCAP_DPVO_REPO", "TOKCAP_GVHMR_REPO"):
        val = os.environ.get(env_key)
        if val and val not in sys.path:
            sys.path.insert(0, val)
    return REPO_ROOT


def env_path(key, default=None, required=False):
    val = os.environ.get(key) or default
    if not val:
        if required:
            raise RuntimeError(
                f"Missing required path: set environment variable {key} or pass the corresponding CLI flag."
            )
        return None
    return Path(val).expanduser()


def resolve_ckpt_path(cli_val, env_key, ckpt_dict=None, ckpt_key=None, ckpt_dir=None):
    """Resolve checkpoint path from CLI flag or env var (with safe relative fallback only)."""
    direct = cli_val or os.environ.get(env_key)
    if direct:
        return Path(direct).expanduser()
    if ckpt_dict and ckpt_key and ckpt_dict.get(ckpt_key):
        raw = Path(str(ckpt_dict[ckpt_key]))
        if not raw.is_absolute():
            for base in (ckpt_dir, REPO_ROOT, Path(".")):
                if base is not None and (Path(base) / raw).exists():
                    return Path(base) / raw
    raise RuntimeError(
        f"Missing required checkpoint path: set environment variable {env_key} or pass the corresponding CLI flag."
    )


def resolve_sequence_record(row, base_dir=None, required_keys=("T_w2c",)):
    """Load auxiliary sequence metadata from embedded fields or a relative/configured cache path."""
    import torch

    if all(k in row for k in required_keys):
        return row
    src = row.get("source_path")
    candidates = []
    if src:
        sp = Path(str(src))
        if sp.is_absolute():
            if sp.exists():
                candidates.append(sp)
        else:
            if base_dir is not None:
                candidates.append(Path(base_dir) / sp)
            data_root = os.environ.get("TOKCAP_DATA_ROOT")
            if data_root:
                candidates.append(Path(data_root).expanduser() / sp)
            candidates.append(REPO_ROOT / sp)
            candidates.append(sp)
        raw_dir = os.environ.get("TOKCAP_RAW_CACHE_DIR")
        if raw_dir:
            candidates.append(Path(raw_dir).expanduser() / sp.name)
    for cand in candidates:
        if cand.exists():
            return torch.load(cand, map_location="cpu", weights_only=False)
    return None
