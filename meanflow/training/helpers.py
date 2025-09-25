from datetime import datetime
import json
import subprocess
from training import distributed_mode
from pathlib import Path
from typing import Dict
def _short_git_hash(default="nogit"):
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return default

def make_exp_id(args) -> str:
    ts   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    seed = getattr(args, "seed", 0)
    ws   = max(1, distributed_mode.get_world_size())
    gh   = _short_git_hash()
    tag  = getattr(args, "exp_name", None) or getattr(args, "wandb_project", None) or "run"
    return f"{ts}_seed{seed}_ws{ws}_{gh}_{tag}"

def get_run_dirs(base_outdir: Path, exp_id: str, use_ema: bool) -> Dict[str, Path]:
    root = base_outdir / exp_id / ("ema" if use_ema else "no_ema")
    sub  = {
        "scatter":     root / "scatter",
        "heatmap":     root / "heatmap",
        "vectorfield": root / "vectorfield",
        "streamlines": root / "streamlines",
        "samples":     root / "samples",
        "true":        root / "true",
    }
    for p in sub.values():
        p.mkdir(parents=True, exist_ok=True)
    # root for metrics
    (base_outdir / exp_id).mkdir(parents=True, exist_ok=True)
    return {"root": root, "exp": base_outdir / exp_id, **sub}

def log_metrics_jsonl(path_jsonl: Path, metrics: Dict):
    path_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with path_jsonl.open("a") as f:
        f.write(json.dumps(metrics, sort_keys=True) + "\n")
