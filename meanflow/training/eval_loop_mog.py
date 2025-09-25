# eval_mog_loop.py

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



import gc, math, os
from pathlib import Path
from typing import Iterable, Dict
import logging

import torch

# Use a headless backend (important on HPC nodes without a display)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.nn.parallel import DistributedDataParallel
from training import distributed_mode

logger = logging.getLogger(__name__)
PRINT_FREQUENCY = 10
from typing import Tuple, Optional


@torch.no_grad()
def save_sample_scatter(
    x_gen: torch.Tensor,
    path: Path,
    x_real: torch.Tensor = None,
    means: torch.Tensor = None,
    max_points: int = 5000,
    title: str = "Samples (gen vs real)",
):
    """
    Save a 2D scatter plot of generated samples. Optionally overlay real samples and means.
    x_gen, x_real: (N,2) tensors. means: (K,2).
    """
    assert x_gen.dim() == 2 and x_gen.size(1) == 2, "save_sample_scatter expects (N,2) tensors"
    Xg = x_gen.detach().cpu()
    if Xg.size(0) > max_points:
        Xg = Xg[torch.randperm(Xg.size(0))[:max_points]]

    plt.figure(figsize=(5,5))
    plt.scatter(Xg[:,0], Xg[:,1], s=5, alpha=0.6, label="generated")

    if x_real is not None:
        Xr = x_real.detach().cpu()
        if Xr.size(0) > max_points:
            Xr = Xr[torch.randperm(Xr.size(0))[:max_points]]
        plt.scatter(Xr[:,0], Xr[:,1], s=5, alpha=0.3, label="real")

    if means is not None:
        M = means.detach().cpu()
        plt.scatter(M[:,0], M[:,1], c='red', s=60, marker='x', label="means")

    plt.legend()
    plt.axis('equal')
    plt.title(title)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()

@torch.no_grad()
def _eval_vector_field_2d(
    net: torch.nn.Module,
    t: float = 0.5,
    h_value: Optional[float] = 0.0,   # MeanFlow often uses (t, t-r). If r=0 => h=t; if r=t => h=0.
    xrange: Tuple[float,float] = (-5, 5),
    yrange: Tuple[float,float] = (-5, 5),
    n: int = 25,
    device: torch.device = torch.device("cuda"),
    batch: int = 4096,
):
    xs = torch.linspace(xrange[0], xrange[1], n, device=device)
    ys = torch.linspace(yrange[0], yrange[1], n, device=device)
    X, Y = torch.meshgrid(xs, ys, indexing='xy')
    grid = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)  # (n*n, 2)

    # time channels
    t_tensor = torch.full((grid.size(0),), float(t), device=device)
    if h_value is None:
        # if you prefer MeanFlow's (t, t - r) with r=t => h=0
        h_tensor = torch.zeros_like(t_tensor)
    elif h_value == "t":
        # r=0 => h=t
        h_tensor = t_tensor.clone()
    else:
        h_tensor = torch.full_like(t_tensor, float(h_value))

    U = torch.empty_like(grid)
    # batch to avoid OOM
    for i in range(0, grid.size(0), batch):
        sl = slice(i, i+batch)
        u = net(grid[sl], (t_tensor[sl], h_tensor[sl]), aug_cond=None)
        # auto-flatten if your net returns extra dims
        if u.dim() > 2:
            u = u.view(u.size(0), -1)
        U[sl] = u[:, :2]  # keep x,y components

    Ux = U[:, 0].reshape(n, n).cpu().numpy()
    Uy = U[:, 1].reshape(n, n).cpu().numpy()
    Xc = X.cpu().numpy()
    Yc = Y.cpu().numpy()
    return Xc, Yc, Ux, Uy

@torch.no_grad()
def save_quiver(
    net: torch.nn.Module,
    path: str,
    title: str = "MeanFlow vector field",
    t: float = 0.5,
    h_value: Optional[float] = 0.0,   # use "t" to set h=t; None to set h=0
    xrange: Tuple[float,float] = (-5, 5),
    yrange: Tuple[float,float] = (-5, 5),
    n: int = 25,
    device: torch.device = torch.device("cuda"),
    scale: Optional[float] = None,    # quiver scale; None lets matplotlib choose
):
    Xc, Yc, Ux, Uy = _eval_vector_field_2d(net, t, h_value, xrange, yrange, n, device)
    plt.figure(figsize=(5,5))
    plt.quiver(Xc, Yc, Ux, Uy, angles='xy', scale_units='xy', scale=scale)
    plt.title(f"{title} (t={t}, h={h_value})")
    plt.axis('equal'); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()

@torch.no_grad()
def save_streamplot(
    net: torch.nn.Module,
    path: str,
    title: str = "MeanFlow streamlines",
    t: float = 0.5,
    h_value: Optional[float] = 0.0,
    xrange: Tuple[float,float] = (-5, 5),
    yrange: Tuple[float,float] = (-5, 5),
    n: int = 100,                     # denser grid looks better for streamplot
    device: torch.device = torch.device("cuda"),
    density: float = 1.2,
    minlength: float = 0.1,
):
    Xc, Yc, Ux, Uy = _eval_vector_field_2d(net, t, h_value, xrange, yrange, n, device)
    plt.figure(figsize=(5,5))
    plt.streamplot(Xc[0], Yc[:,0], Ux.T, Uy.T, density=density, minlength=minlength)  # note transpose for streamplot
    plt.title(f"{title} (t={t}, h={h_value})")
    plt.axis('equal'); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()

# --------- MoG helpers (device-safe) ---------
@torch.no_grad()
def mog_log_prob(x: torch.Tensor, means: torch.Tensor, cov_scale: float = 0.1) -> torch.Tensor:
    # co-locate and unify dtypes
    means = means.to(device=x.device, dtype=torch.float32)
    x = x.to(dtype=torch.float32)
    # x is of shape [500,1,1,2]
    # mean is of shape [2,2]
    x = x.reshape(x.shape[0],-1)
    
    N, D = x.shape
    K = means.size(0)
    
    
    diffs = x[:, None, :] - means[None, :, :]                       # (N,K,D)
    quad  = (diffs.pow(2).sum(-1)) / cov_scale                      # (N,K)
    log_norm = -0.5 * (D*math.log(2*math.pi) + D*math.log(cov_scale))
    log_comp = log_norm - 0.5 * quad                                # (N,K)
    m = log_comp.max(dim=1, keepdim=True).values
    return m.squeeze(1) + torch.log(torch.exp(log_comp - m).sum(dim=1)) - math.log(K)

@torch.no_grad()
def assign_to_modes(x: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
    means = means.to(device=x.device, dtype=torch.float32)
    x = x.to(dtype=torch.float32)
    x = x.reshape(x.shape[0],-1)
    return torch.cdist(x, means, p=2).argmin(dim=1)

@torch.no_grad()
def _rbf(x: torch.Tensor, y: torch.Tensor, sigma2: float) -> torch.Tensor:
    x = x.float(); y = y.float()
    xx = (x**2).sum(1, keepdim=True); yy = (y**2).sum(1, keepdim=True)
    dist = xx - 2*x@y.t() + yy.t()
    return torch.exp(-dist / (2*sigma2))

@torch.no_grad()
def mmd_rbf(x: torch.Tensor, y: torch.Tensor, sigma2: float = 1.0) -> float:
    x = x.float(); y = y.float()
    n, m = x.size(0), y.size(0)
    x = x.reshape(x.shape[0],-1)
    y = y.reshape(y.shape[0],-1)
    
    kxx = _rbf(x, x, sigma2); kyy = _rbf(y, y, sigma2); kxy = _rbf(x, y, sigma2)
    mmd2 = (kxx.sum()-kxx.diag().sum())/(n*(n-1)+1e-12) \
         + (kyy.sum()-kyy.diag().sum())/(m*(m-1)+1e-12) \
         - 2*kxy.mean()
    return float(mmd2)

@torch.no_grad()
def sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, n_proj: int = 256) -> float:
    x = x.float(); y = y.float()
    
    x = x.reshape(x.shape[0],-1)
    y = y.reshape(y.shape[0],-1)
    
    d = x.size(1); device = x.device
    thetas = torch.randn(n_proj, d, device=device)
    thetas = thetas / (thetas.norm(dim=1, keepdim=True) + 1e-8)
    px = (x @ thetas.t()).sort(dim=0).values
    py = (y @ thetas.t()).sort(dim=0).values
    L = min(px.size(0), py.size(0))
    return float(torch.abs(px[:L] - py[:L]).mean())

# --------- Plots (2D only) ---------
@torch.no_grad()
def _plot_scatter_with_means(x_gen, means, path):
    xg = x_gen.detach().cpu(); mus = means.detach().cpu()
    plt.figure(figsize=(5,5))
    plt.scatter(xg[:,0], xg[:,1], s=4, alpha=0.5, label="generated")
    plt.scatter(mus[:,0], mus[:,1], c='red', s=60, marker='x', label="means")
    plt.legend(); plt.axis('equal'); plt.tight_layout()
    plt.title("MoG: generated vs means")
    plt.savefig(path, dpi=150); plt.close()

@torch.no_grad()
def _plot_true_density(means, cov_scale, path, xlim=(-5,5), ylim=(-5,5), n=200):
    xs = torch.linspace(xlim[0], xlim[1], n); ys = torch.linspace(ylim[0], ylim[1], n)
    X, Y = torch.meshgrid(xs, ys, indexing='xy')
    grid = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    Z = mog_log_prob(grid, means, cov_scale).exp().reshape(n, n).cpu().numpy()
    plt.figure(figsize=(5,5)); plt.title("True MoG density")
    plt.imshow(Z.T, origin='lower', extent=[*xlim,*ylim], aspect='equal'); plt.colorbar()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

@torch.no_grad()
def _plot_generated_heatmap(x_gen, path, xlim=(-5,5), ylim=(-5,5), n=200):
    x = x_gen.detach().cpu()
    assert x.size(1) == 2, "heatmap only supports 2D samples"
    # tensor bin edges (n+1 edges for n bins)
    edges_x = torch.linspace(xlim[0], xlim[1], n + 1)
    edges_y = torch.linspace(ylim[0], ylim[1], n + 1)
    H, _ = torch.histogramdd(x, bins=(edges_x, edges_y), density=True)
    plt.figure(figsize=(5,5)); plt.title("Generated heatmap")
    plt.imshow(H.T.numpy(), origin='lower', extent=[*xlim, *ylim], aspect='equal')
    plt.colorbar(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# --------- Drop-in evaluator (replaces FID loop for MoG) ---------
@torch.no_grad()
def eval_model_mog(
    model: DistributedDataParallel,
    net_ema: torch.nn.Module,
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    args,
    suffix: str = "",
    cov_scale: float = 0.1,
    mmd_sigma2: float = 1.0,
    n_proj_sw: int = 256,
) -> Dict[str, float]:
    gc.collect()
    model.train(False)

    if getattr(args, "distributed", False):
        data_loader.sampler.set_epoch(0)

    eval_samples = getattr(args, "fid_samples", 10_000)
    per_rank = math.ceil(eval_samples / max(1, distributed_mode.get_world_size()))

    dataset = data_loader.dataset
    assert hasattr(dataset, "data")
    assert hasattr(dataset, "means")
    means = dataset.means.to(device=device, dtype=torch.float32)  # move here, keep CPU in dataset
    cov_s = float(getattr(dataset, "cov_scale", cov_scale))

    real_buf, fake_buf = [], []
    num_syn = 0

    
    # --- make per-run ID once (suggest: do this in your main and pass in via args) ---
    if not hasattr(args, "exp_id") or not args.exp_id:
        args.exp_id = make_exp_id(args)

    use_ema = net_ema is not None
    plots = None
    if getattr(args, "output_dir", ""):
        base = Path(args.output_dir) / "eval_mog"
        plots = get_run_dirs(base, args.exp_id, use_ema=use_ema)

    for data_iter_step, batch in enumerate(data_loader):
        
        # batch may be (samples,) or (samples, labels)
        samples = batch[0] if isinstance(batch, (list, tuple)) else batch
        samples = samples.to(device, non_blocking=True).float()
        # if samples.dim() > 2:  # flatten images if any
        #     samples = samples.view(samples.size(0), -1)
        real_buf.append(samples)

        if num_syn < per_rank:
            model_wo_ddp = model.module if isinstance(model, DistributedDataParallel) else model
            with torch.random.fork_rng(devices=[device]):
                torch.manual_seed((int(getattr(args, "seed", 0)) * 31
                                   + distributed_mode.get_rank() * 131
                                   + data_iter_step * 971
                                   + epoch) & 0x7FFFFFFF)
                syn = model_wo_ddp.sample(samples_shape=samples.shape, net=net_ema, device=device)
            
            # if syn.dim() > 2:
            #     syn = syn.view(syn.size(0), -1)
            if num_syn + syn.size(0) > per_rank:
                syn = syn[: per_rank - num_syn]
            fake_buf.append(syn)
            num_syn += syn.size(0)

        if (data_iter_step + 1) % PRINT_FREQUENCY == 0:
            logger.info(f"[MoG eval] step {data_iter_step+1}: real_accum={sum(t.size(0) for t in real_buf)}, "
                        f"fake_accum={num_syn}/{per_rank}")

        if getattr(args, "test_run", False):
            break

    x_real = torch.cat(real_buf, dim=0)[:per_rank]
    x_fake = torch.cat(fake_buf, dim=0)[:per_rank]
    
    # Metrics (helpers already device-safe)
    loglik = mog_log_prob(x_fake, means, cov_s).mean().item()
    assign = assign_to_modes(x_fake, means)
    K = means.size(0)
    counts = torch.bincount(assign, minlength=K).float()
    coverage_frac = float((counts > 0).float().mean().item())
    modes_covered = int((counts > 0).sum().item())
    mode_freq_std = float((counts / (counts.sum() + 1e-12)).std().item())
    mmd = mmd_rbf(x_fake, x_real, sigma2=mmd_sigma2)
    sw = sliced_wasserstein(x_fake, x_real, n_proj=n_proj_sw)

    metrics = {
        "mog_loglik_mean": loglik,
        "mog_mmd_rbf": mmd,
        "mog_sliced_w1": sw,
        "mog_modes_covered": modes_covered,
        "mog_mode_coverage_frac": coverage_frac,
        "mog_mode_freq_std": mode_freq_std,
        "mog_n_eval_per_rank": float(per_rank),
        "mog_K": float(K),
    }
    x_fake = x_fake.reshape(x_fake.shape[0],-1)
    x_real = x_real.reshape(x_real.shape[0],-1)
    
    mins = torch.min(torch.vstack([x_real.min(0).values, x_fake.min(0).values, means.min(0).values]),dim=0).values
    maxs = torch.max(torch.vstack([x_real.max(0).values, x_fake.max(0).values, means.max(0).values]),dim=0).values
    pad = 0.2 * (maxs - mins)

    xlim = (float(mins[0]-pad[0]), float(maxs[0]+pad[0]))
    ylim = (float(mins[1]-pad[1]), float(maxs[1]+pad[1]))
    # Plots for 2D
    if x_fake.size(1) == 2 and plots is not None:
        _plot_scatter_with_means(x_fake, means, plots["scatter"] / f"scatter_gen_means_ep{epoch}{suffix}.png")
        _plot_true_density(means, cov_s, plots["true"] / "true_density.png", xlim=xlim, ylim=ylim)
        _plot_generated_heatmap(x_fake, plots["heatmap"] / f"gen_heatmap_ep{epoch}{suffix}.png", xlim=xlim, ylim=ylim)

        model_wo_ddp = model.module if isinstance(model, DistributedDataParallel) else model
        net_for_viz = net_ema if net_ema is not None else getattr(model_wo_ddp, "net", model_wo_ddp)

        for t_plot in (0.1, 0.5, 0.9):
            save_quiver(
                net=net_for_viz,
                path=plots["vectorfield"] / f"vf_t{str(t_plot).replace('.','')}_ep{epoch}{suffix}.png",
                title="MeanFlow vector field", t=t_plot, h_value=0.0,
                xrange=xlim, yrange=ylim, n=25, device=device
            )
            save_streamplot(
                net=net_for_viz,
                path=plots["streamlines"] / f"streams_t{str(t_plot).replace('.','')}_ep{epoch}{suffix}.png",
                title="MeanFlow streamlines", t=t_plot, h_value=0.0,
                xrange=xlim, yrange=ylim, n=100, device=device
            )

            save_sample_scatter(
                x_gen=x_fake, x_real=x_real, means=means,
                path=plots["samples"] / f"samples_gen_vs_real_ep{epoch}{suffix}.png",
                title=f"Generated vs Real (epoch {epoch}{suffix})",
            )
            
    if plots is not None:
        metrics_out = plots["exp"] / "metrics.jsonl"
        log_metrics_jsonl(metrics_out, {**metrics, "epoch": int(epoch), "ema": bool(use_ema), "suffix": suffix})




    gc.collect()
    return metrics
