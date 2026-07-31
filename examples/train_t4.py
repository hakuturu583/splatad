"""Train a 3D Gaussian Splatting model on a local T4 dataset.

Gaussians are initialized from the accumulated lidar sweeps and optimized against the
posed camera images of the scene, using the rasterizer in this repository.

Examples:

    # one scene
    python examples/train_t4.py --data-dir /path/to/t4_scene

    # every scene under a directory, one model each
    python examples/train_t4.py --data-dir /path/to/t4_root --all-scenes

Note:
    The world is modelled as static. Annotated dynamic objects are removed from the
    lidar initialization, but moving actors still appear in the camera images and will
    be reconstructed as smeared or floating Gaussians. Full dynamic-actor modelling is
    part of the SplatAD model itself, which lives in neurad-studio.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import Tensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.t4 import T4Dataset, T4Parser, find_t4_scenes

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy


@dataclass
class Config:
    # Path to a T4 scene, or to a directory of scenes when --all-scenes is set.
    data_dir: str = "data/t4"
    # Train every scene found under data_dir, writing one model per scene.
    all_scenes: bool = False
    # Where checkpoints, renders and metrics are written.
    result_dir: str = "results/t4"

    # -- data --
    # Camera channels to train on. Empty = every camera the scene declares.
    cameras: Tuple[str, ...] = ()
    # Integer image downscale factor.
    downscale: int = 2
    # Keep every Nth keyframe of the scene.
    frame_stride: int = 1
    # Cap on the number of keyframes (None = whole scene).
    max_frames: Optional[int] = None
    # Every Nth frame is held out for evaluation. 0 disables the split.
    test_every: int = 8
    # Keep every Nth lidar sweep when building the initial point cloud.
    lidar_stride: int = 5
    # Cap on the number of initial Gaussians sampled from the lidar cloud.
    max_init_points: int = 300_000

    # -- optimization --
    max_steps: int = 30_000
    batch_size: int = 1
    sh_degree: int = 3
    # Steps between activating one more SH band.
    sh_degree_interval: int = 1000
    ssim_lambda: float = 0.2
    # Weight of the lidar depth loss. 0 disables it.
    depth_lambda: float = 0.05
    # Opacity regularizer, keeps the Gaussian count in check on large scenes.
    opacity_reg: float = 0.0

    near_plane: float = 0.1
    far_plane: float = 300.0
    # Skip Gaussians whose projected radius is below this, a large speedup outdoors.
    radius_clip: float = 1.0
    packed: bool = True
    absgrad: bool = False
    antialiased: bool = False
    random_background: bool = False

    # -- densification --
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    refine_every: int = 100
    reset_every: int = 3000
    grow_grad2d: float = 0.0002
    prune_opa: float = 0.005
    # Upper bound on the Gaussian count. Densification pauses above it (pruning keeps
    # running), which keeps large multi-camera scenes inside GPU memory.
    max_gaussians: int = 4_000_000

    # -- bookkeeping --
    eval_steps: Tuple[int, ...] = (7_000, 30_000)
    save_steps: Tuple[int, ...] = (30_000,)
    seed: int = 42
    # Steps between train-metric log lines (stdout and W&B).
    log_every: int = 200

    # -- weights & biases --
    wandb: bool = False
    wandb_project: str = "splatad-t4"
    wandb_entity: Optional[str] = None
    # Shared group for --all-scenes runs. Defaults to the result_dir basename.
    wandb_group: Optional[str] = None
    # Log side-by-side GT/render comparisons at eval steps.
    wandb_images: bool = True

    def enabled_wandb(self) -> bool:
        return self.wandb


# --------------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------------- #


class WandbLogger:
    """Defensive Weights & Biases wrapper.

    Every method is a no-op when logging is disabled, when the package is missing, or
    when `init` raised (no API key, no network, ...). A training run that lasts an hour
    should not die because a metrics backend was unreachable, so failures are reported
    once and then swallowed.
    """

    def __init__(self, cfg: "Config", scene: str, config_extra: Optional[Dict] = None):
        self.run = None
        if not cfg.enabled_wandb():
            return
        try:
            import wandb
        except ImportError:
            print("  W&B requested but `wandb` is not installed; continuing without it.")
            return

        try:
            self._wandb = wandb
            config = {k: v for k, v in vars(cfg).items()}
            config.update(config_extra or {})
            self.run = wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                group=cfg.wandb_group or os.path.basename(cfg.result_dir.rstrip("/")),
                name=scene,
                config=config,
                reinit=True,
            )
            # Eval runs at a coarser cadence than training; giving it its own step axis
            # keeps the two from fighting over wandb's monotonic step counter.
            wandb.define_metric("eval/*", step_metric="step")
            wandb.define_metric("train/*", step_metric="step")
            print(f"  W&B: {self.run.url}", flush=True)
        except Exception as exc:
            print(f"  W&B init failed ({type(exc).__name__}: {exc}); continuing without it.")
            self.run = None

    def log(self, metrics: Dict, step: int):
        if self.run is None:
            return
        try:
            self.run.log({**metrics, "step": step})
        except Exception:
            pass

    def log_images(self, key: str, images: List[Tuple[str, np.ndarray]], step: int):
        if self.run is None or not images:
            return
        try:
            self.run.log(
                {key: [self._wandb.Image(img, caption=cap) for cap, img in images],
                 "step": step}
            )
        except Exception:
            pass

    def summary(self, metrics: Dict):
        if self.run is None:
            return
        try:
            self.run.summary.update(metrics)
        except Exception:
            pass

    def finish(self):
        if self.run is None:
            return
        try:
            self.run.finish()
        except Exception:
            pass
        self.run = None


# --------------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------------- #


def _gaussian_window(window_size: int, sigma: float, device) -> Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device)
    coords -= window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return g / g.sum()


def ssim(pred: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
    """SSIM over NCHW tensors in [0, 1]."""
    channels = pred.shape[1]
    g = _gaussian_window(window_size, 1.5, pred.device)
    window = (g[:, None] @ g[None, :]).expand(channels, 1, window_size, window_size)
    pad = window_size // 2

    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    c1, c2 = 0.01**2, 0.03**2
    out = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return out.mean()


def psnr(pred: Tensor, target: Tensor) -> Tensor:
    mse = F.mse_loss(pred, target)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


# --------------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------------- #


def create_splats(
    parser: T4Parser, cfg: Config, device: torch.device
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    """Initialize Gaussians from the lidar cloud and build their optimizers."""
    from sklearn.neighbors import NearestNeighbors

    points = torch.from_numpy(parser.points).float()
    rgbs = torch.from_numpy(parser.points_rgb).float()
    n = len(points)

    # Isotropic scale from the mean distance to the 3 nearest neighbours, the standard
    # 3DGS initialization.
    nn = NearestNeighbors(n_neighbors=4).fit(parser.points)
    dists, _ = nn.kneighbors(parser.points)
    mean_dist = np.clip(dists[:, 1:].mean(axis=1), 1e-3, None)
    scales = torch.from_numpy(np.log(mean_dist)).float()[:, None].repeat(1, 3)

    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((n,), 0.1))

    # SH: band 0 holds the base color, higher bands start at zero.
    num_bases = (cfg.sh_degree + 1) ** 2
    sh0 = ((rgbs - 0.5) / 0.2820947917738781)[:, None, :]  # inverse of SH C0
    shN = torch.zeros(n, num_bases - 1, 3)

    # Means move in world units, so their lr follows the scene extent.
    params = [
        ("means", torch.nn.Parameter(points), 1.6e-4 * parser.scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), 1e-3),
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
        ("sh0", torch.nn.Parameter(sh0), 2.5e-3),
        ("shN", torch.nn.Parameter(shN), 2.5e-3 / 20),
    ]

    splats = torch.nn.ParameterDict({name: p for name, p, _ in params}).to(device)
    optimizers = {
        name: torch.optim.Adam([{"params": splats[name], "lr": lr, "name": name}], eps=1e-15)
        for name, _, lr in params
    }
    return splats, optimizers


class Runner:
    """Trains one scene."""

    def __init__(self, cfg: Config, data_dir: str, result_dir: str):
        self.cfg = cfg
        self.result_dir = result_dir
        self.device = torch.device("cuda")
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(os.path.join(result_dir, "renders"), exist_ok=True)

        self.parser = T4Parser(
            data_dir,
            cameras=list(cfg.cameras) or None,
            downscale=cfg.downscale,
            frame_stride=cfg.frame_stride,
            max_frames=cfg.max_frames,
            lidar_stride=cfg.lidar_stride,
            max_init_points=cfg.max_init_points,
        )
        self.trainset = T4Dataset(self.parser, "train", cfg.test_every)
        self.valset = T4Dataset(self.parser, "val", cfg.test_every)

        self.splats, self.optimizers = create_splats(self.parser, cfg, self.device)

        self.strategy = DefaultStrategy(
            prune_opa=cfg.prune_opa,
            grow_grad2d=cfg.grow_grad2d,
            refine_start_iter=cfg.refine_start_iter,
            refine_stop_iter=cfg.refine_stop_iter,
            refine_every=cfg.refine_every,
            reset_every=cfg.reset_every,
            absgrad=cfg.absgrad,
            verbose=False,
        )
        self.growth_stopped = False
        self.strategy.check_sanity(self.splats, self.optimizers)
        self.strategy_state = self.strategy.initialize_state(scene_scale=self.parser.scene_scale)

        # Lidar depth supervision: a sparse depth map per training frame, rendered on
        # demand from the initial world-frame point cloud.
        self.lidar_points = (
            torch.from_numpy(self.parser.points).to(self.device)
            if cfg.depth_lambda > 0
            else None
        )

        print(
            f"[{os.path.basename(result_dir)}] "
            f"train={len(self.trainset)} val={len(self.valset)} "
            f"gaussians={len(self.splats['means']):,} scene_scale={self.parser.scene_scale:.1f}m"
        )

        self.logger = WandbLogger(
            cfg,
            scene=os.path.basename(result_dir),
            config_extra={
                "scene_dir": data_dir,
                "scene_scale": self.parser.scene_scale,
                "num_train_images": len(self.trainset),
                "num_val_images": len(self.valset),
                "num_init_gaussians": len(self.splats["means"]),
                "resolved_cameras": self.parser.cameras,
            },
        )

    # -- rendering ---------------------------------------------------------------

    def rasterize(
        self, camtoworlds: Tensor, Ks: Tensor, width: int, height: int, sh_degree: int, **kw
    ):
        return rasterization(
            means=self.splats["means"],
            quats=self.splats["quats"],
            scales=torch.exp(self.splats["scales"]),
            opacities=torch.sigmoid(self.splats["opacities"]),
            colors=torch.cat([self.splats["sh0"], self.splats["shN"]], dim=1),
            velocities=None,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=sh_degree,
            near_plane=self.cfg.near_plane,
            far_plane=self.cfg.far_plane,
            radius_clip=self.cfg.radius_clip,
            packed=self.cfg.packed,
            absgrad=self.cfg.absgrad,
            rasterize_mode="antialiased" if self.cfg.antialiased else "classic",
            **kw,
        )

    def lidar_depth_map(self, camtoworld: Tensor, K: Tensor, width: int, height: int) -> Tensor:
        """Sparse depth map [H, W] from the lidar cloud; 0 where there is no return."""
        w2c = torch.linalg.inv(camtoworld)
        cam = self.lidar_points @ w2c[:3, :3].T + w2c[:3, 3]
        valid = (cam[:, 2] > self.cfg.near_plane) & (cam[:, 2] < self.cfg.far_plane)
        cam = cam[valid]
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:3]
        u, v, d = uv[:, 0].long(), uv[:, 1].long(), cam[:, 2]
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v, d = u[inside], v[inside], d[inside]

        depth = torch.zeros(height * width, device=self.device)
        flat = v * width + u
        # Keep the nearest return per pixel.
        order = torch.argsort(d, descending=True)
        depth[flat[order]] = d[order]
        return depth.view(height, width)

    # -- training ----------------------------------------------------------------

    def train(self):
        cfg = self.cfg
        loader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=6,
            persistent_workers=True,
            pin_memory=True,
            drop_last=False,
        )
        it = iter(loader)

        schedulers = {
            "means": torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / cfg.max_steps)
            )
        }

        start = time.time()
        for step in range(cfg.max_steps):
            try:
                data = next(it)
            except StopIteration:
                it = iter(loader)
                data = next(it)

            camtoworlds = data["camtoworld"].to(self.device)
            Ks = data["K"].to(self.device)
            pixels = data["image"].to(self.device) / 255.0
            height, width = pixels.shape[1:3]

            sh_degree = min(step // cfg.sh_degree_interval, cfg.sh_degree)
            render_mode = "RGB+ED" if cfg.depth_lambda > 0 else "RGB"
            backgrounds = (
                torch.rand(len(camtoworlds), 3, device=self.device)
                if cfg.random_background
                else None
            )

            renders, alphas, info = self.rasterize(
                camtoworlds, Ks, width, height, sh_degree,
                render_mode=render_mode, backgrounds=backgrounds,
            )
            if render_mode == "RGB+ED":
                colors, depths = renders[..., :3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            self.strategy.step_pre_backward(
                self.splats, self.optimizers, self.strategy_state, step, info
            )

            l1 = F.l1_loss(colors, pixels)
            simloss = 1.0 - ssim(
                colors.permute(0, 3, 1, 2).clamp(0, 1), pixels.permute(0, 3, 1, 2)
            )
            loss = l1 * (1.0 - cfg.ssim_lambda) + simloss * cfg.ssim_lambda
            depth_m = torch.zeros((), device=self.device)  # mean depth error, metres

            if depths is not None:
                # Supervise only where the lidar actually returned something.
                target = torch.stack(
                    [
                        self.lidar_depth_map(camtoworlds[i], Ks[i], width, height)
                        for i in range(len(camtoworlds))
                    ]
                )[..., None]
                mask = target > 0
                if mask.any():
                    # Normalize by scene extent: an unscaled metre-valued L1 makes
                    # depth_lambda mean something different on a 15m scene than on a
                    # 130m one, where it silently swamps the photometric term.
                    depth_err = F.l1_loss(depths[mask], target[mask]) / self.parser.scene_scale
                    loss = loss + cfg.depth_lambda * depth_err
                    depth_m = depth_err.detach() * self.parser.scene_scale

            if cfg.opacity_reg > 0:
                loss = loss + cfg.opacity_reg * torch.sigmoid(self.splats["opacities"]).mean()

            loss.backward()

            if step % cfg.log_every == 0 or step == cfg.max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                elapsed = time.time() - start
                print(
                    f"  step {step:>6}/{cfg.max_steps} loss={loss.item():.4f} "
                    f"l1={l1.item():.4f} ssim={1 - simloss.item():.3f} "
                    f"depth={depth_m.item():.2f}m n={len(self.splats['means']):,} "
                    f"mem={mem:.1f}GB {elapsed:.0f}s",
                    flush=True,
                )
                self.logger.log(
                    {
                        "train/loss": loss.item(),
                        "train/l1": l1.item(),
                        "train/ssim": 1 - simloss.item(),
                        "train/depth_error_m": depth_m.item(),
                        "train/num_gaussians": len(self.splats["means"]),
                        "train/mem_gb": mem,
                        "train/lr_means": self.optimizers["means"].param_groups[0]["lr"],
                        "train/sh_degree": sh_degree,
                        "train/steps_per_sec": (step + 1) / max(elapsed, 1e-6),
                        "train/elapsed_s": elapsed,
                    },
                    step=step,
                )

            # Stop duplication/splitting once the cap is reached by making the growth
            # threshold unreachable; opacity/scale pruning is unaffected and keeps
            # running. The stop latches: letting growth resume after a prune dipped the
            # count back under the cap just triggers another ~30% jump the next refine.
            if not self.growth_stopped and len(self.splats["means"]) >= cfg.max_gaussians:
                self.growth_stopped = True
                self.strategy.grow_grad2d = float("inf")
                print(
                    f"  reached max_gaussians={cfg.max_gaussians:,} at step {step}, "
                    "densification stopped",
                    flush=True,
                )
            self.strategy.step_post_backward(
                self.splats, self.optimizers, self.strategy_state, step, info,
                packed=cfg.packed,
            )

            for opt in self.optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            for sched in schedulers.values():
                sched.step()

            if step + 1 in cfg.eval_steps:
                self.eval(step + 1)
            if step + 1 in cfg.save_steps:
                self.save(step + 1)

        return self.eval(cfg.max_steps, save_renders=True)

    # -- evaluation --------------------------------------------------------------

    @torch.no_grad()
    def eval(self, step: int, save_renders: bool = False) -> Dict[str, float]:
        import imageio.v2 as imageio

        if len(self.valset) == 0:
            return {}

        loader = torch.utils.data.DataLoader(self.valset, batch_size=1, num_workers=4)
        psnrs, ssims = [], []
        per_camera: Dict[str, List[float]] = {}
        panels: List[Tuple[str, np.ndarray]] = []
        every = max(1, len(self.valset) // 12)

        for i, data in enumerate(loader):
            camtoworlds = data["camtoworld"].to(self.device)
            Ks = data["K"].to(self.device)
            pixels = data["image"].to(self.device) / 255.0
            height, width = pixels.shape[1:3]

            colors, _, _ = self.rasterize(camtoworlds, Ks, width, height, self.cfg.sh_degree)
            colors = colors.clamp(0, 1)

            frame_psnr = psnr(colors, pixels).item()
            psnrs.append(frame_psnr)
            ssims.append(
                ssim(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)).item()
            )
            # Per-camera PSNR separates a genuinely hard view from a broken one — the
            # rig mixes 62-degree and 107-degree cameras at the same pixel budget.
            channel = self.parser.frames[int(data["image_id"][0])].channel
            per_camera.setdefault(channel, []).append(frame_psnr)

            if i % every == 0:
                side = torch.cat([pixels[0], colors[0]], dim=1).cpu().numpy()
                side = (side * 255).astype(np.uint8)
                if save_renders:
                    imageio.imwrite(
                        os.path.join(self.result_dir, "renders", f"val_{step}_{i:04d}.png"),
                        side,
                    )
                if self.cfg.wandb_images and len(panels) < 12:
                    panels.append((f"{channel} (GT | render) psnr={frame_psnr:.1f}", side))

        stats = {
            "step": step,
            "psnr": float(np.mean(psnrs)),
            "ssim": float(np.mean(ssims)),
            "num_gaussians": int(len(self.splats["means"])),
            "psnr_per_camera": {k: float(np.mean(v)) for k, v in sorted(per_camera.items())},
        }
        print(f"  [eval @ {step}] PSNR={stats['psnr']:.2f} SSIM={stats['ssim']:.4f}", flush=True)
        for channel, value in stats["psnr_per_camera"].items():
            print(f"      {channel:24s} PSNR={value:.2f}", flush=True)

        self.logger.log(
            {
                "eval/psnr": stats["psnr"],
                "eval/ssim": stats["ssim"],
                "eval/num_gaussians": stats["num_gaussians"],
                **{f"eval/psnr_{k}": v for k, v in stats["psnr_per_camera"].items()},
            },
            step=step,
        )
        self.logger.log_images("eval/renders", panels, step=step)

        with open(os.path.join(self.result_dir, f"stats_{step}.json"), "w") as fp:
            json.dump(stats, fp, indent=2)
        return stats

    def save(self, step: int):
        path = os.path.join(self.result_dir, f"ckpt_{step}.pt")
        torch.save(
            {
                "step": step,
                "splats": self.splats.state_dict(),
                "scene_center": self.parser.scene_center,
                "scene_scale": self.parser.scene_scale,
            },
            path,
        )
        print(f"  saved {path}", flush=True)


def main(cfg: Config):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    scenes = find_t4_scenes(cfg.data_dir) if cfg.all_scenes else [cfg.data_dir]
    if not scenes:
        raise SystemExit(f"No T4 scenes found under {cfg.data_dir}")
    print(f"Training {len(scenes)} scene(s)")

    summary = {}
    for scene_dir in scenes:
        # Name the output after the scene folder, e.g. .../out/scene_60s/0 -> scene_60s.
        parts = [p for p in scene_dir.split(os.sep) if p]
        name = parts[-2] if parts[-1].isdigit() and len(parts) > 1 else parts[-1]
        result_dir = os.path.join(cfg.result_dir, name)

        print(f"\n=== {name} ({scene_dir}) ===", flush=True)
        runner = None
        try:
            runner = Runner(cfg, scene_dir, result_dir)
            summary[name] = runner.train()
            runner.logger.summary(summary[name])
        except Exception as exc:  # keep going through the remaining scenes
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
            summary[name] = {"error": f"{type(exc).__name__}: {exc}"}
            if runner is not None:
                runner.logger.summary({"error": str(exc)})
        finally:
            if runner is not None:
                runner.logger.finish()
            torch.cuda.empty_cache()

    os.makedirs(cfg.result_dir, exist_ok=True)
    with open(os.path.join(cfg.result_dir, "summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print("\n=== summary ===")
    for name, stats in summary.items():
        print(f"  {name}: {stats}")


if __name__ == "__main__":
    main(tyro.cli(Config))
