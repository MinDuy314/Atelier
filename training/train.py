"""PyTorch training script for the two-stage lightweight neural virtual try-on model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garment_ar.device_utils import get_torch_device
from training.dataset import PairedTryOnDataset
from training.model import NUM_POSE_CHANNELS, NeuralTryOnPipeline, build_pose_heatmaps_batch


class PerceptualLoss(nn.Module):
    """Multi-layer VGG19 perceptual + Gram style loss (Sobel/pyramid fallback if torchvision is absent)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.vgg_blocks: nn.ModuleList | None = None
        try:
            from torchvision import models

            feats = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.eval().to(device)
            for p in feats.parameters():
                p.requires_grad_(False)
            self.vgg_blocks = nn.ModuleList([feats[:4], feats[4:9], feats[9:16], feats[16:25]])
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        except Exception:
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
            ky = kx.transpose(2, 3).contiguous()
            self.register_buffer("kx", kx.repeat(3, 1, 1, 1))
            self.register_buffer("ky", ky.repeat(3, 1, 1, 1))

    @staticmethod
    def _gram(f: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f.shape
        flat = f.view(b, c, h * w)
        return torch.bmm(flat, flat.transpose(1, 2)) / float(max(c * h * w, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor, return_style: bool = False):
        # Always compute VGG19 + Gram matrix in float32 to prevent fp16 overflow (> 65504 -> nan)
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()
            if self.vgg_blocks is not None:
                xp = ((pred + 1.0) * 0.5 - self.mean) / self.std
                xt = ((target + 1.0) * 0.5 - self.mean) / self.std
                p_loss = pred.new_tensor(0.0)
                s_loss = pred.new_tensor(0.0)
                for idx, blk in enumerate(self.vgg_blocks):
                    xp = blk(xp)
                    xt = blk(xt)
                    p_loss = p_loss + F.l1_loss(xp, xt)
                    if return_style and idx >= 1:
                        s_loss = s_loss + F.l1_loss(self._gram(xp), self._gram(xt))
                p_loss = p_loss / len(self.vgg_blocks)
                return (p_loss, s_loss) if return_style else p_loss

            p_loss = pred.new_tensor(0.0)
            s_loss = pred.new_tensor(0.0)
            for s in (1.0, 0.5, 0.25):
                p_s = F.interpolate(pred, scale_factor=s, mode="bilinear", align_corners=False) if s < 1.0 else pred
                t_s = F.interpolate(target, scale_factor=s, mode="bilinear", align_corners=False) if s < 1.0 else target
                px = F.conv2d(p_s, self.kx, padding=1, groups=3)
                tx = F.conv2d(t_s, self.kx, padding=1, groups=3)
                py = F.conv2d(p_s, self.ky, padding=1, groups=3)
                ty = F.conv2d(t_s, self.ky, padding=1, groups=3)
                p_loss = p_loss + F.l1_loss(px, tx) + F.l1_loss(py, ty)
                if return_style:
                    fp = torch.cat([p_s, px, py], dim=1)
                    ft = torch.cat([t_s, tx, ty], dim=1)
                    s_loss = s_loss + F.l1_loss(self._gram(fp), self._gram(ft))
            p_loss = p_loss / 3.0
            s_loss = s_loss / 3.0
            return (p_loss, s_loss) if return_style else p_loss


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Differentiable 1 - SSIM structural similarity loss."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(pred * pred, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-6
    )
    return (1.0 - ssim_map).clamp(0.0, 2.0).mean()


def flow_tv_loss(flow: torch.Tensor) -> torch.Tensor:
    """First-order TV + second-order curvature smoothness regularization on appearance flow."""
    dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    tv1 = torch.abs(dx).mean() + torch.abs(dy).mean()
    dxx = dx[:, :, :, 1:] - dx[:, :, :, :-1]
    dyy = dy[:, :, 1:, :] - dy[:, :, :-1, :]
    tv2 = torch.abs(dxx).mean() + torch.abs(dyy).mean()
    return tv1 + 2.0 * tv2


def compute_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    perceptual: PerceptualLoss,
    warmup_warper_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Cast losses to float32 outside autocast so SSIM/Gram/gradients never overflow fp16
    with torch.amp.autocast(device_type=batch["person"].device.type, enabled=False):
        person = batch["person"].float()
        ag_mask = batch["agnostic_mask"].float()
        gt_cloth_mask = batch.get("gt_cloth_mask", ag_mask).float()
        final_rgb = out["final_rgb"].float()
        warped_rgb = out["warped_cloth"][:, :3].float()
        warped_mask = out["warped_cloth"][:, 3:4].float()
        flow_f = out["flow"].float()
        comp_alpha_f = out["comp_alpha"].float()
        body_rec = out["body_reconstruct_rgb"].float()

        l_tv = flow_tv_loss(flow_f)
        l_warp_mask = F.l1_loss(warped_mask, gt_cloth_mask)
        l_warp_rgb = F.l1_loss(warped_rgb * gt_cloth_mask, person * gt_cloth_mask)
        l_warp_perc = perceptual(warped_rgb * gt_cloth_mask, person * gt_cloth_mask)

        if warmup_warper_only:
            total = 2.0 * l_warp_rgb + 1.5 * l_warp_mask + 0.5 * l_warp_perc + 0.35 * l_tv
            return total, {
                "total": float(total.item()),
                "l1": float(l_warp_rgb.item()),
                "ssim": 0.0,
                "perc": float(l_warp_perc.item()),
                "tv": float(l_tv.item()),
                "mask": float(l_warp_mask.item()),
            }

        l_l1 = F.l1_loss(final_rgb, person)
        l_ssim = ssim_loss(final_rgb, person)
        l_perc, l_style = perceptual(final_rgb, person, return_style=True)
        l_mask = l_warp_mask + 0.5 * F.l1_loss(comp_alpha_f, warped_mask.detach())
        non_cloth_ag = (ag_mask * (1.0 - gt_cloth_mask)).clamp(0.0, 1.0)
        nc_mass = non_cloth_ag.sum().clamp(min=1.0)
        l_body_l1 = (torch.abs(body_rec - person) * non_cloth_ag).sum() / nc_mass

        comp_body = body_rec * ag_mask + person * (1.0 - ag_mask)
        seam_band = (F.max_pool2d(non_cloth_ag, kernel_size=5, stride=1, padding=2) * (1.0 - gt_cloth_mask)).clamp(0.0, 1.0)
        dx_b = torch.abs((comp_body[:, :, :, 1:] - comp_body[:, :, :, :-1]) - (person[:, :, :, 1:] - person[:, :, :, :-1]))
        dy_b = torch.abs((comp_body[:, :, 1:, :] - comp_body[:, :, :-1, :]) - (person[:, :, 1:, :] - person[:, :, :-1, :]))
        l_body_grad = (
            (dx_b * seam_band[:, :, :, 1:]).sum() / seam_band[:, :, :, 1:].sum().clamp(min=1.0)
            + (dy_b * seam_band[:, :, 1:, :]).sum() / seam_band[:, :, 1:, :].sum().clamp(min=1.0)
        )
        l_body = 2.0 * l_body_l1 + 1.5 * l_body_grad

        total = (
            1.0 * l_l1
            + 0.5 * l_ssim
            + 0.35 * l_perc
            + 2.0 * l_style
            + 0.25 * l_tv
            + 0.5 * l_mask
            + 0.75 * l_warp_rgb
            + 0.25 * l_warp_perc
            + l_body
        )
        stats = {
            "total": float(total.item()),
            "l1": float(l_l1.item()),
            "ssim": float(l_ssim.item()),
            "perc": float(l_perc.item()),
            "tv": float(l_tv.item()),
            "mask": float(l_mask.item()),
        }
        return total, stats


def _tensor_to_bgr_uint8(t: torch.Tensor) -> np.ndarray:
    """Convert `(3, H, W)` tensor in `[-1, 1]` RGB to `(H, W, 3)` BGR uint8."""
    rgb = ((t.detach().cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _ensure_pose_heatmaps(batch: dict[str, torch.Tensor], img_h: int, img_w: int) -> torch.Tensor:
    if "pose_heatmaps" in batch:
        return batch["pose_heatmaps"]
    return build_pose_heatmaps_batch(batch["kpts"], img_h, img_w)


@torch.no_grad()
def save_preview_grid(
    model: NeuralTryOnPipeline,
    val_loader: DataLoader,
    device: torch.device,
    out_path: Path,
    max_rows: int = 4,
) -> None:
    """Save `Person | Flat Cloth | Warped Cloth | Final Try-On` grid with 2 paired + 2 unpaired rows."""
    model.eval()
    batch = next(iter(val_loader))
    n_avail = batch["person"].shape[0]
    n_pair = min(2, n_avail)
    img_h, img_w = batch["person"].shape[-2:]

    def _render_rows(sub_b: dict[str, torch.Tensor], tag: str) -> list[np.ndarray]:
        pose_hm = _ensure_pose_heatmaps(sub_b, img_h, img_w)
        out = model(
            sub_b["cloth_rgba"],
            sub_b["agnostic_rgb"],
            sub_b["agnostic_mask"],
            pose_hm,
            sub_b["skin_mask"],
        )
        built: list[np.ndarray] = []
        for i in range(sub_b["person"].shape[0]):
            p_img = _tensor_to_bgr_uint8(sub_b["person"][i])
            c_img = _tensor_to_bgr_uint8(sub_b["cloth_rgba"][i, :3])
            w_img = _tensor_to_bgr_uint8(out["warped_cloth"][i, :3])
            f_img = _tensor_to_bgr_uint8(out["final_rgb"][i])
            for img, lbl in (
                (p_img, f"Person ({tag})"),
                (c_img, "Flat Cloth"),
                (w_img, "Warped Cloth"),
                (f_img, "Final Try-On"),
            ):
                cv2.putText(img, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 220), 2, cv2.LINE_AA)
            built.append(np.hstack([p_img, c_img, w_img, f_img]))
        return built

    paired_b = {k: v[:n_pair].to(device) for k, v in batch.items()}
    rows = _render_rows(paired_b, "Paired")

    if n_avail >= 2:
        n_unpair = min(2, n_avail)
        unpaired_b = {k: v[:n_unpair].to(device) for k, v in batch.items()}
        unpaired_b["cloth_rgba"] = torch.roll(unpaired_b["cloth_rgba"], shifts=1, dims=0)
        unpaired_b["cloth_mask"] = torch.roll(unpaired_b["cloth_mask"], shifts=1, dims=0)
        rows.extend(_render_rows(unpaired_b, "Unpaired"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))


@torch.no_grad()
def evaluate(
    model: NeuralTryOnPipeline,
    val_loader: DataLoader,
    perceptual: PerceptualLoss,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Compute mean validation loss (L1 + SSIM + Perceptual + mask)."""
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        pose_hm = _ensure_pose_heatmaps(batch, *batch["person"].shape[-2:])
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(
                batch["cloth_rgba"],
                batch["agnostic_rgb"],
                batch["agnostic_mask"],
                pose_hm,
                batch["skin_mask"],
            )
            loss, _ = compute_losses(out, batch, perceptual, warmup_warper_only=False)
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(steps, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train two-stage lightweight neural virtual try-on.")
    parser.add_argument("--data-root", type=Path, default=Path("data/viton_hd"))
    parser.add_argument("--dataset-type", type=str, default="viton_hd", choices=["viton_hd", "dresscode", "custom"])
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Initial epochs focusing on ClothFlowNet warping.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument("--img-h", type=int, default=384)
    parser.add_argument("--img-w", type=int, default=288)
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision training.")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume training.")
    parser.add_argument("--overfit-limit", type=int, default=0, help="Optional subset cap for local overfit sanity checks.")
    parser.add_argument("--preview-out", type=Path, default=None, help="Optional explicit final preview grid path.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run a 1-step synthetic forward/backward check.")
    args = parser.parse_args()

    device = get_torch_device(args.device, cap_vram=False)
    model = NeuralTryOnPipeline().to(device)
    perceptual = PerceptualLoss(device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=1e-6
    )

    warper_p = sum(p.numel() for p in model.warper.parameters()) / 1e6
    blender_p = sum(p.numel() for p in model.blender.parameters()) / 1e6
    print(
        f"[Train] Params -> ClothFlowNet: {warper_p:.2f}M | TryOnBlenderNet: {blender_p:.2f}M | "
        f"Total: {warper_p + blender_p:.2f}M | fp16={args.fp16}",
        flush=True,
    )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    use_amp = bool(args.fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.dry_run:
        b = 2
        synth = {
            "person": torch.randn(b, 3, args.img_h, args.img_w, device=device).clamp(-1, 1),
            "agnostic_rgb": torch.randn(b, 3, args.img_h, args.img_w, device=device).clamp(-1, 1),
            "agnostic_mask": torch.ones(b, 1, args.img_h, args.img_w, device=device),
            "gt_cloth_mask": torch.ones(b, 1, args.img_h, args.img_w, device=device),
            "pose_heatmaps": torch.zeros(b, NUM_POSE_CHANNELS, args.img_h, args.img_w, device=device),
            "cloth_rgba": torch.rand(b, 4, args.img_h, args.img_w, device=device),
            "skin_mask": torch.zeros(b, 1, args.img_h, args.img_w, device=device),
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(
                synth["cloth_rgba"],
                synth["agnostic_rgb"],
                synth["agnostic_mask"],
                synth["pose_heatmaps"],
                synth["skin_mask"],
            )
            loss, stats = compute_losses(out, synth, perceptual)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ckpt = args.save_dir / "dry_run.pt"
        torch.save({"model": model.state_dict(), "epoch": 0}, ckpt)
        print(f"[DryRun] Step ok | stats={stats} | saved {ckpt}")
        return

    ds_train_full = PairedTryOnDataset(
        args.data_root, dataset_type=args.dataset_type, split=args.split,
        img_h=args.img_h, img_w=args.img_w, augment=(args.overfit_limit == 0), return_heatmaps=False,
    )
    ds_val_full = PairedTryOnDataset(
        args.data_root, dataset_type=args.dataset_type, split=args.split,
        img_h=args.img_h, img_w=args.img_w, augment=False, return_heatmaps=False,
    )
    total_n = len(ds_train_full)
    if total_n == 0:
        raise RuntimeError(f"No samples discovered under {args.data_root} (type={args.dataset_type}, split={args.split}).")

    if args.overfit_limit > 0:
        cap = min(args.overfit_limit, total_n)
        indices = list(range(cap))
        train_ds = Subset(ds_train_full, indices)
        val_ds = Subset(ds_val_full, indices[: min(4, cap)])
    else:
        perm = torch.randperm(total_n, generator=torch.Generator().manual_seed(42)).tolist()
        val_n = max(1, int(round(total_n * args.val_ratio)))
        val_indices = perm[:val_n]
        train_indices = perm[val_n:]
        assert ds_val_full.augment is False, "Validation dataset must have augment=False."
        train_stems = {ds_train_full.samples[i].get("stem", str(ds_train_full.samples[i]["person"])) for i in train_indices}
        val_stems = {ds_val_full.samples[i].get("stem", str(ds_val_full.samples[i]["person"])) for i in val_indices}
        overlap = train_stems & val_stems
        assert len(overlap) == 0, f"Data leakage detected between train and val splits: {overlap}"
        print(f"[Split] train={len(train_indices)} | val={len(val_indices)} | overlap=0 | val_augment={ds_val_full.augment}", flush=True)
        val_ds = Subset(ds_val_full, val_indices)
        train_ds = Subset(ds_train_full, train_indices)

    nw = 0 if args.overfit_limit > 0 else args.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=min(2, nw),
        pin_memory=(device.type == "cuda"),
        persistent_workers=(min(2, nw) > 0),
    )

    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume is not None and args.resume.exists():
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state.get("epoch", 0)) + 1
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        print(f"[Resume] Resumed from {args.resume} at epoch {start_epoch} (best_val={best_val_loss:.4f})")

    t_start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        is_warmup = epoch <= args.warmup_epochs
        running = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            pose_hm = _ensure_pose_heatmaps(batch, args.img_h, args.img_w)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(
                    batch["cloth_rgba"],
                    batch["agnostic_rgb"],
                    batch["agnostic_mask"],
                    pose_hm,
                    batch["skin_mask"],
                )
                loss, stats = compute_losses(out, batch, perceptual, warmup_warper_only=is_warmup)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += stats["total"]

        if not is_warmup:
            scheduler.step()

        train_loss = running / max(len(train_loader), 1)
        val_loss = evaluate(model, val_loader, perceptual, device, use_amp)
        lr_now = optimizer.param_groups[0]["lr"]
        stage_tag = "WARMUP" if is_warmup else "FULL"
        print(
            f"Epoch {epoch:03d}/{args.epochs} [{stage_tag}] | "
            f"train={train_loss:.4f} | val={val_loss:.4f} | lr={lr_now:.2e}",
            flush=True,
        )

        ckpt_payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": min(best_val_loss, val_loss),
        }
        torch.save(ckpt_payload, args.save_dir / "latest.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt_payload, args.save_dir / "best.pt")

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            torch.save(ckpt_payload, args.save_dir / f"vton_epoch_{epoch:03d}.pt")
            preview_p = args.save_dir / f"val_preview_epoch_{epoch:03d}.png"
            save_preview_grid(model, val_loader, device, preview_p)

    if args.preview_out is not None:
        save_preview_grid(model, val_loader, device, args.preview_out)

    elapsed = time.perf_counter() - t_start
    print(f"[Train] Finished in {elapsed / 60.0:.2f} min | Best val loss: {best_val_loss:.4f} -> {args.save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
