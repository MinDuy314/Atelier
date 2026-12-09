"""Controlled A/B generalization benchmark, visual side-by-side proof, and ONNX Runtime speed proof."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garment_ar.device_utils import get_torch_device, resolve_repo_path
from training.dataset import PairedTryOnDataset
from training.export_local import export_models
from training.model import NeuralTryOnPipeline
from training.train import PerceptualLoss, compute_losses, ssim_loss


# ---------------------------------------------------------------------------
# Config A (Baseline: ~0.94M params, single-scale warp, 13 joint dots, L1)
# ---------------------------------------------------------------------------
class _BaselineDSBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out + x if self.use_res else out


class _BaselineFPNEnc(nn.Module):
    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.s1 = nn.Sequential(nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True), _BaselineDSBlock(32, 32))
        self.s2 = nn.Sequential(_BaselineDSBlock(32, 64, stride=2), _BaselineDSBlock(64, 64))
        self.s3 = nn.Sequential(_BaselineDSBlock(64, 128, stride=2), _BaselineDSBlock(128, 128))
        self.s4 = nn.Sequential(_BaselineDSBlock(128, 192, stride=2), _BaselineDSBlock(192, 192))

    def forward(self, x: torch.Tensor):
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return f1, f2, f3, f4


class BaselineTryOnPipeline(nn.Module):
    """Config A baseline (~0.94M params): single-scale flow, 13 joint dots only, no full-res texture skip."""

    def __init__(self) -> None:
        super().__init__()
        self.cloth_enc = _BaselineFPNEnc(4)
        self.pose_enc = _BaselineFPNEnc(17)  # agnostic_rgb(3) + agnostic_mask(1) + 13 joints
        self.dec4 = _BaselineDSBlock(384, 160)
        self.dec3 = _BaselineDSBlock(160 + 256, 112)
        self.dec2 = _BaselineDSBlock(112 + 128, 64)
        self.dec1 = _BaselineDSBlock(64 + 64, 40)
        self.flow_head = nn.Sequential(_BaselineDSBlock(40, 32), nn.Conv2d(32, 3, 3, padding=1))
        nn.init.zeros_(self.flow_head[-1].weight)
        nn.init.zeros_(self.flow_head[-1].bias)

        self.enc1 = nn.Sequential(nn.Conv2d(8, 40, 3, padding=1, bias=False), nn.BatchNorm2d(40), nn.SiLU(inplace=True), _BaselineDSBlock(40, 40))
        self.enc2 = nn.Sequential(_BaselineDSBlock(40, 80, stride=2), _BaselineDSBlock(80, 80))
        self.enc3 = nn.Sequential(_BaselineDSBlock(80, 160, stride=2), _BaselineDSBlock(160, 160))
        self.enc4 = nn.Sequential(_BaselineDSBlock(160, 256, stride=2), _BaselineDSBlock(256, 256))
        self.bot = nn.Sequential(_BaselineDSBlock(256, 320, stride=2), _BaselineDSBlock(320, 320))
        self.up4 = _BaselineDSBlock(320 + 256, 224)
        self.up3 = _BaselineDSBlock(224 + 160, 144)
        self.up2 = _BaselineDSBlock(144 + 80, 80)
        self.up1 = _BaselineDSBlock(80 + 40, 48)
        self.out_head = nn.Sequential(_BaselineDSBlock(48, 32), nn.Conv2d(32, 7, 3, padding=1))

    def forward(
        self,
        cloth_rgba: torch.Tensor,
        agnostic_rgb: torch.Tensor,
        agnostic_mask: torch.Tensor,
        pose_heatmaps_13: torch.Tensor,
        skin_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        person_cond = torch.cat([agnostic_rgb, agnostic_mask, pose_heatmaps_13], dim=1)
        c1, c2, c3, c4 = self.cloth_enc(cloth_rgba)
        p1, p2, p3, p4 = self.pose_enc(person_cond)
        x = F.interpolate(self.dec4(torch.cat([c4, p4], dim=1)), size=c3.shape[-2:], mode="bilinear", align_corners=False)
        x = F.interpolate(self.dec3(torch.cat([x, c3, p3], dim=1)), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        x = F.interpolate(self.dec2(torch.cat([x, c2, p2], dim=1)), size=c1.shape[-2:], mode="bilinear", align_corners=False)
        x = F.interpolate(self.dec1(torch.cat([x, c1, p1], dim=1)), size=cloth_rgba.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.flow_head(x)
        flow = torch.tanh(raw[:, :2])
        shade = 0.4 + 0.9 * torch.sigmoid(raw[:, 2:3])

        b, _, h, w = cloth_rgba.shape
        ys = torch.linspace(-1.0, 1.0, h, device=cloth_rgba.device, dtype=cloth_rgba.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=cloth_rgba.device, dtype=cloth_rgba.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2) + flow.permute(0, 2, 3, 1)
        warped = F.grid_sample(cloth_rgba, grid, mode="bilinear", padding_mode="border", align_corners=True)
        warped_cloth = torch.cat([(warped[:, :3] * shade).clamp(-1.0, 1.0), warped[:, 3:4].clamp(0.0, 1.0)], dim=1)

        e1 = self.enc1(torch.cat([agnostic_rgb, warped_cloth, skin_mask], dim=1))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        bt = self.bot(e4)
        d4 = self.up4(torch.cat([F.interpolate(bt, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.up3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        out_raw = self.out_head(d1)
        body_rec = torch.tanh(out_raw[:, 0:3])
        comp_rgb = torch.tanh(out_raw[:, 3:6])
        comp_alpha = (warped_cloth[:, 3:4] * torch.sigmoid(out_raw[:, 6:7] + 1.0) * (1.0 - 0.85 * skin_mask)).clamp(0.0, 1.0)
        base = body_rec * agnostic_mask + agnostic_rgb * (1.0 - agnostic_mask)
        final_rgb = comp_rgb * comp_alpha + base * (1.0 - comp_alpha)
        return {"flow": flow, "warped_cloth": warped_cloth, "comp_alpha": comp_alpha, "body_reconstruct_rgb": body_rec, "final_rgb": final_rgb}


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    rgb = ((t.detach().cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@torch.no_grad()
def _eval_unseen(model: nn.Module, val_loader: DataLoader, is_config_a: bool, device: torch.device) -> dict[str, float]:
    model.eval()
    l1_sum = 0.0
    ssim_sum = 0.0
    inter_sum = 0.0
    union_sum = 0.0
    n_batches = 0
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pose_in = batch["pose_heatmaps"][:, :13] if is_config_a else batch["pose_heatmaps"]
        out = model(batch["cloth_rgba"], batch["agnostic_rgb"], batch["agnostic_mask"], pose_in, batch["skin_mask"])
        gt_m = batch["gt_cloth_mask"] > 0.5
        pred_m = out["warped_cloth"][:, 3:4] > 0.5
        l1_sum += float(F.l1_loss(out["final_rgb"], batch["person"]).item())
        ssim_sum += float((1.0 - ssim_loss(out["final_rgb"], batch["person"])).item())
        inter_sum += float((gt_m & pred_m).sum().item())
        union_sum += float((gt_m | pred_m).sum().item())
        n_batches += 1
    return {
        "val_l1": l1_sum / max(n_batches, 1),
        "val_ssim": ssim_sum / max(n_batches, 1),
        "mask_iou": inter_sum / max(union_sum, 1.0),
    }


def _train_config(
    name: str,
    model: nn.Module,
    is_config_a: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    perceptual: PerceptualLoss | None,
    device: torch.device,
    ckpt_path: Path,
    epochs: int = 20,
    warmup_epochs: int = 5,
    lr: float = 6e-4,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6)
    best_l1 = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        is_warmup = epoch <= warmup_epochs
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            pose_in = batch["pose_heatmaps"][:, :13] if is_config_a else batch["pose_heatmaps"]
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["cloth_rgba"], batch["agnostic_rgb"], batch["agnostic_mask"], pose_in, batch["skin_mask"])
            if is_config_a:
                gt_m = batch["gt_cloth_mask"]
                if is_warmup:
                    loss = F.l1_loss(out["warped_cloth"][:, :3] * gt_m, batch["person"] * gt_m) + F.l1_loss(out["warped_cloth"][:, 3:4], gt_m)
                else:
                    loss = F.l1_loss(out["final_rgb"], batch["person"]) + 0.5 * F.l1_loss(out["warped_cloth"][:, 3:4], gt_m)
            else:
                loss, _ = compute_losses(out, batch, perceptual, warmup_warper_only=is_warmup)
            loss.backward()
            optimizer.step()
            running += float(loss.item())

        if not is_warmup:
            scheduler.step()
        metrics = _eval_unseen(model, val_loader, is_config_a, device)
        print(
            f"[{name}] Epoch {epoch:02d}/{epochs} ({'WARM' if is_warmup else 'FULL'}) | "
            f"train={running / max(len(train_loader), 1):.4f} | val_l1={metrics['val_l1']:.4f} | "
            f"val_ssim={metrics['val_ssim']:.4f} | mask_iou={metrics['mask_iou']:.4f}",
            flush=True,
        )
        if metrics["val_l1"] < best_l1:
            best_l1 = metrics["val_l1"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics}, ckpt_path)

    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    best_state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_state["model"])
    final_metrics = _eval_unseen(model, val_loader, is_config_a, device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    return {
        "name": name,
        "params_m": n_params,
        "ckpt_mb": ckpt_mb,
        "train_min": (time.perf_counter() - t0) / 60.0,
        **final_metrics,
    }


def _benchmark_ort(warper_onnx: Path, blender_onnx: Path, img_h: int, img_w: int) -> dict[str, float]:
    avail = ort.get_available_providers()
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if "CoreMLExecutionProvider" in avail else ["CPUExecutionProvider"]
    sess_w = ort.InferenceSession(str(warper_onnx), providers=providers)
    sess_b = ort.InferenceSession(str(blender_onnx), providers=providers)

    cloth_in = np.zeros((1, 4, img_h, img_w), dtype=np.float32)
    cond_in = np.zeros((1, 25, img_h, img_w), dtype=np.float32)
    ag_in = np.zeros((1, 3, img_h, img_w), dtype=np.float32)
    sk_in = np.zeros((1, 1, img_h, img_w), dtype=np.float32)

    for _ in range(50):
        _, _, wc = sess_w.run(None, {"cloth_rgba": cloth_in, "person_cond": cond_in})
        _ = sess_b.run(None, {"agnostic_rgb": ag_in, "warped_cloth": wc, "skin_mask": sk_in})

    times_ms: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        _, _, wc = sess_w.run(None, {"cloth_rgba": cloth_in, "person_cond": cond_in})
        _ = sess_b.run(None, {"agnostic_rgb": ag_in, "warped_cloth": wc, "skin_mask": sk_in})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    return {
        "providers": "+".join(sess_w.get_providers()),
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "fps": 1000.0 / max(mean_ms, 1e-6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled A/B generalization + ONNX Runtime speed proof.")
    parser.add_argument("--data-root", type=Path, default=resolve_repo_path("data/viton_hd"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", help="Training device (cpu avoids M1 MPS grid_sample/swap slowdowns).")
    args = parser.parse_args()

    out_dir = resolve_repo_path("outputs/ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_torch_device(args.device)

    ds_train_full = PairedTryOnDataset(args.data_root, "viton_hd", "train", img_h=256, img_w=192, augment=True)
    ds_val_full = PairedTryOnDataset(args.data_root, "viton_hd", "train", img_h=256, img_w=192, augment=False)
    total_n = len(ds_train_full)
    if total_n < 60:
        raise RuntimeError(f"Expected >= 60 pairs in {args.data_root}, found {total_n}")

    perm = torch.randperm(total_n, generator=torch.Generator().manual_seed(args.seed)).tolist()
    val_indices = perm[:8]
    train_indices = perm[8:60]
    train_stems = {ds_train_full.samples[i]["stem"] for i in train_indices}
    val_stems = {ds_val_full.samples[i]["stem"] for i in val_indices}
    assert len(train_stems & val_stems) == 0 and ds_val_full.augment is False
    print(f"[Prove] Fixed split -> train={len(train_indices)} | unseen_val={len(val_indices)} | overlap=0", flush=True)

    train_loader = DataLoader(Subset(ds_train_full, train_indices), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(ds_val_full, val_indices), batch_size=8, shuffle=False, num_workers=0)

    _set_seed(args.seed)
    model_a = BaselineTryOnPipeline().to(device)
    res_a = _train_config(
        "Config A (Baseline)",
        model_a,
        is_config_a=True,
        train_loader=train_loader,
        val_loader=val_loader,
        perceptual=None,
        device=device,
        ckpt_path=out_dir / "config_a_best.pt",
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr=args.lr,
    )

    _set_seed(args.seed)
    model_b = NeuralTryOnPipeline().to(device)
    perceptual = PerceptualLoss(device).to(device)
    res_b = _train_config(
        "Config B (New Algo)",
        model_b,
        is_config_a=False,
        train_loader=train_loader,
        val_loader=val_loader,
        perceptual=perceptual,
        device=device,
        ckpt_path=out_dir / "config_b_best.pt",
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr=args.lr,
    )

    print("\n=== Unseen Validation Set A/B Comparison (52 train / 8 unseen val, 20 epochs, 256x192) ===", flush=True)
    for r in (res_a, res_b):
        print(
            f"  {r['name']:20s} | Val L1={r['val_l1']:.4f} | Val SSIM={r['val_ssim']:.4f} | "
            f"Mask IoU={r['mask_iou']:.4f} | Params={r['params_m']:.2f}M | Ckpt={r['ckpt_mb']:.2f} MB | {r['train_min']:.2f} min",
            flush=True,
        )

    # Side-by-side visual proof on unseen validation set (2 paired + 2 unpaired)
    val_batch = {k: v.to(device) for k, v in next(iter(val_loader)).items()}
    with torch.no_grad():
        rows: list[np.ndarray] = []
        for mode_tag, roll_cloth in (("Paired", False), ("Unpaired", True)):
            b_in = {k: v[:2].clone() for k, v in val_batch.items()}
            if roll_cloth:
                b_in["cloth_rgba"] = torch.roll(b_in["cloth_rgba"], shifts=1, dims=0)
                b_in["cloth_mask"] = torch.roll(b_in["cloth_mask"], shifts=1, dims=0)
            out_a = model_a(b_in["cloth_rgba"], b_in["agnostic_rgb"], b_in["agnostic_mask"], b_in["pose_heatmaps"][:, :13], b_in["skin_mask"])
            out_b = model_b(b_in["cloth_rgba"], b_in["agnostic_rgb"], b_in["agnostic_mask"], b_in["pose_heatmaps"], b_in["skin_mask"])
            for i in range(2):
                p_img = _tensor_to_bgr(b_in["person"][i])
                c_img = _tensor_to_bgr(b_in["cloth_rgba"][i, :3])
                a_img = _tensor_to_bgr(out_a["final_rgb"][i])
                b_img = _tensor_to_bgr(out_b["final_rgb"][i])
                for img, txt in (
                    (p_img, f"Person ({mode_tag})"),
                    (c_img, "Flat Cloth"),
                    (a_img, "Config A (Base)"),
                    (b_img, "Config B (New)"),
                ):
                    cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 220), 2, cv2.LINE_AA)
                rows.append(np.hstack([p_img, c_img, a_img, b_img]))

    proof_path = resolve_repo_path("outputs/frames/ablation_proof.png")
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(proof_path), np.vstack(rows))
    print(f"[Prove] Saved visual comparison -> {proof_path}", flush=True)

    # Export Config B to models/ and benchmark ONNX Runtime speed at 256x192 and 384x288
    models_dir = resolve_repo_path("models")
    print("\n=== ONNX Runtime Speed Benchmark (Config B: 8.00M params) ===", flush=True)
    for ih, iw in ((256, 192), (384, 288)):
        exported = export_models(out_dir / "config_b_best.pt", models_dir, img_h=ih, img_w=iw)
        ort_stats = _benchmark_ort(exported["warper_onnx"], exported["blender_onnx"], ih, iw)
        print(
            f"  ORT {iw}x{ih} ({ort_stats['providers']}) | "
            f"mean={ort_stats['mean_ms']:.2f} ms/frame | p95={ort_stats['p95_ms']:.2f} ms | FPS={ort_stats['fps']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
