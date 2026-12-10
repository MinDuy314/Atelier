"""Two-stage lightweight neural virtual try-on models (`ClothFlowNet` + `TryOnBlenderNet`)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

NUM_KEYPOINTS = 13
BONE_PAIRS = (
    (1, 2),   # shoulder span
    (1, 7),   # left torso
    (2, 8),   # right torso
    (7, 8),   # waist span
    (1, 3),   # left upper arm
    (3, 5),   # left forearm
    (2, 4),   # right upper arm
    (4, 6),   # right forearm
)
NUM_POSE_CHANNELS = NUM_KEYPOINTS + len(BONE_PAIRS)  # 21 channels
POSE_COND_CH = 4 + NUM_POSE_CHANNELS  # agnostic_rgb(3) + agnostic_mask(1) + pose(21) = 25


def build_pose_heatmaps(
    kpts: torch.Tensor,
    img_h: int,
    img_w: int,
    sigma: float = 6.0,
) -> torch.Tensor:
    """Convert `(13, 3)` normalized `(x, y, conf)` keypoints into `(21, H, W)` joint + bone affinity maps."""
    return build_pose_heatmaps_batch(kpts.unsqueeze(0), img_h, img_w, sigma=sigma).squeeze(0)


def build_pose_heatmaps_batch(
    kpts: torch.Tensor,
    img_h: int,
    img_w: int,
    sigma: float = 6.0,
) -> torch.Tensor:
    """Batched GPU/CPU conversion of `(B, 13, 3)` keypoints into `(B, 21, H, W)` joint + bone affinity maps."""
    b = kpts.shape[0]
    device = kpts.device
    ys = torch.arange(img_h, device=device, dtype=torch.float32).view(1, 1, img_h, 1)
    xs = torch.arange(img_w, device=device, dtype=torch.float32).view(1, 1, 1, img_w)

    kx = (kpts[:, :, 0] * float(img_w)).view(b, NUM_KEYPOINTS, 1, 1)
    ky = (kpts[:, :, 1] * float(img_h)).view(b, NUM_KEYPOINTS, 1, 1)
    conf = (kpts[:, :, 2] > 0.05).to(torch.float32)

    dist2 = (xs - kx).pow(2) + (ys - ky).pow(2)
    joint_maps = torch.exp(-dist2 / (2.0 * sigma * sigma)) * conf.view(b, NUM_KEYPOINTS, 1, 1)

    idx_a = torch.tensor([p[0] for p in BONE_PAIRS], device=device, dtype=torch.long)
    idx_b = torch.tensor([p[1] for p in BONE_PAIRS], device=device, dtype=torch.long)
    ax = (kpts[:, idx_a, 0] * float(img_w)).view(b, len(BONE_PAIRS), 1, 1)
    ay = (kpts[:, idx_a, 1] * float(img_h)).view(b, len(BONE_PAIRS), 1, 1)
    bx = (kpts[:, idx_b, 0] * float(img_w)).view(b, len(BONE_PAIRS), 1, 1)
    by = (kpts[:, idx_b, 1] * float(img_h)).view(b, len(BONE_PAIRS), 1, 1)
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby + 1e-6
    t = (((xs - ax) * abx + (ys - ay) * aby) / denom).clamp(0.0, 1.0)
    seg_d2 = (xs - (ax + t * abx)).pow(2) + (ys - (ay + t * aby)).pow(2)
    bone_sigma2 = 2.0 * (sigma * 0.85) ** 2
    valid_pair = (conf[:, idx_a] * conf[:, idx_b]).view(b, len(BONE_PAIRS), 1, 1)
    bone_maps = torch.exp(-seg_d2 / bone_sigma2) * valid_pair

    return torch.cat([joint_maps, bone_maps], dim=1)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    """Residual conv block with Squeeze-and-Excitation attention (~6M–10M VTON capacity)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.skip(x))


class _MultiScaleFPNEncoder(nn.Module):
    """4-stage ResSE feature pyramid encoder (`1/2`, `1/4`, `1/8`, `1/16`)."""

    def __init__(self, in_ch: int, widths: tuple[int, int, int, int]) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.s1 = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            ResSEBlock(c1, c1),
        )
        self.s2 = ResSEBlock(c1, c2, stride=2)
        self.s3 = ResSEBlock(c2, c3, stride=2)
        self.s4 = ResSEBlock(c3, c4, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return f1, f2, f3, f4


class LocalCorrelation2D(nn.Module):
    """Explicit local `(2r+1)x(2r+1)` dot-product correlation between pose and cloth features."""

    def __init__(self, radius: int = 4) -> None:
        super().__init__()
        self.radius = radius
        self.k = 2 * radius + 1

    def _compute(self, pose_feat: torch.Tensor, cloth_feat: torch.Tensor) -> torch.Tensor:
        p_norm = F.normalize(pose_feat, dim=1, eps=1e-6)
        c_norm = F.normalize(cloth_feat, dim=1, eps=1e-6)
        r = self.radius
        b, ch, h, w = p_norm.shape
        if self.training:
            # Single batched unfold + matmul kernel (much faster on CUDA inside checkpoint)
            c_pad = F.pad(c_norm, (r, r, r, r), mode="constant", value=0.0)
            cols = F.unfold(c_pad, kernel_size=self.k, stride=1).view(b, ch, self.k * self.k, h * w)
            p_flat = p_norm.view(b, ch, 1, h * w)
            return (cols * p_flat).sum(dim=1).view(b, self.k * self.k, h, w)
        c_pad = F.pad(c_norm, (r, r, r, r), mode="constant", value=0.0)
        corrs: list[torch.Tensor] = []
        for dy in range(self.k):
            for dx in range(self.k):
                c_shift = c_pad[:, :, dy : dy + h, dx : dx + w]
                corrs.append((p_norm * c_shift).sum(dim=1, keepdim=True))
        return torch.cat(corrs, dim=1)

    def forward(self, pose_feat: torch.Tensor, cloth_feat: torch.Tensor) -> torch.Tensor:
        if self.training and (pose_feat.requires_grad or cloth_feat.requires_grad):
            return checkpoint(
                self._compute, pose_feat, cloth_feat, use_reentrant=False
            )
        return self._compute(pose_feat, cloth_feat)


class ClothFlowNet(nn.Module):
    """Module 1: Coarse-to-fine multi-scale optical flow warper (`1/8 -> 1/4 -> 1/2 -> 1/1`) with correlation."""

    def __init__(self, pose_cond_ch: int = POSE_COND_CH) -> None:
        super().__init__()
        widths = (40, 80, 144, 192)
        self.cloth_enc = _MultiScaleFPNEncoder(4, widths=widths)
        self.pose_enc = _MultiScaleFPNEncoder(pose_cond_ch, widths=widths)
        self.corr3 = LocalCorrelation2D(radius=4)  # 9x9 = 81 channels at 1/8
        self.corr2 = LocalCorrelation2D(radius=2)  # 5x5 = 25 channels at 1/4 residual

        # Coarse 1/8 stage (with explicit 9x9 correlation volume)
        self.dec4 = ResSEBlock(widths[3] * 2, 160)
        self.corr3_proj = nn.Sequential(nn.Conv2d(81, 48, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True))
        self.dec3 = ResSEBlock(160 + widths[2] * 2 + 48, 112)
        self.flow3_head = nn.Conv2d(112, 2, 3, padding=1)

        # 1/4 stage (warped cloth feat + pose feat + 5x5 residual correlation + decoder feat)
        self.corr2_proj = nn.Sequential(nn.Conv2d(25, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.dec2 = ResSEBlock(112 + widths[1] * 2 + 32, 80)
        self.flow2_head = nn.Conv2d(80, 2, 3, padding=1)

        # 1/2 stage
        self.dec1 = ResSEBlock(80 + widths[0] * 2, 56)
        self.flow1_head = nn.Conv2d(56, 2, 3, padding=1)

        # 1/1 full-resolution flow refinement + shade_gain
        self.dec0 = ResSEBlock(56 + 4 + pose_cond_ch, 40)
        self.head0 = nn.Conv2d(40, 3, 3, padding=1)  # (dx_fine, dy_fine, shade_logit)

        for head in (self.flow3_head, self.flow2_head, self.flow1_head, self.head0):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _make_base_grid(b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2)

    def _warp_feat(self, feat: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        grid = self._make_base_grid(b, h, w, feat.device, feat.dtype) + flow.permute(0, 2, 3, 1)
        return F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(
        self,
        cloth_rgba: torch.Tensor,
        person_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict multi-scale refined flow `(B, 2, H, W)`, `shade_gain` `(B, 1, H, W)`, and warped `cloth_rgba`."""
        c1, c2, c3, c4 = self.cloth_enc(cloth_rgba)
        p1, p2, p3, p4 = self.pose_enc(person_cond)

        # 1/16 -> 1/8 coarse flow with explicit 9x9 correlation
        x = self.dec4(torch.cat([c4, p4], dim=1))
        x = F.interpolate(x, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        corr3 = self.corr3_proj(self.corr3(p3, c3))
        x = self.dec3(torch.cat([x, c3, p3, corr3], dim=1))
        flow_3 = torch.tanh(self.flow3_head(x))

        # Warp 1/4 cloth features using upsampled 1/8 flow + 5x5 local correlation
        flow_3_up = F.interpolate(flow_3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        c2_w = self._warp_feat(c2, flow_3_up)
        x = F.interpolate(x, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        corr2 = self.corr2_proj(self.corr2(p2, c2_w))
        x = self.dec2(torch.cat([x, c2_w, p2, corr2], dim=1))
        flow_2 = (flow_3_up + 0.5 * torch.tanh(self.flow2_head(x))).clamp(-1.0, 1.0)

        # Warp 1/2 cloth features using upsampled 1/4 flow
        flow_2_up = F.interpolate(flow_2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        c1_w = self._warp_feat(c1, flow_2_up)
        x = F.interpolate(x, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, c1_w, p1], dim=1))
        flow_1 = (flow_2_up + 0.35 * torch.tanh(self.flow1_head(x))).clamp(-1.0, 1.0)

        # Warp full-res cloth once for crisp 1/1 residual flow refinement
        flow_1_up = F.interpolate(flow_1, size=cloth_rgba.shape[-2:], mode="bilinear", align_corners=False)
        cloth_w0 = self._warp_feat(cloth_rgba, flow_1_up)
        x = F.interpolate(x, size=cloth_rgba.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec0(torch.cat([x, cloth_w0, person_cond], dim=1))
        raw0 = self.head0(x)

        flow = (flow_1_up + 0.20 * torch.tanh(raw0[:, :2])).clamp(-1.0, 1.0)
        shade_gain = 0.4 + 0.9 * torch.sigmoid(raw0[:, 2:3])

        # Sample original crisp flat cloth using final full-res flow (avoids cascaded blur)
        warped = self._warp_feat(cloth_rgba, flow)
        warped_rgb = (warped[:, :3] * shade_gain).clamp(-1.0, 1.0)
        warped_mask = warped[:, 3:4].clamp(0.0, 1.0)
        warped_cloth = torch.cat([warped_rgb, warped_mask], dim=1)
        return flow, shade_gain, warped_cloth


class TryOnBlenderNet(nn.Module):
    """Module 2: ResSE U-Net with full-resolution texture skip connection (`~4.0M` params)."""

    def __init__(self, in_ch: int = 8) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True),
            ResSEBlock(40, 40),
        )
        self.enc2 = ResSEBlock(40, 80, stride=2)
        self.enc3 = ResSEBlock(80, 144, stride=2)
        self.enc4 = ResSEBlock(144, 192, stride=2)
        self.bottleneck = ResSEBlock(192, 256, stride=2)

        self.up4 = ResSEBlock(256 + 192, 160)
        self.up3 = ResSEBlock(160 + 144, 128)
        self.up2 = ResSEBlock(128 + 80, 80)
        self.up1 = ResSEBlock(80 + 40, 40)

        # Full-resolution texture preservation: feed warped_cloth(4ch) + agnostic_rgb(3ch) directly into final refiner
        self.full_res_refine = nn.Sequential(
            ResSEBlock(40 + 7, 40),
            nn.Conv2d(40, 7, 3, padding=1),
        )

    def forward(
        self,
        agnostic_rgb: torch.Tensor,
        warped_cloth_rgba: torch.Tensor,
        skin_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(refined_cloth_rgb, cloth_alpha, body_reconstruct_rgb)` with full-res garment texture skip."""
        x_in = torch.cat([agnostic_rgb, warped_cloth_rgba, skin_mask], dim=1)
        e1 = self.enc1(x_in)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d4 = self.up4(torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.up3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        raw = self.full_res_refine(torch.cat([d1, warped_cloth_rgba, agnostic_rgb], dim=1))
        body_reconstruct_rgb = torch.tanh(raw[:, 0:3])
        refined_cloth_rgb = (warped_cloth_rgba[:, :3] + 0.35 * torch.tanh(raw[:, 3:6])).clamp(-1.0, 1.0)
        warped_m = warped_cloth_rgba[:, 3:4].clamp(0.0, 1.0)
        cloth_alpha = (warped_m * torch.sigmoid(raw[:, 6:7] + 2.0) * (1.0 - 0.85 * skin_mask)).clamp(0.0, 1.0)
        return refined_cloth_rgb, cloth_alpha, body_reconstruct_rgb


class NeuralTryOnPipeline(nn.Module):
    """End-to-end wrapper combining `ClothFlowNet` (`1/8->1/1`) and `TryOnBlenderNet`."""

    def __init__(self) -> None:
        super().__init__()
        self.warper = ClothFlowNet(pose_cond_ch=POSE_COND_CH)
        self.blender = TryOnBlenderNet(in_ch=8)

    def forward(
        self,
        cloth_rgba: torch.Tensor,
        agnostic_rgb: torch.Tensor,
        agnostic_mask: torch.Tensor,
        pose_heatmaps: torch.Tensor,
        skin_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        person_cond = torch.cat([agnostic_rgb, agnostic_mask, pose_heatmaps], dim=1)
        flow, shade_gain, warped_cloth = self.warper(cloth_rgba, person_cond)
        refined_cloth_rgb, cloth_alpha, body_reconstruct_rgb = self.blender(agnostic_rgb, warped_cloth, skin_mask)
        base_person = body_reconstruct_rgb * agnostic_mask + agnostic_rgb * (1.0 - agnostic_mask)
        final_rgb = refined_cloth_rgb * cloth_alpha + base_person * (1.0 - cloth_alpha)
        return {
            "flow": flow,
            "shade_gain": shade_gain,
            "warped_cloth": warped_cloth,
            "comp_rgb": refined_cloth_rgb,
            "comp_alpha": cloth_alpha,
            "body_reconstruct_rgb": body_reconstruct_rgb,
            "final_rgb": final_rgb,
        }
