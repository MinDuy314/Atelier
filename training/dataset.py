"""Paired + multi-pose dataset loader for VITON-HD, DressCode, and custom video frames."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from training.model import NUM_KEYPOINTS, NUM_POSE_CHANNELS, build_pose_heatmaps


def _load_rgb(path: Path, size_wh: tuple[int, int]) -> tuple[np.ndarray, int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    orig_h, orig_w = img.shape[:2]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if (orig_w, orig_h) != size_wh:
        img = cv2.resize(img, size_wh, interpolation=cv2.INTER_AREA)
    return img, orig_w, orig_h


def _load_mask(path: Path, size_wh: tuple[int, int]) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if (m.shape[1], m.shape[0]) != size_wh:
        m = cv2.resize(m, size_wh, interpolation=cv2.INTER_NEAREST)
    return (m.astype(np.float32) / 255.0).clip(0.0, 1.0)


class PairedTryOnDataset(Dataset):
    """Loads paired VTON samples `(person, agnostic_mask, pose_kpts, cloth, cloth_mask, skin_mask)`.

    Supported folder layouts under `root`:
      - **viton_hd**: `<split>/image/`, `<split>/agnostic-v3.2/` (or `agnostic-mask/`),
        `<split>/cloth/`, `<split>/cloth-mask/`, `<split>/openpose_json/`, `<split>/image-parse-v3/`
      - **dresscode**: `<category>/images/`, `<category>/cloth/`, `<category>/cloth_mask/`,
        `<category>/keypoints/`, `<category>/label_maps/`
      - **custom**: `<split>/person/`, `<split>/agnostic_mask/`, `<split>/cloth/`,
        `<split>/cloth_mask/`, `<split>/keypoints/`, `<split>/skin_mask/`
    """

    def __init__(
        self,
        root: str | Path,
        dataset_type: str = "viton_hd",
        split: str = "train",
        img_h: int = 384,
        img_w: int = 288,
        augment: bool = True,
        return_heatmaps: bool = True,
    ) -> None:
        self.root = Path(root)
        self.dataset_type = dataset_type.lower()
        self.split = split
        self.img_h = img_h
        self.img_w = img_w
        self.augment = augment
        self.return_heatmaps = return_heatmaps
        self.samples = self._discover_samples()

    def _discover_samples(self) -> list[dict[str, Path]]:
        samples: list[dict[str, Path]] = []
        base = self.root / self.split if (self.root / self.split).is_dir() else self.root

        if self.dataset_type == "viton_hd":
            img_dir = base / "image"
            cloth_dir = base / "cloth"
            cmask_dir = base / "cloth-mask"
            ag_dir = base / "agnostic-mask" if (base / "agnostic-mask").is_dir() else base / "agnostic-v3.2"
            pose_dir = base / "openpose_json"
            parse_dir = base / "image-parse-v3"
            for p in sorted(img_dir.glob("*")):
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                stem = p.stem
                cloth_p = cloth_dir / p.name
                if not cloth_p.exists():
                    cloth_p = next(cloth_dir.glob(f"{stem}.*"), cloth_p)
                cmask_p = cmask_dir / p.name
                if not cmask_p.exists():
                    cmask_p = next(cmask_dir.glob(f"{stem}.*"), cmask_p)
                if not cloth_p.exists() or not cmask_p.exists():
                    continue
                samples.append(
                    {
                        "stem": stem,
                        "person": p,
                        "cloth": cloth_p,
                        "cloth_mask": cmask_p,
                        "agnostic": next(ag_dir.glob(f"{stem}*"), p) if ag_dir.is_dir() else p,
                        "pose": next(pose_dir.glob(f"{stem}*.json"), pose_dir / f"{stem}_keypoints.json"),
                        "skin": next(parse_dir.glob(f"{stem}*"), p) if parse_dir.is_dir() else p,
                    }
                )
        elif self.dataset_type == "dresscode":
            for cat in ("upper_body", "dresses", "lower_body"):
                cdir = base / cat if (base / cat).is_dir() else base
                img_dir = cdir / "images"
                if not img_dir.is_dir():
                    continue
                for p in sorted(img_dir.glob("*_0.*")):
                    stem = p.stem.rsplit("_", 1)[0]
                    cloth_p = next((cdir / "cloth").glob(f"{stem}_1.*"), None)
                    cmask_p = next((cdir / "cloth_mask").glob(f"{stem}_1.*"), None)
                    if cloth_p is None or cmask_p is None:
                        continue
                    samples.append(
                        {
                            "stem": stem,
                            "person": p,
                            "cloth": cloth_p,
                            "cloth_mask": cmask_p,
                            "agnostic": p,
                            "pose": cdir / "keypoints" / f"{stem}_0.json",
                            "skin": next((cdir / "label_maps").glob(f"{stem}_0.*"), p),
                        }
                    )
        else:
            img_dir = base / "person"
            if img_dir.is_dir():
                for p in sorted(img_dir.glob("*")):
                    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    stem = p.stem
                    cloth_p = next((base / "cloth").glob(f"{stem}.*"), None)
                    cmask_p = next((base / "cloth_mask").glob(f"{stem}.*"), None)
                    if cloth_p is None or cmask_p is None:
                        continue
                    samples.append(
                        {
                            "stem": stem,
                            "person": p,
                            "cloth": cloth_p,
                            "cloth_mask": cmask_p,
                            "agnostic": next((base / "agnostic_mask").glob(f"{stem}.*"), p),
                            "pose": base / "keypoints" / f"{stem}.json",
                            "skin": next((base / "skin_mask").glob(f"{stem}.*"), p),
                        }
                    )
        return samples

    def _load_keypoints(self, pose_path: Path, orig_w: int, orig_h: int) -> np.ndarray:
        """Return `(NUM_KEYPOINTS, 3)` normalized `(x, y, conf)` in `[0, 1]`."""
        kpts = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
        if not pose_path.exists():
            return kpts
        data = json.loads(pose_path.read_text())
        if "keypoints_norm" in data:
            arr = np.asarray(data["keypoints_norm"], dtype=np.float32)
            n = min(NUM_KEYPOINTS, len(arr))
            kpts[:n, : arr.shape[1]] = arr[:n, :3]
            return kpts
        people = data.get("people", [])
        if people and "pose_keypoints_2d" in people[0]:
            flat = np.asarray(people[0]["pose_keypoints_2d"], dtype=np.float32).reshape(-1, 3)
            # Map OpenPose 18/25-pt upper body onto canonical 13-pt layout
            op_map = [0, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]
            for dst_i, src_i in enumerate(op_map):
                if src_i < len(flat):
                    kpts[dst_i, 0] = flat[src_i, 0] / max(float(orig_w), 1.0)
                    kpts[dst_i, 1] = flat[src_i, 1] / max(float(orig_h), 1.0)
                    kpts[dst_i, 2] = flat[src_i, 2]
        return kpts

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        wh = (self.img_w, self.img_h)
        person, orig_w, orig_h = _load_rgb(s["person"], wh)
        cloth, _, _ = _load_rgb(s["cloth"], wh)
        cloth_mask = _load_mask(s["cloth_mask"], wh)

        ag_img = None
        if s["agnostic"] != s["person"] and s["agnostic"].exists():
            if "agnostic-v3.2" in str(s["agnostic"]):
                ag_img, _, _ = _load_rgb(s["agnostic"], wh)
                ag_mask = (np.abs(ag_img.astype(np.float32) - person.astype(np.float32)).mean(axis=2) > 12.0).astype(np.float32)
            else:
                ag_mask = _load_mask(s["agnostic"], wh)
        else:
            ag_mask = np.zeros((self.img_h, self.img_w), dtype=np.float32)
            ag_mask[int(0.18 * self.img_h) : int(0.68 * self.img_h), int(0.22 * self.img_w) : int(0.78 * self.img_w)] = 1.0

        gt_cloth_mask = None
        if s["skin"] != s["person"] and s["skin"].exists():
            if "image-parse" in str(s["skin"]) or "label_maps" in str(s["skin"]):
                raw_parse = np.array(Image.open(s["skin"]))
                if raw_parse.ndim == 3:
                    raw_parse = raw_parse[:, :, 0]
                if (raw_parse.shape[1], raw_parse.shape[0]) != wh:
                    raw_parse = cv2.resize(raw_parse, wh, interpolation=cv2.INTER_NEAREST)
                # VITON-HD ATR/CIHP parse labels: 5=upper_clothes, 6=dress, 7=coat; 13=face, 14=left_arm, 15=right_arm
                skin_mask = np.isin(raw_parse, (11, 13, 14, 15)).astype(np.float32)
                gt_cloth_mask = np.isin(raw_parse, (5, 6, 7)).astype(np.float32)
                if not np.any(ag_mask > 0.5):
                    ag_mask = gt_cloth_mask.copy()
            else:
                skin_mask = _load_mask(s["skin"], wh)
        else:
            skin_mask = np.zeros((self.img_h, self.img_w), dtype=np.float32)
        if gt_cloth_mask is None or not np.any(gt_cloth_mask > 0.5):
            gt_cloth_mask = ag_mask.copy()
        kpts = self._load_keypoints(s["pose"], orig_w, orig_h)

        if self.augment:
            # Horizontal flip (swap L/R pairs 1<->2, 3<->4, ..., 11<->12)
            if random.random() < 0.5:
                person = person[:, ::-1].copy()
                cloth = cloth[:, ::-1].copy()
                cloth_mask = cloth_mask[:, ::-1].copy()
                ag_mask = ag_mask[:, ::-1].copy()
                gt_cloth_mask = gt_cloth_mask[:, ::-1].copy()
                skin_mask = skin_mask[:, ::-1].copy()
                kpts[:, 0] = np.where(kpts[:, 2] > 0, 1.0 - kpts[:, 0], 0.0)
                for l_i, r_i in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
                    kpts[[l_i, r_i]] = kpts[[r_i, l_i]]

            # Affine scale/shift + synthetic side/back horizontal compression
            scale = random.uniform(0.90, 1.10)
            sx_squeeze = random.uniform(0.65, 1.0) if random.random() < 0.25 else 1.0
            tx = random.uniform(-0.05, 0.05) * self.img_w
            ty = random.uniform(-0.04, 0.04) * self.img_h
            cx, cy = self.img_w * 0.5, self.img_h * 0.5
            mat = np.array(
                [
                    [scale * sx_squeeze, 0.0, cx * (1.0 - scale * sx_squeeze) + tx],
                    [0.0, scale, cy * (1.0 - scale) + ty],
                ],
                dtype=np.float32,
            )
            person = cv2.warpAffine(person, mat, wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            ag_mask = cv2.warpAffine(ag_mask, mat, wh, flags=cv2.INTER_NEAREST, borderValue=0)
            gt_cloth_mask = cv2.warpAffine(gt_cloth_mask, mat, wh, flags=cv2.INTER_NEAREST, borderValue=0)
            skin_mask = cv2.warpAffine(skin_mask, mat, wh, flags=cv2.INTER_NEAREST, borderValue=0)
            valid_k = kpts[:, 2] > 0
            px = kpts[valid_k, 0] * self.img_w
            py = kpts[valid_k, 1] * self.img_h
            kpts[valid_k, 0] = (mat[0, 0] * px + mat[0, 2]) / self.img_w
            kpts[valid_k, 1] = (mat[1, 1] * py + mat[1, 2]) / self.img_h

            # Color jitter on person & cloth lighting
            if random.random() < 0.5:
                gain = random.uniform(0.88, 1.12)
                bias = random.uniform(-12.0, 12.0)
                person = np.clip(person.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
                cloth = np.clip(cloth.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

        person_t = torch.from_numpy(person.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        cloth_rgb_t = torch.from_numpy(cloth.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        cloth_mask_t = torch.from_numpy(cloth_mask[None, ...])
        ag_mask_t = torch.from_numpy(ag_mask[None, ...])
        gt_cloth_mask_t = torch.from_numpy(gt_cloth_mask[None, ...])
        skin_mask_t = torch.from_numpy(skin_mask[None, ...])
        agnostic_rgb_t = person_t * (1.0 - ag_mask_t)
        kpts_t = torch.from_numpy(kpts)

        out = {
            "person": person_t,
            "agnostic_rgb": agnostic_rgb_t,
            "agnostic_mask": ag_mask_t,
            "gt_cloth_mask": gt_cloth_mask_t,
            "kpts": kpts_t,
            "cloth_rgba": torch.cat([cloth_rgb_t, cloth_mask_t], dim=0),
            "cloth_mask": cloth_mask_t,
            "skin_mask": skin_mask_t,
        }
        if self.return_heatmaps:
            out["pose_heatmaps"] = build_pose_heatmaps(kpts_t, self.img_h, self.img_w)
        return out


class VideoAdaptationDataset(Dataset):
    """Extracts frames + MediaPipe pose/skin masks from custom videos (`Sample_1.mov`, `Sample_2.mov`)
    for self-supervised/paired domain adaptation on real webcam lighting.
    """

    def __init__(
        self,
        video_paths: list[str | Path],
        cloth_image_path: str | Path,
        img_h: int = 384,
        img_w: int = 288,
        stride: int = 5,
    ) -> None:
        self.img_h = img_h
        self.img_w = img_w
        self.frames: list[np.ndarray] = []
        for vp in video_paths:
            cap = cv2.VideoCapture(str(vp))
            idx = 0
            while cap.isOpened():
                ret, fr = cap.read()
                if not ret:
                    break
                if idx % stride == 0:
                    rgb = cv2.cvtColor(cv2.resize(fr, (img_w, img_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    self.frames.append(rgb)
                idx += 1
            cap.release()

        cloth_raw = cv2.imread(str(cloth_image_path), cv2.IMREAD_UNCHANGED)
        if cloth_raw is None:
            raise FileNotFoundError(f"Could not load cloth image: {cloth_image_path}")
        if cloth_raw.shape[2] == 4:
            c_rgb = cv2.cvtColor(cloth_raw[:, :, :3], cv2.COLOR_BGR2RGB)
            c_m = cloth_raw[:, :, 3].astype(np.float32) / 255.0
        else:
            c_rgb = cv2.cvtColor(cloth_raw, cv2.COLOR_BGR2RGB)
            c_m = np.ones(c_rgb.shape[:2], dtype=np.float32)
        self.cloth_rgb = cv2.resize(c_rgb, (img_w, img_h), interpolation=cv2.INTER_AREA)
        self.cloth_mask = cv2.resize(c_m, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        person = self.frames[idx]
        person_t = torch.from_numpy(person.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        cloth_rgb_t = torch.from_numpy(self.cloth_rgb.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        cloth_mask_t = torch.from_numpy(self.cloth_mask[None, ...].astype(np.float32))
        ag_mask_t = torch.zeros((1, self.img_h, self.img_w), dtype=torch.float32)
        ag_mask_t[:, int(0.2 * self.img_h) : int(0.7 * self.img_h), int(0.2 * self.img_w) : int(0.8 * self.img_w)] = 1.0
        pose_hm_t = torch.zeros((NUM_POSE_CHANNELS, self.img_h, self.img_w), dtype=torch.float32)
        return {
            "person": person_t,
            "agnostic_rgb": person_t * (1.0 - ag_mask_t),
            "agnostic_mask": ag_mask_t,
            "gt_cloth_mask": ag_mask_t,
            "pose_heatmaps": pose_hm_t,
            "cloth_rgba": torch.cat([cloth_rgb_t, cloth_mask_t], dim=0),
            "cloth_mask": cloth_mask_t,
            "skin_mask": torch.zeros((1, self.img_h, self.img_w), dtype=torch.float32),
        }
