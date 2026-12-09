"""Cross-platform downloader & normalizer for VITON-HD and DressCode datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys
import zipfile

import requests
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garment_ar.device_utils import resolve_repo_path

VITON_FULL_REPO = "skush1/viton-hd"
VITON_FULL_ZIP = "zalando-hd-resized.zip"
VITON_SUBSET_REPO = "TryOnVirtual/VITON-HD-TEST"
VITON_REQUIRED_DIRS = (
    "image",
    "agnostic-v3.2",
    "cloth",
    "cloth-mask",
    "openpose_json",
    "image-parse-v3",
)


def _download_url(url: str, dst: Path) -> Path:
    """Download an HTTP/HTTPS or Google Drive URL to `dst`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if "drive.google.com" in url:
        try:
            import gdown
        except ImportError as exc:
            raise RuntimeError("Install `gdown` (`pip install gdown`) to download Google Drive links.") from exc
        out = gdown.download(url, str(dst), quiet=False, fuzzy=True)
        if not out or not dst.exists():
            raise RuntimeError(f"gdown failed to download: {url}")
        return dst

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dst


def _normalize_viton_root(out_root: Path) -> Path:
    """Ensure `out_root/train/{image,agnostic-v3.2,cloth,cloth-mask,openpose_json,image-parse-v3}` exist."""
    train_dir = out_root / "train"
    if (train_dir / "image").is_dir():
        return train_dir
    # Handle nested extraction (e.g. out_root/zalando-hd-resized/train)
    for sub in out_root.rglob("train"):
        if sub.is_dir() and (sub / "image").is_dir():
            if sub != train_dir:
                shutil.move(str(sub), str(train_dir))
            test_sub = sub.parent / "test"
            if test_sub.is_dir() and not (out_root / "test").exists():
                shutil.move(str(test_sub), str(out_root / "test"))
            return train_dir
    raise RuntimeError(f"Could not find `train/image` after extracting VITON-HD into {out_root}")


def download_viton_subset(out_root: Path, subset_count: int = 60, hf_token: str | None = None) -> Path:
    """Download `subset_count` paired VITON-HD samples locally into `data/viton_hd/train/`."""
    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(repo_id=VITON_SUBSET_REPO, repo_type="dataset")
    image_files = sorted(f for f in all_files if f.startswith("image/") and f.lower().endswith((".jpg", ".png")))
    selected_stems = [Path(f).stem for f in image_files[:subset_count]]
    if not selected_stems:
        raise RuntimeError(f"No image pairs found in {VITON_SUBSET_REPO}")

    train_dir = out_root / "train"
    for d in VITON_REQUIRED_DIRS:
        (train_dir / d).mkdir(parents=True, exist_ok=True)

    # Index repo files by stem per folder
    file_set = set(all_files)
    tasks: list[tuple[str, Path]] = []
    for stem in selected_stems:
        candidates = [
            f"image/{stem}.jpg",
            f"agnostic-v3.2/{stem}.jpg",
            f"cloth/{stem}.jpg",
            f"cloth-mask/{stem}.jpg",
            f"openpose_json/{stem}_keypoints.json",
            f"image-parse-v3/{stem}.png",
        ]
        for rel in candidates:
            if rel in file_set:
                dst = train_dir / rel
                if not dst.exists():
                    tasks.append((rel, dst))

    print(f"[Dataset] Downloading {len(selected_stems)} paired VITON-HD samples ({len(tasks)} files) to {train_dir}...")

    def _fetch(item: tuple[str, Path]) -> None:
        rel, dst = item
        cached = Path(hf_hub_download(repo_id=VITON_SUBSET_REPO, filename=rel, repo_type="dataset", token=hf_token))
        shutil.copy2(cached, dst)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_fetch, tasks))

    print(f"[Dataset] VITON-HD subset ready at {train_dir}")
    return train_dir


def download_viton_full(out_root: Path, viton_url: str | None = None, hf_token: str | None = None) -> Path:
    """Download & extract full VITON-HD (`zalando-hd-resized.zip`, ~4.4 GB) into `data/viton_hd/`."""
    out_root.mkdir(parents=True, exist_ok=True)
    if (out_root / "train" / "image").is_dir():
        print(f"[Dataset] VITON-HD already extracted at {out_root / 'train'}")
        return out_root / "train"

    if viton_url:
        zip_path = _download_url(viton_url, out_root / VITON_FULL_ZIP)
    else:
        print(f"[Dataset] Downloading {VITON_FULL_ZIP} from Hugging Face ({VITON_FULL_REPO})...")
        zip_path = Path(
            hf_hub_download(
                repo_id=VITON_FULL_REPO,
                filename=VITON_FULL_ZIP,
                repo_type="dataset",
                local_dir=str(out_root),
                token=hf_token,
            )
        )

    print(f"[Dataset] Extracting {zip_path} -> {out_root}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_root)
    return _normalize_viton_root(out_root)


def download_dresscode(dresscode_url: str, out_root: Path) -> Path:
    """Download & normalize DressCode `upper_body` pairs into `data/dresscode/upper_body/`."""
    out_root.mkdir(parents=True, exist_ok=True)
    archive = _download_url(dresscode_url, out_root / "dresscode_archive.zip")
    extract_tmp = out_root / "_extract"
    extract_tmp.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(extract_tmp)

    target_upper = out_root / "upper_body"
    found = next((p for p in extract_tmp.rglob("upper_body") if p.is_dir() and (p / "images").is_dir()), None)
    if found is not None:
        if target_upper.exists():
            shutil.rmtree(target_upper)
        shutil.move(str(found), str(target_upper))
    else:
        # Handle archives that extract directly to images/ + cloth/
        img_dir = next((p for p in extract_tmp.rglob("images") if p.is_dir()), None)
        if img_dir is None:
            raise RuntimeError(f"Could not find `upper_body/images` inside {dresscode_url}")
        if target_upper.exists():
            shutil.rmtree(target_upper)
        shutil.move(str(img_dir.parent), str(target_upper))

    shutil.rmtree(extract_tmp, ignore_errors=True)
    for req in ("images", "cloth", "cloth_mask", "keypoints", "label_maps"):
        (target_upper / req).mkdir(parents=True, exist_ok=True)
    print(f"[Dataset] DressCode upper_body ready at {target_upper}")
    return target_upper


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & verify VITON-HD / DressCode training datasets.")
    parser.add_argument("--viton-dir", type=Path, default=resolve_repo_path("data/viton_hd"))
    parser.add_argument("--dresscode-dir", type=Path, default=resolve_repo_path("data/dresscode"))
    parser.add_argument("--subset-only", action="store_true", help="Download only ~60 sample pairs for smoke-testing.")
    parser.add_argument("--subset-count", type=int, default=60, help="Number of pairs when --subset-only is set.")
    parser.add_argument("--viton-url", type=str, default=None, help="Optional custom mirror/GDrive URL for VITON-HD zip.")
    parser.add_argument("--dresscode-url", type=str, default=None, help="Optional DressCode archive URL (GDrive/HTTP).")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face token (defaults to HF_TOKEN env var).")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or args.hf_token
    if args.subset_only:
        train_dir = download_viton_subset(args.viton_dir, subset_count=args.subset_count, hf_token=hf_token)
    else:
        train_dir = download_viton_full(args.viton_dir, viton_url=args.viton_url, hf_token=hf_token)

    for d in VITON_REQUIRED_DIRS:
        cnt = len(list((train_dir / d).glob("*")))
        print(f"  {d}: {cnt} files")

    if args.dresscode_url:
        download_dresscode(args.dresscode_url, args.dresscode_dir)


if __name__ == "__main__":
    main()
