"""Cross-platform compute device selection, path resolution, and HEVC encoder utilities."""

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parent.parent

_LOGGED_DEVICES: set[str] = set()


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if it is not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def get_torch_device(requested: str | None = None, cap_vram: bool = True):
    """Select active compute device (`cuda` -> `mps` -> `cpu`) with optional override.

    On low-VRAM CUDA GPUs (<= 6.0 GB, e.g., 4 GB RTX 3050) during inference (`cap_vram=True`),
    caps per-process VRAM fraction to <= 1.50 GB. Cloud GPUs (> 6.0 GB) and training (`cap_vram=False`)
    can use full VRAM.
    """
    import torch

    choice = (requested or os.environ.get("ATELIER_DEVICE") or "auto").strip().lower()
    if choice not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported device '{choice}'. Expected one of: auto, cuda, mps, cpu.")

    if choice == "cuda" or (choice == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda', but torch.cuda.is_available() is False.")
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024.0 ** 3)
        cap_note = "full VRAM"
        if cap_vram and total_gb <= 6.0 and total_gb > 1.5:
            frac = min(1.0, 1.5 / total_gb)
            try:
                torch.cuda.set_per_process_memory_fraction(frac, 0)
                cap_note = "cap <= 1.50 GB"
            except Exception:
                pass
        key = f"cuda:{props.name}:{cap_note}"
        if key not in _LOGGED_DEVICES:
            _LOGGED_DEVICES.add(key)
            print(f"[Atelier] Compute device: cuda ({props.name}, {total_gb:.2f} GB VRAM, {cap_note})")
        return device

    if choice == "mps" or (choice == "auto" and torch.backends.mps.is_available()):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but torch.backends.mps.is_available() is False.")
        device = torch.device("mps")
        if "mps" not in _LOGGED_DEVICES:
            _LOGGED_DEVICES.add("mps")
            print("[Atelier] Compute device: mps (Apple Silicon)")
        return device

    device = torch.device("cpu")
    if "cpu" not in _LOGGED_DEVICES:
        _LOGGED_DEVICES.add("cpu")
        print("[Atelier] Compute device: cpu")
    return device


@lru_cache(maxsize=4)
def _probe_ffmpeg_encoders(ffmpeg_bin: str) -> str:
    proc = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True)
    return proc.stdout + "\n" + proc.stderr


def require_ffmpeg() -> str:
    """Return path to `ffmpeg` or raise a clear cross-platform installation error."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg before exporting H.265 video:\n"
            "  - macOS: brew install ffmpeg\n"
            "  - Windows: winget install Gyan.FFmpeg\n"
            "  - Linux: sudo apt install ffmpeg"
        )
    return ffmpeg_bin


def get_hevc_ffmpeg_args(device=None) -> list[str]:
    """Auto-detect best available HEVC encoder (`hevc_nvenc` -> `hevc_videotoolbox` -> `libx265`)."""
    ffmpeg_bin = require_ffmpeg()
    encoders_out = _probe_ffmpeg_encoders(ffmpeg_bin)
    if device is None:
        device = get_torch_device()
    dev_type = getattr(device, "type", str(device)).lower()

    if dev_type == "cuda" and "hevc_nvenc" in encoders_out:
        return ["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "28", "-tag:v", "hvc1"]
    if "hevc_videotoolbox" in encoders_out:
        return ["-c:v", "hevc_videotoolbox", "-q:v", "55", "-tag:v", "hvc1"]
    return ["-c:v", "libx265", "-crf", "28", "-preset", "veryfast", "-tag:v", "hvc1"]


def export_downscaled_hevc(
    src_path: Path,
    dst_path: Path,
    device=None,
    max_height: int = 540,
) -> str:
    """Transcode `src_path` to a compact downscaled H.265 MP4 (`hvc1` tag) and return encoder name."""
    ffmpeg_bin = require_ffmpeg()
    hevc_args = get_hevc_ffmpeg_args(device=device)
    encoder_name = hevc_args[1]
    vf = f"scale=-2:min(ih\\,{int(max_height)})"
    cmd = [
        ffmpeg_bin, "-y", "-i", str(src_path),
        "-vf", vf,
        *hevc_args,
        "-movflags", "+faststart", "-an",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst_path.exists():
        # Fallback to libx265 if hardware encoder fails at runtime
        if encoder_name != "libx265":
            fallback_args = ["-c:v", "libx265", "-crf", "28", "-preset", "veryfast", "-tag:v", "hvc1"]
            cmd = [
                ffmpeg_bin, "-y", "-i", str(src_path),
                "-vf", vf,
                *fallback_args,
                "-movflags", "+faststart", "-an",
                str(dst_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and dst_path.exists():
                return "libx265"
        raise RuntimeError(f"ffmpeg H.265 export failed ({encoder_name}): {proc.stderr[-400:]}")
    return encoder_name
