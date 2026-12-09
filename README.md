# Atelier — Real-Time 2.5D AR Virtual Try-On

Cross-platform, hardware-accelerated 2D/2.5D AR virtual try-on pipeline using **MediaPipe**, **PyTorch** (`cuda` / `mps` / `cpu`), **OpenCV**, and **FastAPI**.

## Cross-Platform Setup

Install PyTorch for your platform first, then install dependencies from `requirements.txt` (requires `ffmpeg` on `PATH` for H.265 video export).

### macOS Apple Silicon (`mps`)
```bash
pip install torch torchvision
pip install -r requirements.txt
```

### Windows / Linux NVIDIA GPU (`cuda`, e.g. RTX 3050 4GB VRAM)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Device Override
By default, `garment_ar/device_utils.py` selects `cuda` -> `mps` -> `cpu` automatically (capping CUDA VRAM usage under `1.5 GB`). Override anytime via `--device` (`auto`, `cuda`, `mps`, `cpu`) or `ATELIER_DEVICE`.

## Project Layout
* `garment_ar/` — Garment ingestion pipeline (`preprocess.py`, `classify.py`, `mesh_cage.py`, `depth_normal.py`, `validate.py`, `device_utils.py`).
* `tryon_frame.py` — Vectorized GPU/MPS 2.5D cylindrical mesh rasterizer, PBR fabric lighting, and single-frame try-on CLI.
* `tryon_video.py` — Video try-on pipeline with adaptive landmark EMA, alternate-frame segmentation cache, and H.265 export.
* `api_server.py` & `web_app/` — FastAPI server (`http://127.0.0.1:8000`) and live webcam WebSocket UI (`/ws/tryon`).
* `scripts/run_video_benchmark.py` — Multi-video benchmark & regression suite with auto-selected HEVC encoding (`hevc_nvenc`, `hevc_videotoolbox`, or `libx265`).

## Quick Start
1. Prepare a garment bundle (optional; `default` is auto-prepared from `assets/samples/garment.jpg`):
   ```bash
   python scripts/prepare_ar_garment.py --input assets/samples/garment.jpg --id default
   ```
2. Run the video benchmark:
   ```bash
   python scripts/run_video_benchmark.py --side-by-side
   ```
3. Launch the live webcam web app:
   ```bash
   uvicorn api_server:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000/` in your browser.
