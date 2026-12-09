# Atelier Virtual Try-On — Pipeline & Architecture Log

## [0.5.0] - 2026-12-04
### Added
- **Full-Frame 3D Scene + Holdout Occluders (`blender_render_server.py`, `api_server.py`):** Added `POST /render_scene` on port `8001` with camera-matched 3D garment placement and invisible `ShaderNodeHoldout` occluders (head, neck, forearms), eliminating 2D perspective stretching on side views.
- **Repository Cleanup (`README.md`, `scripts/`, `prototypes/`):** Moved standalone/synthetic scripts into `scripts/` and `scripts/blender/`, moved earlier browser prototype into `prototypes/web3d/`, and added `README.md`.

## [0.4.0] - 2026-12-04
### Added
- **API-Driven Web App (`api_server.py`, `web_app/index.html`):** Moved all MediaPipe, `rembg`, and OpenCV processing server-side behind FastAPI (`GET /health`, `GET /garments`, `POST /garments/upload`, `POST /tryon/frame`, `WebSocket /ws/tryon`).
- **WebSocket Support:** Installed `websockets==17.4` and fixed frontend error handling so live webcam streaming connects cleanly to `/ws/tryon`.
- **Noisy Background Verification (`verify_noisy_bg.py`):** Verified MediaPipe foreground isolation on a cluttered street/café scene (`assets/samples/noisy_person.jpg`).

### Fixed
- **3D Roll 180° Flip (`extract_mediapipe_3d_poses.py`):** Changed lateral roll calculation to use the torso `up` vector (`atan2(-up[0], up[1])`) instead of `x_axis`, keeping `roll_rad` near `0` even when facing away from the camera.
- **Velocity-Decay Safeguard:** Added angular velocity decay (`yaw_vel *= 0.75`) and visibility-based jump thresholds to prevent overshooting on sudden turns or reversals.

## [0.3.0] - 2026-12-03
### Added
- **Workspace Reorganization:** Organized files into `assets/3d/`, `assets/samples/`, `outputs/videos/`, `outputs/logs/`, `outputs/images/`, and `outputs/frames/`.
- **Blender 3D Asset & Synthetic Data Pipeline:**
  - `blender_create_assets.py`: Generates a rigged 300-frame (30 FPS, 10s) rotating 3D humanoid, `rig_keypoints_log.json`, and `sample_shirt.glb`.
  - `blender_create_pants.py`: Generates `sample_pants.glb`.
  - `blender_render_3d_outfit.py`: Renders 3D `.glb` shirt + pants driven by MediaPipe 3D pose telemetry.

## [0.2.0] - 2026-12-03
### Added
- **Video & Keypoint Pipelines:** Created `tryon_video.py`, `pose_estimator.py`, and `annotate_tryon_video.py` (with landmark smoothing and Yaw/Pitch/Roll HUD).
- **Browser 3D Prototype (`web3d/`):** Initial Three.js + MediaPipe 3D torso alignment prototype.

## [0.1.0] - 2026-12-03
### Added
- **Environment & Single-Frame MVP:** Set up `.venv` (Python 3.11.5 via `uv`) with `mediapipe`, `rembg`, `opencv-python`, `fastapi`, and `uvicorn`; built `tryon_frame.py` for 2D garment extraction and perspective warping.
