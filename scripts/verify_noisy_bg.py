"""Isolate the foreground subject using MediaPipe PoseLandmarker segmentation_masks[0]."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon_frame import detect_pose_and_mask, ensure_pose_model


def main() -> None:
    person_path = Path("assets/samples/noisy_person.jpg")
    out_path = Path("outputs/images/noisy_subject_cutout.png")

    frame_bgr = cv2.imread(str(person_path))
    if frame_bgr is None:
        raise FileNotFoundError(f"Could not read image: {person_path}")

    model_path = ensure_pose_model()
    _, seg_mask = detect_pose_and_mask(frame_bgr, model_path)

    mask = np.clip(np.squeeze(seg_mask), 0.0, 1.0)
    alpha = (mask * 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.dstack([rgb, alpha])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_path)
    print(
        f"Saved subject cutout to {out_path} "
        f"(mask min={mask.min():.3f}, max={mask.max():.3f}, mean={mask.mean():.3f})"
    )


if __name__ == "__main__":
    main()
