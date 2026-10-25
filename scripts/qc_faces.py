"""Comprehensive Quality Control (QC) audit for Dataset v1 (`data/processed_dataset`).

Audits all 1,440 extracted RAVDESS samples by:
1. Re-checking the raw video mid-frame with OpenCV Haar Cascade (to identify silent
   center-crop fallbacks in v1) and MediaPipe FaceDetection (ground-truth detector).
2. Measuring bounding-box IoU between v1's crop region and MediaPipe's detected face.
3. Running MediaPipe FaceDetection directly on the saved 224x224 v1 face tensor.
4. Computing sharpness (Laplacian variance), brightness, and contrast metrics.
5. Verifying acoustic tensor shape and non-emptiness.
6. Exporting `docs/qc/qc_report_v1.csv`, `docs/qc/qc_summary_v1.json`, and visual
   contact sheets for flagged samples and per-actor overview.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import (
    FACE_PAD_RATIO,
    IMG_SIZE,
    PROCESSED_V1_DIR,
    QC_DIR,
    RAW_VIDEO_DIR,
    get_actor_fold,
)


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])

    inter_w = max(0, x_b - x_a)
    inter_h = max(0, y_b - y_a)
    inter_area = float(inter_w * inter_h)
    if inter_area <= 0.0:
        return 0.0

    area_a = float(max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1]))
    area_b = float(max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1]))
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def index_raw_videos(raw_video_dir: Path) -> Dict[str, Path]:
    """Index raw speech-only .mp4 files by their 6-block sample_id."""
    video_index: Dict[str, Path] = {}
    for vpath in raw_video_dir.rglob("*.mp4"):
        parts = vpath.stem.split("-")
        if len(parts) == 7 and parts[1] == "01":
            sample_key = "-".join(parts[1:])
            if sample_key not in video_index or parts[0] == "02":
                video_index[sample_key] = vpath
    return video_index


def get_haar_box(
    frame_bgr: np.ndarray, haar_detector: cv2.CascadeClassifier
) -> Tuple[bool, int, Tuple[int, int, int, int]]:
    """Replicate v1 Haar detection + padding logic and return (detected, n_faces, padded_box)."""
    h_img, w_img = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = haar_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) > 0:
        x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        pad_x, pad_y = int(FACE_PAD_RATIO * w), int(FACE_PAD_RATIO * h)
        x1 = max(0, int(x - pad_x))
        y1 = max(0, int(y - pad_y))
        x2 = min(w_img, int(x + w + pad_x))
        y2 = min(h_img, int(y + h + pad_y))
        return True, len(faces), (x1, y1, x2, y2)

    # Center-crop fallback used in v1
    min_dim = min(h_img, w_img)
    sx, sy = (w_img - min_dim) // 2, (h_img - min_dim) // 2
    return False, 0, (sx, sy, sx + min_dim, sy + min_dim)


def get_mediapipe_box(
    frame_rgb: np.ndarray, mp_detector: mp.solutions.face_detection.FaceDetection
) -> Tuple[bool, float, Optional[Tuple[int, int, int, int]]]:
    """Run MediaPipe FaceDetection and return (detected, best_score, padded_square_box)."""
    h_img, w_img = frame_rgb.shape[:2]
    res = mp_detector.process(frame_rgb)
    if not res.detections:
        return False, 0.0, None

    # Pick highest-confidence detection
    best_det = max(res.detections, key=lambda d: d.score[0])
    score = float(best_det.score[0])
    rel_box = best_det.location_data.relative_bounding_box

    x = rel_box.xmin * w_img
    y = rel_box.ymin * h_img
    w = rel_box.width * w_img
    h = rel_box.height * h_img

    # Add symmetric padding matching v1/v2 convention
    pad_x = FACE_PAD_RATIO * w
    pad_y = FACE_PAD_RATIO * h
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(w_img, int(round(x + w + pad_x)))
    y2 = min(h_img, int(round(y + h + pad_y)))
    return True, score, (x1, y1, x2, y2)


def render_contact_sheet(
    items: List[Tuple[np.ndarray, str]],
    out_path: Path,
    title: str,
    cols: int = 6,
) -> None:
    """Save a visual grid of RGB images with captions."""
    if not items:
        return
    n = len(items)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7))
    if rows == 1 and cols == 1:
        axes_flat = [axes]
    else:
        axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n:
            img_rgb, caption = items[idx]
            ax.imshow(img_rgb)
            ax.set_title(caption, fontsize=7.5)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    QC_DIR.mkdir(parents=True, exist_ok=True)
    csv_v1 = PROCESSED_V1_DIR / "metadata_labels.csv"
    if not csv_v1.exists():
        raise FileNotFoundError(f"v1 metadata not found at {csv_v1}")

    df_v1 = pd.read_csv(csv_v1)
    video_index = index_raw_videos(RAW_VIDEO_DIR)

    haar_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    mp_face_full = mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    )
    mp_face_crop = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5
    )

    records: List[dict] = []
    flagged_previews: List[Tuple[np.ndarray, str]] = []
    actor_representatives: Dict[int, Tuple[np.ndarray, str]] = {}

    for _, row in tqdm(df_v1.iterrows(), total=len(df_v1), desc="QC Audit v1"):
        sample_id = str(row["sample_id"])
        actor_id = int(row["actor_id"])
        emotion_raw = str(row["emotion_raw"])
        fold = get_actor_fold(actor_id)

        face_npy_path = PROCESSED_V1_DIR / str(row["face_npy_path"])
        acou_npy_path = PROCESSED_V1_DIR / str(row["acoustic_npy_path"])

        face_ok_file = face_npy_path.exists()
        acou_ok_file = acou_npy_path.exists()

        face_rgb = np.load(face_npy_path) if face_ok_file else np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        acou_arr = np.load(acou_npy_path) if acou_ok_file else np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

        # Image quality metrics on saved 224x224 crop
        gray_crop = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
        sharpness = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        brightness = float(gray_crop.mean())
        contrast = float(gray_crop.std())

        # MediaPipe check on the 224x224 crop itself
        mp_crop_ok, mp_crop_conf, _ = get_mediapipe_box(face_rgb, mp_face_crop)

        # Raw video mid-frame check (Haar vs MediaPipe)
        vpath = video_index.get(sample_id)
        haar_ok = False
        haar_n_faces = 0
        mp_raw_ok = False
        mp_raw_conf = 0.0
        iou_haar_mp = 0.0
        face_area_ratio = 0.0

        if vpath is not None and vpath.exists():
            cap = cv2.VideoCapture(str(vpath))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            mid_frame = total_frames // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
            ret, frame_bgr = cap.read()
            cap.release()

            if ret and frame_bgr is not None:
                h_raw, w_raw = frame_bgr.shape[:2]
                haar_ok, haar_n_faces, haar_box = get_haar_box(frame_bgr, haar_detector)
                frame_rgb_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_raw_ok, mp_raw_conf, mp_box = get_mediapipe_box(frame_rgb_raw, mp_face_full)
                if mp_box is not None:
                    iou_haar_mp = compute_iou(haar_box, mp_box)
                    bw = max(0, mp_box[2] - mp_box[0])
                    bh = max(0, mp_box[3] - mp_box[1])
                    face_area_ratio = float(bw * bh) / float(h_raw * w_raw)

        # Acoustic checks
        acou_shape_ok = acou_arr.shape == (IMG_SIZE, IMG_SIZE, 3)
        acou_non_empty = bool(acou_arr.std() > 1.0 and not np.isnan(acou_arr).any())

        # Determine QC flags
        reasons: List[str] = []
        if not haar_ok:
            reasons.append("haar_fallback_center_crop")
        if not mp_crop_ok:
            reasons.append("mp_no_face_in_crop")
        elif mp_crop_conf < 0.70:
            reasons.append(f"low_mp_crop_conf({mp_crop_conf:.2f})")
        if mp_raw_ok and iou_haar_mp < 0.50:
            reasons.append(f"low_box_iou({iou_haar_mp:.2f})")
        if sharpness < 25.0:
            reasons.append(f"blurry_lap({sharpness:.1f})")
        if brightness < 25.0 or brightness > 235.0:
            reasons.append(f"extreme_brightness({brightness:.1f})")
        if not (acou_shape_ok and acou_non_empty):
            reasons.append("acoustic_invalid")

        qc_flagged = len(reasons) > 0
        flag_str = ";".join(reasons) if reasons else "OK"

        if qc_flagged and len(flagged_previews) < 72:
            flagged_previews.append(
                (face_rgb, f"{sample_id} (A{actor_id:02d})\n{flag_str[:26]}")
            )
        if actor_id not in actor_representatives:
            actor_representatives[actor_id] = (
                face_rgb,
                f"Actor {actor_id:02d} (F{fold}) | {emotion_raw}\nIoU={iou_haar_mp:.2f} Lap={sharpness:.0f}",
            )

        records.append(
            {
                "sample_id": sample_id,
                "actor_id": actor_id,
                "fold": fold,
                "emotion_raw": emotion_raw,
                "haar_detected_mid": haar_ok,
                "haar_num_faces": haar_n_faces,
                "mp_detected_raw_mid": mp_raw_ok,
                "mp_conf_raw_mid": round(mp_raw_conf, 4),
                "mp_detected_crop": mp_crop_ok,
                "mp_conf_crop": round(mp_crop_conf, 4),
                "bbox_iou_haar_vs_mp": round(iou_haar_mp, 4),
                "face_area_ratio": round(face_area_ratio, 4),
                "sharpness_laplacian": round(sharpness, 2),
                "brightness_mean": round(brightness, 2),
                "contrast_std": round(contrast, 2),
                "acoustic_valid": acou_shape_ok and acou_non_empty,
                "qc_flagged": qc_flagged,
                "qc_reasons": flag_str,
            }
        )

    mp_face_full.close()
    mp_face_crop.close()

    qc_df = pd.DataFrame(records)
    report_csv = QC_DIR / "qc_report_v1.csv"
    qc_df.to_csv(report_csv, index=False)

    # Render contact sheets
    overview_items = [actor_representatives[a] for a in sorted(actor_representatives.keys())]
    render_contact_sheet(
        overview_items,
        QC_DIR / "contact_sheet_actors_overview_v1.png",
        "RAVDESS v1 Overview — 1 Representative Sample per Actor (Actors 01–24)",
        cols=6,
    )
    if flagged_previews:
        render_contact_sheet(
            flagged_previews,
            QC_DIR / "contact_sheet_flagged_v1.png",
            f"Flagged Samples in v1 (Showing {len(flagged_previews)} of {int(qc_df['qc_flagged'].sum())})",
            cols=6,
        )

    summary = {
        "total_samples": int(len(qc_df)),
        "haar_detected_mid_count": int(qc_df["haar_detected_mid"].sum()),
        "haar_fallback_count": int((~qc_df["haar_detected_mid"]).sum()),
        "haar_multi_face_count": int((qc_df["haar_num_faces"] > 1).sum()),
        "mp_detected_raw_mid_count": int(qc_df["mp_detected_raw_mid"].sum()),
        "mp_detected_crop_count": int(qc_df["mp_detected_crop"].sum()),
        "mean_iou_haar_vs_mp": round(float(qc_df["bbox_iou_haar_vs_mp"].mean()), 4),
        "min_iou_haar_vs_mp": round(float(qc_df["bbox_iou_haar_vs_mp"].min()), 4),
        "low_iou_below_0_5_count": int((qc_df["bbox_iou_haar_vs_mp"] < 0.50).sum()),
        "sharpness_laplacian_min": round(float(qc_df["sharpness_laplacian"].min()), 2),
        "sharpness_laplacian_median": round(float(qc_df["sharpness_laplacian"].median()), 2),
        "sharpness_laplacian_mean": round(float(qc_df["sharpness_laplacian"].mean()), 2),
        "acoustic_valid_count": int(qc_df["acoustic_valid"].sum()),
        "total_flagged_count": int(qc_df["qc_flagged"].sum()),
        "flag_reasons_breakdown": qc_df["qc_reasons"].value_counts().to_dict(),
    }
    summary_path = QC_DIR / "qc_summary_v1.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== QC Audit v1 Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
