"""Dataset v2 Extraction Pipeline (`data/processed_v2`).

Upgrades over v1 (`data/processed_dataset`):
1. Non-destructive: writes to `data/processed_v2/`, preserving v1 for comparison.
2. Multi-frame facial sampling: extracts 5 frames across 30%–70% of video duration
   -> shape `(5, 224, 224, 3)` uint8 RGB.
3. High-accuracy face detection: uses MediaPipe FaceDetection (full-range + short-range)
   with temporal bounding-box interpolation across the clip if a single frame misses,
   and Haar Cascade only as last-resort fallback (explicitly logged in metadata).
4. Energy-preserving acoustic features: computes Log-Mel Spectrogram (`ref=1.0` instead
   of `ref=np.max`), MFCC (40), and Delta-MFCC without destructive per-sample min-max
   scaling -> shape `(3, 224, 224)` float16 (`[log_mel, mfcc, delta_mfcc]`).
5. Subject-independent 6-fold CV assignment (`fold` in 0..5) + fold-specific channel
   normalization statistics (`acoustic_norm_stats.json`) computed strictly on training
   folds to prevent data leakage.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import (
    AUDIO_DURATION,
    FACE_PAD_RATIO,
    FMAX,
    FRAME_POSITIONS,
    HOP_LENGTH,
    IMG_SIZE,
    LABEL_SCHEMA,
    N_FFT,
    N_FRAMES,
    N_MELS,
    N_MFCC,
    NUM_FOLDS,
    PROCESSED_V2_DIR,
    QC_DIR,
    RAW_AUDIO_DIR,
    RAW_VIDEO_DIR,
    SAMPLE_RATE,
    TRIM_TOP_DB,
    get_actor_fold,
    get_fold_splits,
    get_legacy_split,
)

# Worker-local detectors (initialized once per worker process)
_MP_DETECTOR_FULL = None
_MP_DETECTOR_SHORT = None
_HAAR_DETECTOR = None


def _init_worker() -> None:
    """Initialize MediaPipe and Haar detectors once per worker process."""
    global _MP_DETECTOR_FULL, _MP_DETECTOR_SHORT, _HAAR_DETECTOR
    import mediapipe as mp

    _MP_DETECTOR_FULL = mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    )
    _MP_DETECTOR_SHORT = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5
    )
    _HAAR_DETECTOR = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


def _detect_face_box_rgb(
    frame_rgb: np.ndarray,
) -> Tuple[Optional[Tuple[int, int, int, int]], float, str]:
    """Detect face box (x1, y1, x2, y2) with padding using MediaPipe then Haar."""
    h_img, w_img = frame_rgb.shape[:2]

    for det_name, detector in (
        ("mediapipe_full", _MP_DETECTOR_FULL),
        ("mediapipe_short", _MP_DETECTOR_SHORT),
    ):
        res = detector.process(frame_rgb)
        if res.detections:
            best = max(res.detections, key=lambda d: d.score[0])
            score = float(best.score[0])
            rb = best.location_data.relative_bounding_box
            x = rb.xmin * w_img
            y = rb.ymin * h_img
            w = rb.width * w_img
            h = rb.height * h_img
            pad_x = FACE_PAD_RATIO * w
            pad_y = FACE_PAD_RATIO * h
            x1 = max(0, int(round(x - pad_x)))
            y1 = max(0, int(round(y - pad_y)))
            x2 = min(w_img, int(round(x + w + pad_x)))
            y2 = min(h_img, int(round(y + h + pad_y)))
            if x2 > x1 + 20 and y2 > y1 + 20:
                return (x1, y1, x2, y2), score, det_name

    # Secondary fallback: Haar Cascade
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = _HAAR_DETECTOR.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) > 0:
        x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        pad_x, pad_y = int(FACE_PAD_RATIO * w), int(FACE_PAD_RATIO * h)
        x1 = max(0, int(x - pad_x))
        y1 = max(0, int(y - pad_y))
        x2 = min(w_img, int(x + w + pad_x))
        y2 = min(h_img, int(y + h + pad_y))
        return (x1, y1, x2, y2), 0.50, "haar"

    return None, 0.0, "none"


def extract_multiframe_faces(
    video_path: Path,
    target_size: int = IMG_SIZE,
    positions: Tuple[float, ...] = FRAME_POSITIONS,
) -> Optional[Tuple[np.ndarray, int, float, float, str]]:
    """Extract N_FRAMES RGB crops `(N_FRAMES, 224, 224, 3)` uint8 from a video."""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None

    raw_frames_rgb: List[np.ndarray] = []
    boxes: List[Optional[Tuple[int, int, int, int]]] = []
    confs: List[float] = []
    methods: List[str] = []

    for pos in positions:
        f_idx = min(max(0, int(round(pos * (total_frames - 1)))), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame_bgr = cap.read()
        if not ret or frame_bgr is None:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        box, conf, method = _detect_face_box_rgb(frame_rgb)
        raw_frames_rgb.append(frame_rgb)
        boxes.append(box)
        confs.append(conf)
        methods.append(method)

    cap.release()
    if len(raw_frames_rgb) != len(positions):
        return None

    # If any frame missed detection, interpolate using median box of detected frames in clip
    valid_boxes = [b for b in boxes if b is not None]
    n_valid = len(valid_boxes)
    if valid_boxes:
        median_box = tuple(int(round(np.median([b[i] for b in valid_boxes]))) for i in range(4))
    else:
        h_img, w_img = raw_frames_rgb[0].shape[:2]
        min_dim = min(h_img, w_img)
        sx, sy = (w_img - min_dim) // 2, (h_img - min_dim) // 2
        median_box = (sx, sy, sx + min_dim, sy + min_dim)

    crops_rgb: List[np.ndarray] = []
    sharpness_vals: List[float] = []
    for frame_rgb, box in zip(raw_frames_rgb, boxes):
        use_box = box if box is not None else median_box
        x1, y1, x2, y2 = use_box
        crop = frame_rgb[y1:y2, x1:x2]
        crop_resized = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
        crops_rgb.append(crop_resized)
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_RGB2GRAY)
        sharpness_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    stacked_faces = np.stack(crops_rgb, axis=0).astype(np.uint8)  # (5, 224, 224, 3)
    mean_conf = float(np.mean([c for c in confs if c > 0.0])) if n_valid > 0 else 0.0
    mean_sharpness = float(np.mean(sharpness_vals))
    primary_method = "mediapipe" if any(m.startswith("mediapipe") for m in methods) else (
        "haar" if "haar" in methods else "center_fallback"
    )
    return stacked_faces, n_valid, mean_conf, mean_sharpness, primary_method


def extract_acoustic_v2(
    audio_path: Path, target_size: int = IMG_SIZE
) -> Optional[Tuple[np.ndarray, float, float]]:
    """Extract 3-channel float16 acoustic tensor `(3, 224, 224)` preserving energy (`ref=1.0`)."""
    y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE)
    y_trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    trimmed_dur = float(len(y_trimmed)) / float(sr)

    # RMS energy in dB (relative to full scale 1.0) on trimmed active speech
    rms_val = float(np.sqrt(np.mean(np.square(y_trimmed)) + 1e-12)) if len(y_trimmed) > 0 else 1e-6
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-6)))

    target_len = int(SAMPLE_RATE * AUDIO_DURATION)
    if len(y_trimmed) < target_len:
        y_fixed = np.pad(y_trimmed, (0, target_len - len(y_trimmed)), mode="constant")
    else:
        y_fixed = y_trimmed[:target_len]

    # Log-Mel Spectrogram with fixed reference ref=1.0 (preserves loudness across clips!)
    mel_spec = librosa.feature.melspectrogram(
        y=y_fixed,
        sr=sr,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        fmax=FMAX,
    )
    log_mel = librosa.power_to_db(mel_spec, ref=1.0, amin=1e-10, top_db=None)

    # MFCC (40) & Delta-MFCC from log-power Mel spectrogram
    mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=N_MFCC)
    delta_mfcc = librosa.feature.delta(mfcc)

    # Resize in float32 to (224, 224) without per-sample min-max normalization
    ch0_mel = cv2.resize(log_mel.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    ch1_mfcc = cv2.resize(mfcc.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    ch2_delta = cv2.resize(delta_mfcc.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_CUBIC)

    acoustic_tensor = np.stack([ch0_mel, ch1_mfcc, ch2_delta], axis=0).astype(np.float16)  # (3, 224, 224)
    return acoustic_tensor, rms_db, trimmed_dur


def _process_single_sample(task: Tuple[str, str, str]) -> Optional[dict]:
    """Worker entrypoint for processing a single paired (video, audio) sample."""
    key, vpath_str, wpath_str = task
    vpath = Path(vpath_str)
    wpath = Path(wpath_str)

    parts = key.split("-")
    emotion_code = parts[1]
    intensity_code = parts[2]
    statement_code = parts[3]
    repetition_code = parts[4]
    actor_id = int(parts[5])
    gender = "M" if actor_id % 2 == 1 else "F"
    fold = get_actor_fold(actor_id)
    legacy_split = get_legacy_split(actor_id)
    label_id, emotion_raw, academic_state, valence_grp = LABEL_SCHEMA[emotion_code]

    face_res = extract_multiframe_faces(vpath, IMG_SIZE, FRAME_POSITIONS)
    acou_res = extract_acoustic_v2(wpath, IMG_SIZE)
    if face_res is None or acou_res is None:
        return None

    faces_arr, n_valid_frames, mp_mean_conf, mean_sharpness, detect_method = face_res
    acoustic_arr, rms_db, trimmed_dur = acou_res

    face_rel = f"tensors_npy/faces/{key}.npy"
    acou_rel = f"tensors_npy/acoustics/{key}.npy"
    np.save(PROCESSED_V2_DIR / face_rel, faces_arr)
    np.save(PROCESSED_V2_DIR / acou_rel, acoustic_arr)

    face_detect_ok = bool(n_valid_frames == N_FRAMES and detect_method == "mediapipe")
    qc_flags: List[str] = []
    if not face_detect_ok:
        qc_flags.append(f"detect:{detect_method}({n_valid_frames}/{N_FRAMES})")
    if mean_sharpness < 25.0:
        qc_flags.append(f"low_sharpness({mean_sharpness:.1f})")
    qc_flag_str = ";".join(qc_flags) if qc_flags else "OK"

    return {
        "sample_id": key,
        "actor_id": actor_id,
        "gender": gender,
        "fold": fold,
        "split": legacy_split,
        "label_id": label_id,
        "emotion_raw": emotion_raw,
        "intensity": "normal" if intensity_code == "01" else "strong",
        "statement_id": int(statement_code),
        "repetition": int(repetition_code),
        "academic_affect_state": academic_state,
        "valence_group": valence_grp,
        "face_detect_ok": face_detect_ok,
        "face_detect_method": detect_method,
        "n_valid_frames": n_valid_frames,
        "mp_mean_conf": round(mp_mean_conf, 4),
        "sharpness_mean": round(mean_sharpness, 2),
        "rms_db": round(rms_db, 2),
        "trimmed_duration_sec": round(trimmed_dur, 3),
        "qc_flag": qc_flag_str,
        "face_npy_path": face_rel,
        "acoustic_npy_path": acou_rel,
    }


def compute_and_save_fold_norm_stats(df: pd.DataFrame) -> dict:
    """Compute per-channel (mean, std) strictly over training samples for each CV fold."""
    # Pre-load per-sample channel mean and mean-of-squares for fast exact aggregation
    sample_means: Dict[str, np.ndarray] = {}
    sample_sq_means: Dict[str, np.ndarray] = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing acoustic stats"):
        sid = str(row["sample_id"])
        arr = np.load(PROCESSED_V2_DIR / str(row["acoustic_npy_path"])).astype(np.float64)  # (3, 224, 224)
        sample_means[sid] = arr.mean(axis=(1, 2))
        sample_sq_means[sid] = np.square(arr).mean(axis=(1, 2))

    stats_out: Dict[str, dict] = {"folds": {}, "legacy_holdout": {}}

    for test_fold in range(NUM_FOLDS):
        train_folds, val_fold, _ = get_fold_splits(test_fold)
        train_sids = df[df["fold"].isin(train_folds)]["sample_id"].astype(str).tolist()
        mean_c = np.mean([sample_means[s] for s in train_sids], axis=0)
        sq_mean_c = np.mean([sample_sq_means[s] for s in train_sids], axis=0)
        std_c = np.sqrt(np.maximum(sq_mean_c - np.square(mean_c), 1e-8))
        stats_out["folds"][str(test_fold)] = {
            "train_folds": train_folds,
            "val_fold": val_fold,
            "test_fold": test_fold,
            "n_train_samples": len(train_sids),
            "channel_names": ["log_mel_db", "mfcc", "delta_mfcc"],
            "mean": [round(float(x), 6) for x in mean_c],
            "std": [round(float(x), 6) for x in std_c],
        }

    # Legacy train split (Actors 1–18)
    leg_sids = df[df["split"] == "train"]["sample_id"].astype(str).tolist()
    mean_leg = np.mean([sample_means[s] for s in leg_sids], axis=0)
    sq_leg = np.mean([sample_sq_means[s] for s in leg_sids], axis=0)
    std_leg = np.sqrt(np.maximum(sq_leg - np.square(mean_leg), 1e-8))
    stats_out["legacy_holdout"] = {
        "n_train_samples": len(leg_sids),
        "channel_names": ["log_mel_db", "mfcc", "delta_mfcc"],
        "mean": [round(float(x), 6) for x in mean_leg],
        "std": [round(float(x), 6) for x in std_leg],
    }

    out_json = PROCESSED_V2_DIR / "acoustic_norm_stats.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)
    return stats_out


def build_folds_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build explicit 6-fold CV assignment table (`data/processed_v2/folds.csv`)."""
    base_cols = df[["sample_id", "actor_id", "gender", "label_id", "emotion_raw", "fold"]].copy()
    for k in range(NUM_FOLDS):
        train_folds, val_fold, test_fold = get_fold_splits(k)
        role_map = {f: "train" for f in train_folds}
        role_map[val_fold] = "val"
        role_map[test_fold] = "test"
        base_cols[f"cv_fold_{k}"] = base_cols["fold"].map(role_map)

    folds_csv = PROCESSED_V2_DIR / "folds.csv"
    base_cols.to_csv(folds_csv, index=False)
    return base_cols


def main() -> None:
    (PROCESSED_V2_DIR / "tensors_npy" / "faces").mkdir(parents=True, exist_ok=True)
    (PROCESSED_V2_DIR / "tensors_npy" / "acoustics").mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)

    # Index raw speech audio & video
    audio_index: Dict[str, Path] = {}
    for wpath in RAW_AUDIO_DIR.rglob("*.wav"):
        parts = wpath.stem.split("-")
        if len(parts) == 7 and parts[1] == "01":
            audio_index["-".join(parts[1:])] = wpath

    video_index: Dict[str, Path] = {}
    for vpath in RAW_VIDEO_DIR.rglob("*.mp4"):
        parts = vpath.stem.split("-")
        if len(parts) == 7 and parts[1] == "01":
            key = "-".join(parts[1:])
            if key not in video_index or parts[0] == "02":
                video_index[key] = vpath

    common_keys = sorted(set(audio_index.keys()).intersection(video_index.keys()))
    print(f"Found {len(common_keys)} paired speech-only samples (expected: 1440).")
    if len(common_keys) != 1440:
        raise RuntimeError(f"Expected 1440 paired samples, found {len(common_keys)}")

    tasks = [(k, str(video_index[k]), str(audio_index[k])) for k in common_keys]
    num_workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    print(f"Extracting Dataset v2 with {num_workers} parallel workers...")

    records: List[dict] = []
    with ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker) as pool:
        futures = {pool.submit(_process_single_sample, t): t[0] for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(tasks), desc="Extracting v2"):
            key = futures[fut]
            res = fut.result()
            if res is None:
                raise RuntimeError(f"Extraction failed for sample {key}")
            records.append(res)

    df_v2 = pd.DataFrame(records).sort_values("sample_id").reset_index(drop=True)
    meta_csv = PROCESSED_V2_DIR / "metadata_v2.csv"
    df_v2.to_csv(meta_csv, index=False)

    folds_df = build_folds_table(df_v2)
    norm_stats = compute_and_save_fold_norm_stats(df_v2)

    print("\n=== Dataset v2 Extraction Complete ===")
    print(f"Saved metadata   : {meta_csv} ({len(df_v2)} rows)")
    print(f"Saved folds table: {PROCESSED_V2_DIR / 'folds.csv'} ({len(folds_df)} rows)")
    print(f"Face detect OK   : {int(df_v2['face_detect_ok'].sum())} / {len(df_v2)}")
    print(f"QC Flag breakdown: {df_v2['qc_flag'].value_counts().to_dict()}")
    print("Fold 0 acoustic norm stats:", norm_stats["folds"]["0"])


if __name__ == "__main__":
    main()
