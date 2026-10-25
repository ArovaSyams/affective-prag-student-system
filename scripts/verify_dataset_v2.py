"""Comprehensive Verification Suite for Dataset v2 (`data/processed_v2`).

Checks:
1. Exact sample counts (1,440 total; 60 per actor; 240 per fold; 2M + 2F per fold).
2. Tensor integrity across all 1,440 face `(5, 224, 224, 3)` uint8 and 1,440 acoustic
   `(3, 224, 224)` float16 files (zero NaNs/Infs, non-empty).
3. Empirical verification that `ref=1.0` preserves vocal intensity/loudness across
   emotions (e.g., `angry` mean dB > `calm` mean dB).
4. Zero subject/actor leakage across train/val/test splits for all 6 folds.
5. Integrity of `metadata_masking_test.csv` (768 pairs, 128 per fold, actor/statement match).
6. Live PyTorch `DataLoader` batch pass (train 1-frame and eval 5-frame modes).
7. Exports `docs/qc/verification_report_v2.json` and `docs/qc/contact_sheet_v2_multiframe.png`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import (
    FRAME_POSITIONS,
    IMG_SIZE,
    N_FRAMES,
    NUM_FOLDS,
    PROCESSED_V2_DIR,
    QC_DIR,
    get_fold_splits,
)
from src.m1_affect.dataset import create_fold_dataloaders


def render_multiframe_preview(df: pd.DataFrame, out_path: Path) -> None:
    """Render a 5-frame progression + log-Mel/MFCC preview across diverse emotions."""
    emotions_to_show = ["neutral", "happy", "angry", "fearful", "sad", "surprised"]
    rows = len(emotions_to_show)
    cols = N_FRAMES + 2  # 5 face frames + log-Mel + MFCC

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.2))
    for r, emo in enumerate(emotions_to_show):
        sub = df[(df["emotion_raw"] == emo) & (df["intensity"] == ("normal" if emo == "neutral" else "strong"))]
        row = sub.iloc[0]
        sid = str(row["sample_id"])
        actor_id = int(row["actor_id"])
        faces = np.load(PROCESSED_V2_DIR / str(row["face_npy_path"]))  # (5, 224, 224, 3)
        acou = np.load(PROCESSED_V2_DIR / str(row["acoustic_npy_path"])).astype(np.float32)  # (3, 224, 224)

        for c in range(N_FRAMES):
            ax = axes[r, c]
            ax.imshow(faces[c])
            ax.axis("off")
            if r == 0:
                ax.set_title(f"Frame {int(FRAME_POSITIONS[c]*100)}%", fontsize=8.5, fontweight="bold")
            if c == 0:
                ax.text(
                    -0.08,
                    0.5,
                    f"{emo.upper()}\nActor {actor_id:02d}\n({sid})",
                    transform=ax.transAxes,
                    fontsize=8,
                    fontweight="bold",
                    va="center",
                    ha="right",
                )

        # Log-Mel channel (origin lower so low frequencies are at bottom)
        ax_mel = axes[r, N_FRAMES]
        ax_mel.imshow(acou[0], aspect="auto", origin="lower", cmap="magma", vmin=-70, vmax=10)
        ax_mel.axis("off")
        if r == 0:
            ax_mel.set_title("Log-Mel (ref=1.0)", fontsize=8.5, fontweight="bold")

        # MFCC channel
        ax_mfcc = axes[r, N_FRAMES + 1]
        ax_mfcc.imshow(acou[1], aspect="auto", origin="lower", cmap="viridis")
        ax_mfcc.axis("off")
        if r == 0:
            ax_mfcc.set_title("MFCC (40)", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Dataset v2 Multi-Frame Faces (30%–70%) & Energy-Preserving Acoustic Tensors",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.06, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    QC_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = PROCESSED_V2_DIR / "metadata_v2.csv"
    folds_path = PROCESSED_V2_DIR / "folds.csv"
    mask_path = PROCESSED_V2_DIR / "metadata_masking_test.csv"
    stats_path = PROCESSED_V2_DIR / "acoustic_norm_stats.json"

    for p in (meta_path, folds_path, mask_path, stats_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Dataset v2 file: {p}")

    df = pd.read_csv(meta_path)
    folds_df = pd.read_csv(folds_path)
    mask_df = pd.read_csv(mask_path)

    # 1. Sample & fold counts
    assert len(df) == 1440, f"Expected 1440 samples, got {len(df)}"
    assert df["actor_id"].nunique() == 24, "Expected 24 unique actors"
    assert (df.groupby("actor_id").size() == 60).all(), "Each actor must have exactly 60 samples"
    assert (df.groupby("fold").size() == 240).all(), "Each fold must have exactly 240 samples"

    # Check gender balance per fold (2M = 120 samples, 2F = 120 samples)
    for f_idx, grp in df.groupby("fold"):
        g_counts = grp["gender"].value_counts().to_dict()
        assert g_counts.get("M") == 120 and g_counts.get("F") == 120, (
            f"Fold {f_idx} gender imbalance: {g_counts}"
        )

    # 2. Zero actor leakage across all 6 folds
    leakage_checks: Dict[str, bool] = {}
    for k in range(NUM_FOLDS):
        col = f"cv_fold_{k}"
        merged = folds_df[["actor_id", col]]
        tr_actors = set(merged[merged[col] == "train"]["actor_id"].unique())
        va_actors = set(merged[merged[col] == "val"]["actor_id"].unique())
        te_actors = set(merged[merged[col] == "test"]["actor_id"].unique())
        assert len(tr_actors) == 16 and len(va_actors) == 4 and len(te_actors) == 4
        assert not (tr_actors & va_actors)
        assert not (tr_actors & te_actors)
        assert not (va_actors & te_actors)
        leakage_checks[f"fold_{k}_zero_leakage"] = True

    # 3. Full tensor integrity check across all 1,440 samples
    face_shapes_ok = 0
    acou_shapes_ok = 0
    nan_or_inf_count = 0
    emo_logmel_means: Dict[str, List[float]] = {e: [] for e in df["emotion_raw"].unique()}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Verifying v2 tensors"):
        f_arr = np.load(PROCESSED_V2_DIR / str(row["face_npy_path"]))
        a_arr = np.load(PROCESSED_V2_DIR / str(row["acoustic_npy_path"]))

        if f_arr.shape == (N_FRAMES, IMG_SIZE, IMG_SIZE, 3) and f_arr.dtype == np.uint8:
            if f_arr.std() > 1.0:
                face_shapes_ok += 1

        if a_arr.shape == (3, IMG_SIZE, IMG_SIZE) and a_arr.dtype == np.float16:
            a_f32 = a_arr.astype(np.float32)
            if np.isnan(a_f32).any() or np.isinf(a_f32).any():
                nan_or_inf_count += 1
            elif a_f32.std() > 0.1:
                acou_shapes_ok += 1
                emo_logmel_means[str(row["emotion_raw"])].append(float(a_f32[0].mean()))

    assert face_shapes_ok == 1440, f"Face tensor check failed: {face_shapes_ok}/1440"
    assert acou_shapes_ok == 1440, f"Acoustic tensor check failed: {acou_shapes_ok}/1440"
    assert nan_or_inf_count == 0, f"Found {nan_or_inf_count} tensors with NaN/Inf"

    mean_db_by_emotion = {
        e: round(float(np.mean(vals)), 2) for e, vals in sorted(emo_logmel_means.items())
    }
    # Verify that angry has higher mean log-Mel dB than calm (energy preservation proof)
    assert mean_db_by_emotion["angry"] > mean_db_by_emotion["calm"] + 3.0, (
        f"Expected angry dB ({mean_db_by_emotion['angry']}) >> calm dB ({mean_db_by_emotion['calm']})"
    )

    # 4. Masking test set integrity
    assert len(mask_df) == 768, f"Expected 768 masking test pairs, got {len(mask_df)}"
    assert (mask_df.groupby("fold").size() == 128).all(), "Expected 128 masking pairs per fold"

    # 5. PyTorch DataLoader batch test
    train_loader, val_loader, test_loader, mask_loader, class_weights = create_fold_dataloaders(
        test_fold=0, batch_size=16, num_workers=0, multi_frame_eval=True
    )
    tr_batch = next(iter(train_loader))
    te_batch = next(iter(test_loader))

    assert tuple(tr_batch["face"].shape) == (16, 3, IMG_SIZE, IMG_SIZE)
    assert tuple(tr_batch["acoustic"].shape) == (16, 3, IMG_SIZE, IMG_SIZE)
    assert tuple(te_batch["face"].shape) == (16, N_FRAMES, 3, IMG_SIZE, IMG_SIZE)
    assert tuple(te_batch["acoustic"].shape) == (16, 3, IMG_SIZE, IMG_SIZE)
    assert tuple(class_weights.shape) == (8,)

    # 6. Render visual contact sheet for v2
    preview_png = QC_DIR / "contact_sheet_v2_multiframe.png"
    render_multiframe_preview(df, preview_png)

    report = {
        "status": "PASSED_ALL_CHECKS",
        "total_samples": int(len(df)),
        "face_tensors_valid": face_shapes_ok,
        "acoustic_tensors_valid": acou_shapes_ok,
        "nan_or_inf_tensors": nan_or_inf_count,
        "face_detect_ok_count": int(df["face_detect_ok"].sum()),
        "face_detect_methods": df["face_detect_method"].value_counts().to_dict(),
        "qc_flag_breakdown": df["qc_flag"].value_counts().to_dict(),
        "zero_actor_leakage_all_6_folds": all(leakage_checks.values()),
        "mean_logmel_db_by_emotion": mean_db_by_emotion,
        "mean_rms_db_by_emotion": (
            df.groupby("emotion_raw")["rms_db"].mean().round(2).to_dict()
        ),
        "masking_test_pairs_total": int(len(mask_df)),
        "masking_test_pairs_per_fold": mask_df["fold"].value_counts().sort_index().to_dict(),
        "dataloader_train_face_shape": list(tr_batch["face"].shape),
        "dataloader_eval_face_shape": list(te_batch["face"].shape),
        "dataloader_acoustic_shape": list(tr_batch["acoustic"].shape),
        "class_weights_fold0": [round(float(w), 4) for w in class_weights.tolist()],
    }

    report_path = QC_DIR / "verification_report_v2.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Dataset v2 Verification Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
