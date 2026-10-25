"""Modal Cloud GPU Orchestrator for Module 1 (6-Fold CV x 4 Ablation Variants).

Executes the full 24-run experimental matrix (4 variants x 6 subject-independent folds)
across 4 parallel NVIDIA L4 GPUs (1 container per variant). Each container pre-loads
Dataset v2 (`/mnt/processed_v2`) into RAM once, trains all 6 folds with mixed precision,
collects out-of-fold (OOF) predictions and 256-d Affective State Vectors across all
1,440 samples (and 768 emotion-masking pairs), and returns all metrics and figures to
the local workspace (`experiments/m1_results/`).

Usage:
    modal run modal_jobs/train_m1_cv.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = "affect-data"

app = modal.App("affective-prag-m1-cv-ablation")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "transformers>=4.45.0",
        "timm>=1.0.0",
        "numpy>=2.0.0",
        "pandas>=2.2.0",
        "scikit-learn>=1.5.0",
        "matplotlib>=3.9.0",
        "opencv-python-headless>=4.10.0",
        "tqdm>=4.66.0",
    )
    .add_local_python_source("src")
)


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt": vol},
    timeout=900,
)
def ensure_ram_cache_bundle() -> str:
    """Build `/mnt/processed_v2/ram_cache_v2.pkl` once on a CPU container so GPU containers load in ~2s."""
    import pickle
    from src.m1_affect.dataset import _GLOBAL_NPY_CACHE, preload_dataset_to_ram

    data_root = Path("/mnt/processed_v2")
    bundle_path = data_root / "ram_cache_v2.pkl"
    if bundle_path.exists() and bundle_path.stat().st_size > 100_000_000:
        print(f"[CPU Prep] ram_cache_v2.pkl already exists ({bundle_path.stat().st_size / (1024**2):.1f} MB).", flush=True)
        return str(bundle_path)

    t0 = time.time()
    print("[CPU Prep] Preloading 2,880 .npy files with 64 threads on CPU container...", flush=True)
    n_loaded = preload_dataset_to_ram(data_root, max_workers=64)
    print(f"[CPU Prep] Loaded {n_loaded} tensors in {time.time() - t0:.1f}s. Saving single bundle...", flush=True)
    with open(bundle_path, "wb") as f:
        pickle.dump(_GLOBAL_NPY_CACHE, f, protocol=pickle.HIGHEST_PROTOCOL)
    vol.commit()
    print(
        f"[CPU Prep] Saved {bundle_path} ({bundle_path.stat().st_size / (1024**2):.1f} MB) in {time.time() - t0:.1f}s total.",
        flush=True,
    )
    return str(bundle_path)


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    volumes={"/mnt": vol},
    timeout=3600,
)
def run_variant_all_folds(
    variant: str,
    epochs: int = 25,
    batch_size: int = 24,
) -> Dict[str, object]:
    """Run all 6 subject-independent CV folds for `variant` on an NVIDIA L4 GPU."""
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    from transformers import CvtModel

    from src.common.config import NUM_CLASSES, NUM_FOLDS
    from src.m1_affect.dataset import (
        create_fold_dataloaders,
        preload_dataset_to_ram,
    )
    from src.m1_affect.gradcam import save_gradcam_comparison_figure
    from src.m1_affect.models import AffectiveCvtModel
    from src.m1_affect.train import train_and_evaluate_fold

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    vol.reload()
    data_root = Path("/mnt/processed_v2")
    out_remote = Path("/mnt/m1_outputs") / variant
    out_remote.mkdir(parents=True, exist_ok=True)

    # 1. Pre-warm HuggingFace cache and preload all 2,880 .npy tensors into RAM once
    t0 = time.time()
    print(f"[{variant}] Pre-warming microsoft/cvt-13 and preloading Dataset v2 to RAM...", flush=True)
    _ = CvtModel.from_pretrained("microsoft/cvt-13")
    n_cached = preload_dataset_to_ram(data_root, max_workers=32)
    print(
        f"[{variant}] Preloaded {n_cached} tensors into RAM in {time.time() - t0:.1f}s.",
        flush=True,
    )

    fold_results: List[dict] = []
    oof_concordant: List[dict] = []
    oof_masking: List[dict] = []
    gradcam_png_bytes: bytes | None = None

    for fold_idx in range(NUM_FOLDS):
        save_ckpt = variant == "cvt_mscam_fusion" and fold_idx == 0
        res = train_and_evaluate_fold(
            variant=variant,
            test_fold=fold_idx,
            data_root=data_root,
            output_dir=out_remote,
            epochs=epochs,
            batch_size=batch_size,
            backbone_lr=1.2e-4,
            head_lr=3.5e-4,
            patience=8,
            pretrained=True,
            save_checkpoint=save_ckpt,
        )
        oof_concordant.extend(res["oof_test_predictions"])
        oof_masking.extend(res["oof_masking_predictions"])

        # Generate Grad-CAM + MS-CAM gate figure on Fold 0 for main model
        if save_ckpt:
            ckpt_path = out_remote / "checkpoints" / f"{variant}_fold0.pt"
            if ckpt_path.exists():
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = AffectiveCvtModel(variant=variant, pretrained=True).to(device)
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
                _, _, test_loader, mask_loader, _ = create_fold_dataloaders(
                    test_fold=0, data_root=data_root, batch_size=8, multi_frame_eval=True
                )
                c_batch = next(iter(test_loader))
                m_batch = next(iter(mask_loader))
                fig_path = out_remote / "gradcam_mscam_fold0.png"
                save_gradcam_comparison_figure(model, c_batch, m_batch, fig_path)
                gradcam_png_bytes = fig_path.read_bytes()
                del model

        fold_results.append(
            {
                "fold": fold_idx,
                "best_epoch": res["best_epoch"],
                "elapsed_sec": res["elapsed_sec"],
                "val": res["val_metrics"],
                "test_concordant": res["test_concordant"],
                "test_masking": res["test_masking"],
                "history": res["history"],
            }
        )

    vol.commit()
    return _aggregate_variant_folds(
        variant, fold_results, oof_concordant, oof_masking, gradcam_png_bytes
    )


def _aggregate_variant_folds(
    variant: str,
    fold_results: List[dict],
    oof_concordant: List[dict],
    oof_masking: List[dict],
    gradcam_png_bytes: bytes | None,
) -> Dict[str, object]:
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    from src.common.config import NUM_CLASSES

    fold_results = sorted(fold_results, key=lambda x: x["fold"])

    def _agg_metric(split_key: str, metric_key: str) -> Tuple[float, float]:
        vals = [float(f[split_key][metric_key]) for f in fold_results]
        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

    c_acc_m, c_acc_s = _agg_metric("test_concordant", "accuracy")
    c_f1_m, c_f1_s = _agg_metric("test_concordant", "macro_f1")
    c_uar_m, c_uar_s = _agg_metric("test_concordant", "uar")
    c_wf1_m, c_wf1_s = _agg_metric("test_concordant", "weighted_f1")
    c_att_m, _ = _agg_metric("test_concordant", "mean_audio_att_weight")

    m_acc_m, m_acc_s = _agg_metric("test_masking", "accuracy")
    m_f1_m, m_f1_s = _agg_metric("test_masking", "macro_f1")
    m_uar_m, m_uar_s = _agg_metric("test_masking", "uar")
    m_att_m, _ = _agg_metric("test_masking", "mean_audio_att_weight")

    y_true_oof = [r["true_label_id"] for r in oof_concordant]
    y_pred_oof = [r["pred_label_id"] for r in oof_concordant]
    oof_cm = confusion_matrix(y_true_oof, y_pred_oof, labels=list(range(NUM_CLASSES))).tolist()
    oof_acc = round(float(accuracy_score(y_true_oof, y_pred_oof)), 4)
    oof_macro_f1 = round(float(f1_score(y_true_oof, y_pred_oof, average="macro", zero_division=0)), 4)
    oof_uar = round(float(recall_score(y_true_oof, y_pred_oof, average="macro", zero_division=0)), 4)

    return {
        "variant": variant,
        "concordant_mean_acc": c_acc_m,
        "concordant_std_acc": c_acc_s,
        "concordant_mean_macro_f1": c_f1_m,
        "concordant_std_macro_f1": c_f1_s,
        "concordant_mean_uar": c_uar_m,
        "concordant_std_uar": c_uar_s,
        "concordant_mean_weighted_f1": c_wf1_m,
        "concordant_std_weighted_f1": c_wf1_s,
        "concordant_mean_audio_att": c_att_m,
        "oof_pooled_acc": oof_acc,
        "oof_pooled_macro_f1": oof_macro_f1,
        "oof_pooled_uar": oof_uar,
        "oof_confusion_matrix": oof_cm,
        "masking_mean_acc": m_acc_m,
        "masking_std_acc": m_acc_s,
        "masking_mean_macro_f1": m_f1_m,
        "masking_std_macro_f1": m_f1_s,
        "masking_mean_uar": m_uar_m,
        "masking_std_uar": m_uar_s,
        "masking_mean_audio_att": m_att_m,
        "folds": fold_results,
        "oof_concordant": oof_concordant,
        "oof_masking": oof_masking,
        "gradcam_png_bytes": gradcam_png_bytes,
    }


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    volumes={"/mnt": vol},
    timeout=1800,
)
def run_single_fold_remote(
    variant: str,
    fold_idx: int,
    epochs: int = 25,
    batch_size: int = 24,
) -> Dict[str, object]:
    """Run a single `(variant, fold_idx)` on an NVIDIA L4 GPU for 6x faster wall-clock parallel execution."""
    import torch
    from transformers import CvtModel

    from src.m1_affect.dataset import create_fold_dataloaders, preload_dataset_to_ram
    from src.m1_affect.gradcam import save_gradcam_comparison_figure
    from src.m1_affect.models import AffectiveCvtModel
    from src.m1_affect.train import train_and_evaluate_fold

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    vol.reload()
    data_root = Path("/mnt/processed_v2")
    out_remote = Path("/mnt/m1_outputs") / variant
    out_remote.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    _ = CvtModel.from_pretrained("microsoft/cvt-13")
    n_cached = preload_dataset_to_ram(data_root, max_workers=32)
    print(f"[{variant} | Fold {fold_idx}] Preloaded {n_cached} tensors in {time.time() - t0:.1f}s.", flush=True)

    save_ckpt = variant == "cvt_mscam_fusion" and fold_idx == 0
    res = train_and_evaluate_fold(
        variant=variant,
        test_fold=fold_idx,
        data_root=data_root,
        output_dir=out_remote,
        epochs=epochs,
        batch_size=batch_size,
        backbone_lr=1.2e-4,
        head_lr=3.5e-4,
        patience=10,
        pretrained=True,
        save_checkpoint=save_ckpt,
    )

    gradcam_png_bytes: bytes | None = None
    if save_ckpt:
        ckpt_path = out_remote / "checkpoints" / f"{variant}_fold0.pt"
        if ckpt_path.exists():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = AffectiveCvtModel(variant=variant, pretrained=True).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            _, _, test_loader, mask_loader, _ = create_fold_dataloaders(
                test_fold=0, data_root=data_root, batch_size=8, multi_frame_eval=True
            )
            c_batch = next(iter(test_loader))
            m_batch = next(iter(mask_loader))
            fig_path = out_remote / "gradcam_mscam_fold0.png"
            save_gradcam_comparison_figure(model, c_batch, m_batch, fig_path)
            gradcam_png_bytes = fig_path.read_bytes()
            del model

    vol.commit()
    return {
        "fold_summary": {
            "fold": fold_idx,
            "best_epoch": res["best_epoch"],
            "elapsed_sec": res["elapsed_sec"],
            "val": res["val_metrics"],
            "test_concordant": res["test_concordant"],
            "test_masking": res["test_masking"],
            "history": res["history"],
        },
        "oof_concordant": res["oof_test_predictions"],
        "oof_masking": res["oof_masking_predictions"],
        "gradcam_png_bytes": gradcam_png_bytes,
    }


def _render_local_plots(all_results: List[dict], out_dir: Path) -> None:
    """Render publication-ready ablation bar chart, 8x8 confusion matrix, and learning curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from src.common.config import ID_TO_EMOTION

    # 1. Ablation Comparison Bar Chart
    labels_map = {
        "cvt_face_only": "V1: CvT-Face\n(Visual Only)",
        "cvt_audio_only": "V2: CvT-Audio\n(Acoustic Only)",
        "cvt_concat_fusion": "V3: Dual-CvT\nConcat Fusion",
        "cvt_mscam_fusion": "V4: Dual-CvT +\nMS-CAM (Proposed)",
    }
    x_names = [labels_map[r["variant"]] for r in all_results]
    c_f1 = [r["concordant_mean_macro_f1"] * 100 for r in all_results]
    c_acc = [r["concordant_mean_acc"] * 100 for r in all_results]
    m_acc = [r["masking_mean_acc"] * 100 for r in all_results]

    x = np.arange(len(x_names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - width, c_acc, width, label="Concordant Test Accuracy (%)", color="#2b5c8f")
    b2 = ax.bar(x, c_f1, width, label="Concordant Test Macro-F1 (%)", color="#388e3c")
    b3 = ax.bar(x + width, m_acc, width, label="Emotion-Masking Test Accuracy (%)", color="#d95f02")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Module 1 Ablation Study (6-Fold Subject-Independent CV across 24 Actors)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_names, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "ablation_comparison_bar.png", dpi=160)
    plt.close(fig)

    # 2. Confusion Matrix & Learning Curves for Proposed Model (cvt_mscam_fusion)
    mscam_res = next((r for r in all_results if r["variant"] == "cvt_mscam_fusion"), None)
    if mscam_res is not None:
        cm = np.array(mscam_res["oof_confusion_matrix"], dtype=np.float32)
        cm_row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        emo_names = [ID_TO_EMOTION[i] for i in range(len(ID_TO_EMOTION))]

        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(cm_row_norm, cmap="Blues", vmin=0, vmax=100)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (%)")
        ax.set_xticks(np.arange(len(emo_names)))
        ax.set_yticks(np.arange(len(emo_names)))
        ax.set_xticklabels(emo_names, rotation=35, ha="right", fontsize=9, fontweight="bold")
        ax.set_yticklabels(emo_names, fontsize=9, fontweight="bold")
        ax.set_xlabel("Predicted Emotion", fontsize=10, fontweight="bold")
        ax.set_ylabel("True Emotion", fontsize=10, fontweight="bold")
        ax.set_title(
            f"Out-of-Fold Confusion Matrix (Dual-CvT + MS-CAM, N=1,440)\n"
            f"OOF Acc = {mscam_res['oof_pooled_acc']*100:.2f}% | Macro-F1 = {mscam_res['oof_pooled_macro_f1']*100:.2f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        for i in range(len(emo_names)):
            for j in range(len(emo_names)):
                val_pct = cm_row_norm[i, j]
                cnt = int(cm[i, j])
                color = "white" if val_pct > 50 else "black"
                ax.text(
                    j,
                    i,
                    f"{val_pct:.0f}%\n({cnt})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7.5,
                )
        plt.tight_layout()
        fig.savefig(out_dir / "confusion_matrix_oof_mscam.png", dpi=160)
        plt.close(fig)

        # 3. Learning Curves across 6 Folds
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for f in mscam_res["folds"]:
            ep = [h["epoch"] for h in f["history"]]
            v_f1 = [h["val_macro_f1"] * 100 for h in f["history"]]
            t_loss = [h["train_loss"] for h in f["history"]]
            axes[0].plot(ep, t_loss, marker=".", alpha=0.75, label=f"Fold {f['fold']}")
            axes[1].plot(ep, v_f1, marker=".", alpha=0.75, label=f"Fold {f['fold']}")

        axes[0].set_title("Training Loss across 6 Folds", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Weighted Multi-Task Loss")
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(fontsize=8)

        axes[1].set_title("Validation Macro-F1 (%) across 6 Folds", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Macro-F1 (%)")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        fig.savefig(out_dir / "training_curves_mscam.png", dpi=160)
        plt.close(fig)


@app.local_entrypoint()
def main(epochs: int = 25, batch_size: int = 24, only_variant: str = "") -> None:
    import pandas as pd

    from src.m1_affect.models import VALID_VARIANTS

    out_dir = PROJECT_ROOT / "experiments" / "m1_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_variants = [only_variant] if only_variant else list(VALID_VARIANTS)

    print("Step 1/2: Ensuring single-file RAM cache bundle (`ram_cache_v2.pkl`) on Modal Volume (CPU container)...")
    ensure_ram_cache_bundle.remote()

    print(
        f"Step 2/2: Launching L4 GPU container(s) for variants {target_variants} "
        f"(6 folds each, {epochs} epochs)..."
    )
    t0 = time.time()

    if only_variant:
        print(f"Running all 6 folds of '{only_variant}' in parallel across 6 L4 GPUs...")
        fold_outputs = list(
            run_single_fold_remote.starmap(
                [(only_variant, f_idx, epochs, batch_size) for f_idx in range(6)]
            )
        )
        f_summaries = [fo["fold_summary"] for fo in fold_outputs]
        oof_c = [rec for fo in fold_outputs for rec in fo["oof_concordant"]]
        oof_m = [rec for fo in fold_outputs for rec in fo["oof_masking"]]
        g_bytes = next((fo["gradcam_png_bytes"] for fo in fold_outputs if fo.get("gradcam_png_bytes")), None)
        new_results = [
            _aggregate_variant_folds(only_variant, f_summaries, oof_c, oof_m, g_bytes)
        ]
    else:
        new_results = list(
            run_variant_all_folds.starmap(
                [(v, epochs, batch_size) for v in target_variants]
            )
        )

    elapsed = time.time() - t0
    print(f"\nCompleted {len(target_variants)} variant(s) x 6 folds in {elapsed:.1f}s!")

    # Merge with previously saved variants if running a subset
    existing_map: Dict[str, dict] = {}
    report_path = out_dir / "ablation_summary_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing_map[item["variant"]] = item

    for res in new_results:
        v = res["variant"]
        if res.get("gradcam_png_bytes"):
            (out_dir / "gradcam_mscam_fold0.png").write_bytes(res["gradcam_png_bytes"])

        oof_df = pd.DataFrame(res["oof_concordant"]).sort_values("sample_id").reset_index(drop=True)
        oof_df.to_csv(out_dir / f"oof_concordant_{v}.csv", index=False)

        mask_df = pd.DataFrame(res["oof_masking"]).sort_values("sample_id").reset_index(drop=True)
        mask_df.to_csv(out_dir / f"oof_masking_{v}.csv", index=False)

        if v == "cvt_mscam_fusion":
            with open(out_dir / "m1_oof_predictions_cvt_mscam_fusion.json", "w", encoding="utf-8") as f:
                json.dump(res["oof_concordant"], f, indent=2)

        existing_map[v] = {
            k: val for k, val in res.items() if k not in ("oof_concordant", "oof_masking", "gradcam_png_bytes")
        }

    all_results = [existing_map[v] for v in VALID_VARIANTS if v in existing_map]

    summary_rows = []
    for res in all_results:
        v = res["variant"]
        summary_rows.append(
            {
                "variant": v,
                "concordant_acc_mean": res["concordant_mean_acc"],
                "concordant_acc_std": res["concordant_std_acc"],
                "concordant_macro_f1_mean": res["concordant_mean_macro_f1"],
                "concordant_macro_f1_std": res["concordant_std_macro_f1"],
                "concordant_uar_mean": res["concordant_mean_uar"],
                "concordant_uar_std": res["concordant_std_uar"],
                "concordant_audio_att": res["concordant_mean_audio_att"],
                "oof_pooled_acc": res["oof_pooled_acc"],
                "oof_pooled_macro_f1": res["oof_pooled_macro_f1"],
                "oof_pooled_uar": res["oof_pooled_uar"],
                "masking_acc_mean": res["masking_mean_acc"],
                "masking_acc_std": res["masking_std_acc"],
                "masking_macro_f1_mean": res["masking_mean_macro_f1"],
                "masking_uar_mean": res["masking_mean_uar"],
                "masking_audio_att": res["masking_mean_audio_att"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "ablation_summary_table.csv", index=False)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    _render_local_plots(all_results, out_dir)

    print("\n=== Module 1 Ablation Summary Table (6-Fold CV) ===")
    print(summary_df.to_string(index=False))
