"""Training and Evaluation Engine for Module 1 (Dual-Stream CvT-13 + MS-CAM).

Supports:
- All 4 ablation variants (`cvt_face_only`, `cvt_audio_only`, `cvt_concat_fusion`, `cvt_mscam_fusion`).
- Subject-independent 6-fold cross-validation (`test_fold` in 0..5).
- Mixed-precision training (`bfloat16` / `float16`), differential learning rates,
  CosineAnnealingLR with linear warmup, and gradient clipping.
- Multi-task auxiliary unimodal supervision + training-only simulated emotion-masking
  augmentation (strictly within training folds, zero data leakage) for `cvt_mscam_fusion`.
- Comprehensive evaluation on Concordant Test Set and Emotion-Masking Test Set
  (Accuracy, Macro-F1, UAR / Macro-Recall, Weighted-F1, Confusion Matrix, and OOF
  256-d Affective State Vector export).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.common.config import (
    DEFAULT_SEED,
    EXPERIMENTS_DIR,
    ID_TO_ACADEMIC_STATE,
    ID_TO_EMOTION,
    ID_TO_VALENCE_GROUP,
    NUM_CLASSES,
    PROCESSED_V2_DIR,
    set_global_seed,
)
from src.m1_affect.dataset import create_fold_dataloaders
from src.m1_affect.models import VALID_VARIANTS, AffectiveCvtModel

# Distress/confusion label IDs where emotion masking occurs (sad=3, angry=4, fearful=5, surprised=7)
DISTRESS_LABEL_IDS = (3, 4, 5, 7)


@torch.no_grad()
def evaluate_loader(
    model: AffectiveCvtModel,
    loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    collect_embeddings: bool = False,
) -> Dict[str, object]:
    """Evaluate `model` on `loader` and compute Accuracy, Macro-F1, UAR, and predictions."""
    model.eval()
    total_loss = 0.0
    total_n = 0

    all_y_true: List[int] = []
    all_y_pred: List[int] = []
    all_att_w: List[float] = []
    sample_records: List[dict] = []

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for batch in loader:
        face = batch["face"].to(device, non_blocking=True)
        acoustic = batch["acoustic"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(face=face, acoustic=acoustic, apply_modality_dropout=False)
            logits = out["logits"]
            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += float(loss.item()) * labels.size(0)

        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        y_true = labels.cpu().numpy()
        att_w = out["audio_att_weight"].float().cpu().numpy()
        embeds = out["embedding"].float().cpu().numpy() if collect_embeddings else None

        b_sz = len(y_true)
        total_n += b_sz
        all_y_true.extend(y_true.tolist())
        all_y_pred.extend(preds.tolist())
        all_att_w.extend(att_w.tolist())

        if collect_embeddings:
            sids = batch["sample_id"]
            actors = batch["actor_id"].numpy()
            folds = batch["fold"].numpy()
            for i in range(b_sz):
                t_id = int(y_true[i])
                p_id = int(preds[i])
                rec = {
                    "sample_id": str(sids[i]),
                    "actor_id": int(actors[i]),
                    "fold": int(folds[i]),
                    "true_label_id": t_id,
                    "true_emotion": ID_TO_EMOTION[t_id],
                    "true_academic_state": ID_TO_ACADEMIC_STATE[t_id],
                    "pred_label_id": p_id,
                    "pred_emotion": ID_TO_EMOTION[p_id],
                    "pred_academic_state": ID_TO_ACADEMIC_STATE[p_id],
                    "pred_valence_group": ID_TO_VALENCE_GROUP[p_id],
                    "confidence": round(float(probs[i, p_id]), 4),
                    "audio_att_weight": round(float(att_w[i]), 4),
                    "probs": [round(float(x), 4) for x in probs[i]],
                    "affective_state_vector": [round(float(x), 5) for x in embeds[i]],
                }
                sample_records.append(rec)

    acc = float(accuracy_score(all_y_true, all_y_pred))
    macro_f1 = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))
    uar = float(recall_score(all_y_true, all_y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_y_true, all_y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(all_y_true, all_y_pred, labels=list(range(NUM_CLASSES))).tolist()

    return {
        "loss": round(total_loss / max(1, total_n), 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "uar": round(uar, 4),
        "weighted_f1": round(weighted_f1, 4),
        "mean_audio_att_weight": round(float(np.mean(all_att_w)), 4),
        "confusion_matrix": cm,
        "predictions": sample_records,
    }


def train_and_evaluate_fold(
    variant: str = "cvt_mscam_fusion",
    test_fold: int = 0,
    data_root: Path = PROCESSED_V2_DIR,
    output_dir: Path = EXPERIMENTS_DIR / "m1_results",
    epochs: int = 25,
    batch_size: int = 16,
    backbone_lr: float = 1e-4,
    head_lr: float = 3e-4,
    weight_decay: float = 1e-2,
    aux_loss_weight: float = 0.35,
    mask_aug_prob: float = 0.35,
    gate_loss_weight: float = 0.25,
    patience: int = 8,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    save_checkpoint: bool = False,
) -> Dict[str, object]:
    """Train and evaluate a single `(variant, test_fold)` run."""
    set_global_seed(seed + test_fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, mask_loader, class_weights = create_fold_dataloaders(
        test_fold=test_fold,
        data_root=data_root,
        batch_size=batch_size,
        num_workers=0,
        multi_frame_eval=True,
    )

    model = AffectiveCvtModel(
        variant=variant,
        num_classes=NUM_CLASSES,
        embed_dim=256,
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=0.05
    )

    # Separate backbone vs fusion/head parameters for differential learning rates
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-6
    )

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    distress_tensor = torch.tensor(DISTRESS_LABEL_IDS, device=device)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state_dict = None
    epochs_no_improve = 0
    history: List[dict] = []

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            face = batch["face"].to(device, non_blocking=True)
            face_comp = batch["face_composed"].to(device, non_blocking=True)
            acoustic = batch["acoustic"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            b_sz = labels.size(0)

            # For cvt_mscam_fusion, also pass composed faces on distress samples to train MS-CAM gate
            is_distress = torch.isin(labels, distress_tensor)
            has_distress = bool(variant == "cvt_mscam_fusion" and mask_aug_prob > 0.0 and is_distress.any())

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    face=face,
                    acoustic=acoustic,
                    face_for_fusion=face_comp if has_distress else None,
                    apply_modality_dropout=False,
                )
                loss_main = criterion(out["logits"], labels)
                loss = loss_main

                if out["aux_face_logits"] is not None and out["aux_audio_logits"] is not None:
                    loss_f = criterion(out["aux_face_logits"], labels)
                    loss_a = criterion(out["aux_audio_logits"], labels)
                    loss = loss + aux_loss_weight * (loss_f + loss_a)

                if variant == "cvt_mscam_fusion":
                    # Concordant gate target ~0.42 (below 0.55 masking threshold -> pure 768-d MS-CAM fusion)
                    target_conc = torch.full_like(out["audio_att_weight"], 0.42)
                    loss_gate = F.mse_loss(out["audio_att_weight"], target_conc)

                    if epoch >= 4 and has_distress and out["masked_att_weight"] is not None:
                        m_att = out["masked_att_weight"][is_distress]
                        target_mask_gate = torch.full_like(m_att, 0.90)
                        loss_mask_gate = F.mse_loss(m_att, target_mask_gate)
                        loss = loss + (gate_loss_weight * 2.0) * (loss_gate + loss_mask_gate)
                    else:
                        loss = loss + (gate_loss_weight * 2.0) * loss_gate

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += float(loss.item()) * b_sz
            n_seen += b_sz

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)
        val_metrics = evaluate_loader(model, val_loader, device, criterion, collect_embeddings=False)
        val_f1 = float(val_metrics["macro_f1"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_f1,
                "val_uar": val_metrics["uar"],
            }
        )

        print(
            f"[{variant} | Fold {test_fold}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']*100:.2f}% | Val Macro-F1: {val_f1*100:.2f}%",
            flush=True,
        )

        min_ckpt_epoch = min(13, epochs)
        if epoch >= min_ckpt_epoch:
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
                    break

    # Restore best validation checkpoint
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Final evaluation on Validation, Concordant Test, and Emotion-Masking Test
    val_final = evaluate_loader(model, val_loader, device, criterion, collect_embeddings=False)
    test_final = evaluate_loader(model, test_loader, device, criterion, collect_embeddings=True)
    mask_final = evaluate_loader(model, mask_loader, device, criterion, collect_embeddings=True)

    elapsed_sec = round(time.time() - t_start, 2)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_checkpoint and best_state_dict is not None:
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state_dict, ckpt_dir / f"{variant}_fold{test_fold}.pt")

    result = {
        "variant": variant,
        "test_fold": test_fold,
        "best_epoch": best_epoch,
        "elapsed_sec": elapsed_sec,
        "val_metrics": {k: v for k, v in val_final.items() if k != "predictions"},
        "test_concordant": {k: v for k, v in test_final.items() if k != "predictions"},
        "test_masking": {k: v for k, v in mask_final.items() if k != "predictions"},
        "history": history,
        "oof_test_predictions": test_final["predictions"],
        "oof_masking_predictions": mask_final["predictions"],
    }

    run_json = output_dir / f"run_{variant}_fold{test_fold}.json"
    with open(run_json, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in result.items() if not k.startswith("oof_")}, f, indent=2)

    print(
        f"==> DONE [{variant} | Fold {test_fold}] ({elapsed_sec:.1f}s) | "
        f"Test Acc: {test_final['accuracy']*100:.2f}% | "
        f"Test Macro-F1: {test_final['macro_f1']*100:.2f}% | "
        f"Masking Acc: {mask_final['accuracy']*100:.2f}% (AudioAtt={mask_final['mean_audio_att_weight']:.2f})"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Module 1 on a single CV fold.")
    parser.add_argument("--variant", type=str, default="cvt_mscam_fusion", choices=VALID_VARIANTS)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-ckpt", action="store_true")
    args = parser.parse_args()

    train_and_evaluate_fold(
        variant=args.variant,
        test_fold=args.fold,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_checkpoint=args.save_ckpt,
    )


if __name__ == "__main__":
    main()
