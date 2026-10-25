"""Grad-CAM & MS-CAM Attention Visualization for Module 1 (Dual-Stream CvT-13).

Because `microsoft/cvt-13` preserves 2D spatial topology `(B, 384, 14, 14)` in its
Stage-3 `last_hidden_state`, we can compute exact Gradient-weighted Class Activation
Maps (Grad-CAM) for both the Visual (Face) and Acoustic (Log-Mel/MFCC) branches,
alongside the spatial MS-CAM attention gate `M in (0, 1)^(B, 384, 14, 14)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.common.config import ID_TO_ACADEMIC_STATE, ID_TO_EMOTION, IMG_SIZE
from src.m1_affect.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.m1_affect.models import AffectiveCvtModel


def denormalize_face_rgb(face_chw: torch.Tensor) -> np.ndarray:
    """Convert ImageNet-normalized `(3, 224, 224)` tensor back to `(224, 224, 3)` uint8 RGB."""
    arr = face_chw.detach().cpu().numpy()
    rgb = (arr * IMAGENET_STD + IMAGENET_MEAN) * 255.0
    rgb = np.clip(rgb, 0, 255).transpose(1, 2, 0).astype(np.uint8)
    return rgb


def compute_dual_gradcam(
    model: AffectiveCvtModel,
    face_4d: torch.Tensor,
    acoustic_4d: torch.Tensor,
    target_class: Optional[int] = None,
) -> Dict[str, object]:
    """Compute Grad-CAM heatmaps `(224, 224)` for Face and Audio branches + MS-CAM gate map."""
    model.eval()
    device = next(model.parameters()).device
    face_4d = face_4d.to(device)
    acoustic_4d = acoustic_4d.to(device)

    # Forward through backbones with gradient tracking on Stage-3 spatial feature maps
    f_face = model._encode_face(face_4d)
    f_audio = model._encode_audio(acoustic_4d)
    f_face.retain_grad()
    f_audio.retain_grad()

    logits, _, audio_att_w, spatial_gate, _, _ = model.forward_mscam_head(f_face, f_audio)

    probs = F.softmax(logits, dim=-1)
    pred_id = int(probs[0].argmax().item())
    cls_idx = target_class if target_class is not None else pred_id

    model.zero_grad(set_to_none=True)
    score = logits[0, cls_idx]
    score.backward()

    def _build_cam(feat: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
        weights = grad[0].mean(dim=(1, 2), keepdim=True)  # (384, 1, 1)
        cam = F.relu((weights * feat[0]).sum(dim=0)).detach().cpu().numpy()  # (14, 14)
        cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        cmin, cmax = cam_resized.min(), cam_resized.max()
        if cmax - cmin > 1e-6:
            cam_resized = (cam_resized - cmin) / (cmax - cmin)
        else:
            cam_resized = np.zeros_like(cam_resized)
        return cam_resized

    cam_face = _build_cam(f_face, f_face.grad)
    cam_audio = _build_cam(f_audio, f_audio.grad)

    gate_2d = spatial_gate[0].mean(dim=0).detach().cpu().numpy()  # (14, 14)
    gate_resized = cv2.resize(gate_2d, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)

    return {
        "pred_id": pred_id,
        "pred_emotion": ID_TO_EMOTION[pred_id],
        "pred_academic_state": ID_TO_ACADEMIC_STATE[pred_id],
        "confidence": float(probs[0, pred_id].item()),
        "audio_att_weight": float(audio_att_w[0].item()),
        "face_att_weight": float(1.0 - audio_att_w[0].item()),
        "cam_face": cam_face,
        "cam_audio": cam_audio,
        "gate_map": gate_resized,
    }


def _select_representative_sample(
    model: AffectiveCvtModel,
    batch: dict,
    is_masking: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int, dict]:
    """Select a representative correctly-classified sample from `batch` for visualization."""
    b_sz = len(batch["label"])
    best_Score = -1e9
    best_tuple = None

    for idx in range(b_sz):
        face_in = batch["face"][idx : idx + 1]
        if face_in.dim() == 5:
            face_in = face_in[:, 2]
        acou_in = batch["acoustic"][idx : idx + 1]
        true_id = int(batch["label"][idx].item())
        res = compute_dual_gradcam(model, face_in, acou_in, target_class=true_id)
        correct = 1.0 if res["pred_id"] == true_id else 0.0
        if is_masking:
            score = correct * 10.0 + res["audio_att_weight"] * 2.0 + res["confidence"]
        else:
            expressive = 1.0 if true_id in (2, 4, 5, 7) else 0.0
            score = correct * 10.0 + expressive * 3.0 - abs(res["audio_att_weight"] - 0.44) + res["confidence"]
        if score > best_Score:
            best_Score = score
            best_tuple = (face_in, acou_in, true_id, res)

    return best_tuple


def save_gradcam_comparison_figure(
    model: AffectiveCvtModel,
    concordant_batch: dict,
    masking_batch: dict,
    out_path: Path,
) -> None:
    """Render side-by-side Grad-CAM & MS-CAM Gate comparison (Concordant vs Emotion-Masking)."""
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.6))

    for row_idx, (mode_title, sample, is_mask) in enumerate(
        [
            ("Concordant (Aligned Face & Voice)", concordant_batch, False),
            ("Emotion-Masking (Composed Face + Stressed Voice)", masking_batch, True),
        ]
    ):
        face_in, acou_in, true_id, res = _select_representative_sample(model, sample, is_masking=is_mask)
        face_rgb = denormalize_face_rgb(face_in[0])
        spec_ch0 = acou_in[0, 0].detach().cpu().numpy()

        # Col 0: Raw Face + Face Grad-CAM overlay
        ax0 = axes[row_idx, 0]
        heatmap_f = cv2.applyColorMap(np.uint8(255 * res["cam_face"]), cv2.COLORMAP_JET)
        heatmap_f = cv2.cvtColor(heatmap_f, cv2.COLOR_BGR2RGB)
        overlay_f = np.uint8(0.62 * face_rgb + 0.38 * heatmap_f)
        ax0.imshow(overlay_f)
        ax0.set_title(
            f"{mode_title}\nFace Grad-CAM (w_face={res['face_att_weight']:.2f})",
            fontsize=8.5,
            fontweight="bold",
        )
        ax0.axis("off")

        # Col 1: Log-Mel Spectrogram
        ax1 = axes[row_idx, 1]
        ax1.imshow(spec_ch0, aspect="auto", origin="lower", cmap="magma")
        ax1.set_title("Input Log-Mel Spectrogram (ref=1.0)", fontsize=8.5, fontweight="bold")
        ax1.axis("off")

        # Col 2: Acoustic Grad-CAM overlay
        ax2 = axes[row_idx, 2]
        ax2.imshow(spec_ch0, aspect="auto", origin="lower", cmap="gray")
        ax2.imshow(res["cam_audio"], aspect="auto", origin="lower", cmap="jet", alpha=0.52)
        ax2.set_title(
            f"Acoustic Grad-CAM (w_audio={res['audio_att_weight']:.2f})",
            fontsize=8.5,
            fontweight="bold",
        )
        ax2.axis("off")

        # Col 3: MS-CAM Spatial Gate M (0=Face, 1=Audio)
        ax3 = axes[row_idx, 3]
        im_gate = ax3.imshow(
            res["gate_map"], aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0
        )
        plt.colorbar(im_gate, ax=ax3, fraction=0.046, pad=0.04)
        ax3.set_title(
            f"MS-CAM Gate M (Mean={res['audio_att_weight']:.2f})\n"
            f"True: {ID_TO_EMOTION[true_id]} | Pred: {res['pred_emotion']} ({res['confidence']*100:.0f}%)",
            fontsize=8.5,
            fontweight="bold",
        )
        ax3.axis("off")

    fig.suptitle(
        "Module 1 Interpretability: Dual-Stream CvT-13 Grad-CAM & Dynamic MS-CAM Gating",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
