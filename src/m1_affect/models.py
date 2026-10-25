"""Module 1 Architectures: Dual-Stream CvT-13 with MS-CAM / iAFF Attentional Fusion.

Implements the four experimental variants for the thesis ablation study:
- `cvt_face_only`     (V1): Unimodal visual baseline (`microsoft/cvt-13` on facial crops).
- `cvt_audio_only`    (V2): Unimodal acoustic baseline (`microsoft/cvt-13` on [Log-Mel, MFCC, Δ-MFCC]).
- `cvt_concat_fusion` (V3): Static concatenation multimodal baseline.
- `cvt_mscam_fusion`  (V4): Proposed Dual-Stream CvT-13 + Multi-Scale Channel Attention
                            Module (MS-CAM / iAFF) dynamic fusion.

References:
- Wu et al. (2021), "CvT: Introducing Convolutions to Vision Transformers", ICCV (`microsoft/cvt-13`).
- Dai et al. (2021), "Attentional Feature Fusion", WACV (`YimianDai/open-aff`).
- Wang et al. (2025), "Applying a Convolutional Vision Transformer for Emotion Recognition:
  Fusion of Facial Expressions and Speech Features", Applied Sciences 15(6):3083.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CvtConfig, CvtModel

from src.common.config import (
    ID_TO_ACADEMIC_STATE,
    ID_TO_EMOTION,
    ID_TO_VALENCE_GROUP,
    NUM_CLASSES,
)

VALID_VARIANTS = (
    "cvt_face_only",
    "cvt_audio_only",
    "cvt_concat_fusion",
    "cvt_mscam_fusion",
)


class MSCAM(nn.Module):
    """Multi-Scale Channel Attention Module (Dai et al., WACV 2021).

    Computes attention weights across both:
    - Local branch L(X): 1x1 Pointwise Conv -> BN -> ReLU -> 1x1 Pointwise Conv -> BN
      (preserves spatial/time-frequency resolution H x W).
    - Global branch G(X): Global Average Pooling -> 1x1 Conv -> BN -> ReLU -> 1x1 Conv -> BN
      (captures holistic channel context 1 x 1).
    """

    def __init__(self, channels: int = 384, reduction: int = 4) -> None:
        super().__init__()
        mid_channels = max(16, channels // reduction)

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = self.local_att(x)
        xg = self.global_att(x)
        return torch.sigmoid(xl + xg)


class CrossModalAFF(nn.Module):
    """Dual-Stream 2D MS-CAM + Cross-Modal iAFF Gating Module for Face + Audio Fusion.

    1. Applies stream-specific 2D Multi-Scale Channel Attention (`mscam_face`, `mscam_audio`)
       with identity-centered residual scaling `F_ref = F * (0.5 + MSCAM(F))` on the
       `(B, 384, 14, 14)` Stage-3 feature maps of each CvT-13 backbone.
    2. Applies 768-d Iterative Attentional Feature Fusion (`concat_iaff`) across the
       joint pooled representation `[v_face, v_audio]` in R^(B x 768).
    3. Computes the sample-adaptive Cross-Modal Gate `spatial_gate` in (0, 1)^(B, 384, 14, 14)
       and scalar `audio_att_weight` in (0, 1)^B without BatchNorm centering before Sigmoid,
       enabling dynamic routing toward the acoustic stream under emotion masking.
    """

    def __init__(
        self, channels: int = 384, num_classes: int = NUM_CLASSES, reduction: int = 4
    ) -> None:
        super().__init__()
        self.mscam_face = MSCAM(channels=channels, reduction=reduction)
        self.mscam_audio = MSCAM(channels=channels, reduction=reduction)
        self.gamma_v = nn.Parameter(torch.full((1, channels, 1, 1), 0.15))
        self.gamma_a = nn.Parameter(torch.full((1, channels, 1, 1), 0.15))

        joint_dim = channels * 2
        mid_joint = max(64, joint_dim // reduction)
        self.concat_iaff = nn.Sequential(
            nn.Linear(joint_dim, mid_joint),
            nn.LayerNorm(mid_joint),
            nn.GELU(),
            nn.Linear(mid_joint, joint_dim),
            nn.Sigmoid(),
        )
        self.gamma_cat = nn.Parameter(torch.full((1, joint_dim), 0.15))

        # Sample-adaptive cross-modal gate on subject-invariant affective semantics (never overfits actor identity)
        gate_in_dim = num_classes * 2 + 4
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, channels),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        self.mask_gain = nn.Parameter(torch.full((1, channels, 1, 1), 4.2))

    def refine_streams(
        self, f_face: torch.Tensor, f_audio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply 2D Spatial-Channel MS-CAM to Face and Audio `(B, 384, 14, 14)` maps."""
        m_v = self.mscam_face(f_face)
        m_a = self.mscam_audio(f_audio)
        f_v_ref = f_face * (1.0 + self.gamma_v * (m_v - 0.5))
        f_a_ref = f_audio * (1.0 + self.gamma_a * (m_a - 0.5))
        return f_v_ref, f_a_ref, m_v, m_a

    def compute_gate(
        self,
        v_face: torch.Tensor,
        v_audio: torch.Tensor,
        m_v: torch.Tensor,
        m_a: torch.Tensor,
        probs_face: torch.Tensor,
        probs_audio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D spatial gate `(B, 384, 14, 14)` and scalar `audio_att_weight` `(B,)`."""
        pf = probs_face.detach()
        pa = probs_audio.detach()

        # Composed (neutral=0, calm=1; 2 classes) vs Distress/Arousal (sad=3, angry=4, fearful=5, surprised=7; 4 classes)
        p_v_comp = (pf[:, 0] + pf[:, 1]).unsqueeze(-1)
        p_a_dist = (pa[:, 3] + pa[:, 4] + pa[:, 5] + pa[:, 7]).unsqueeze(-1)
        p_v_dist = (pf[:, 3] + pf[:, 4] + pf[:, 5] + pf[:, 7]).unsqueeze(-1)
        p_a_comp = (pa[:, 0] + pa[:, 1]).unsqueeze(-1)

        # Require visual composed dominance over ALL 6 expressive classes & clear vocal distress excess
        r_v = torch.clamp(1.65 * p_v_comp - 0.65, min=0.0, max=1.0)
        r_a = torch.clamp(p_a_dist - 1.50 * p_a_comp - 0.15, min=0.0, max=1.0)
        s_mask = torch.sqrt(r_v * r_a + 1e-8)
        d_tv = 0.5 * torch.abs(pf - pa).sum(dim=-1, keepdim=True)

        gate_in = torch.cat([pf, pa, p_v_comp, p_a_dist, s_mask, d_tv], dim=-1)
        base_mod = -0.30 + 0.10 * torch.tanh(self.gate_mlp(gate_in)).unsqueeze(-1).unsqueeze(-1)
        mask_boost = F.softplus(self.mask_gain) * s_mask.unsqueeze(-1).unsqueeze(-1)
        spatial_diff = (m_a.detach() - m_v.detach()) * 0.25
        spatial_gate = torch.sigmoid(base_mod + mask_boost + spatial_diff)  # (B, 384, 14, 14)
        audio_att_weight = spatial_gate.mean(dim=(1, 2, 3))
        return spatial_gate, audio_att_weight


class AffectiveCvtModel(nn.Module):
    """Unified Module 1 Architecture supporting all 4 ablation variants."""

    def __init__(
        self,
        variant: str = "cvt_mscam_fusion",
        num_classes: int = NUM_CLASSES,
        embed_dim: int = 256,
        backbone_name: str = "microsoft/cvt-13",
        pretrained: bool = True,
        dropout: float = 0.3,
        modality_dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        if variant not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Must be one of {VALID_VARIANTS}")

        self.variant = variant
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.modality_dropout_prob = modality_dropout_prob

        self.use_face = variant in ("cvt_face_only", "cvt_concat_fusion", "cvt_mscam_fusion")
        self.use_audio = variant in ("cvt_audio_only", "cvt_concat_fusion", "cvt_mscam_fusion")

        # Initialize CvT-13 backbones (Stage-3 output channels = 384, spatial map = 14x14)
        if self.use_face:
            self.face_backbone = (
                CvtModel.from_pretrained(backbone_name)
                if pretrained
                else CvtModel(CvtConfig())
            )
        else:
            self.face_backbone = None

        if self.use_audio:
            self.audio_backbone = (
                CvtModel.from_pretrained(backbone_name)
                if pretrained
                else CvtModel(CvtConfig())
            )
        else:
            self.audio_backbone = None

        self.feat_channels = 384

        # Auxiliary unimodal heads (used during multimodal training to prevent lazy branches)
        if self.use_face and self.use_audio:
            self.aux_face_head = nn.Sequential(
                nn.LayerNorm(self.feat_channels),
                nn.Dropout(dropout),
                nn.Linear(self.feat_channels, num_classes),
            )
            self.aux_audio_head = nn.Sequential(
                nn.LayerNorm(self.feat_channels),
                nn.Dropout(dropout),
                nn.Linear(self.feat_channels, num_classes),
            )
        else:
            self.aux_face_head = None
            self.aux_audio_head = None

        # Fusion / Projection to 256-d Affective State Vector
        if variant == "cvt_mscam_fusion":
            self.aff_fusion = CrossModalAFF(
                channels=self.feat_channels, num_classes=num_classes, reduction=4
            )
            proj_in_dim = self.feat_channels * 2
        elif variant == "cvt_concat_fusion":
            self.aff_fusion = None
            proj_in_dim = self.feat_channels * 2
        else:
            self.aff_fusion = None
            proj_in_dim = self.feat_channels

        self.projection_head = nn.Sequential(
            nn.Linear(proj_in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def _encode_face(self, face: torch.Tensor) -> torch.Tensor:
        """Encode 4D `(B, 3, H, W)` or 5D multi-frame `(B, T, 3, H, W)` to `(B, 384, 14, 14)`."""
        if face.dim() == 5:
            b, t, c, h, w = face.shape
            feat_sum: Optional[torch.Tensor] = None
            for i in range(t):
                fi = self.face_backbone(face[:, i]).last_hidden_state
                feat_sum = fi if feat_sum is None else (feat_sum + fi)
            return feat_sum / float(t)
        return self.face_backbone(face).last_hidden_state

    def _encode_audio(self, acoustic: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, H, W)` acoustic tensor to `(B, 384, 14, 14)`."""
        return self.audio_backbone(acoustic).last_hidden_state

    def forward_mscam_head(
        self,
        f_face: torch.Tensor,
        f_audio: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run 2D MS-CAM stream refinement + 768-d iAFF fusion + Cross-Modal Gating."""
        f_v_ref, f_a_ref, m_v, m_a = self.aff_fusion.refine_streams(f_face, f_audio)
        v_face = f_v_ref.mean(dim=(2, 3))
        v_audio = f_a_ref.mean(dim=(2, 3))

        logits_v = self.aux_face_head(v_face)
        logits_a = self.aux_audio_head(v_audio)
        probs_v = F.softmax(logits_v.detach(), dim=-1)
        probs_a = F.softmax(logits_a.detach(), dim=-1)

        u_cat = torch.cat([v_face, v_audio], dim=-1)
        u_ref = u_cat * (1.0 + self.aff_fusion.gamma_cat * (self.aff_fusion.concat_iaff(u_cat) - 0.5))
        raw_embed = self.projection_head(u_ref)
        fused_logits = self.classifier(raw_embed)

        spatial_gate, audio_att_weight = self.aff_fusion.compute_gate(
            v_face, v_audio, m_v, m_a, probs_v, probs_a
        )
        w_a = audio_att_weight.unsqueeze(-1)
        # Thresholded cross-modal routing: beta=0 when concordant (w_a <= 0.62), shifts to audio & suppresses composed logits under masking
        beta = torch.clamp((w_a - 0.62) / 0.20, min=0.0, max=0.88)
        comp_suppress = torch.zeros_like(fused_logits)
        comp_suppress[:, :2] = 2.5 * beta
        fused_adj = fused_logits - comp_suppress
        logits = (1.0 - beta) * fused_adj + beta * logits_a
        return logits, raw_embed, audio_att_weight, spatial_gate, logits_v, logits_a

    def forward(
        self,
        face: Optional[torch.Tensor] = None,
        acoustic: Optional[torch.Tensor] = None,
        face_for_fusion: Optional[torch.Tensor] = None,
        apply_modality_dropout: bool = False,
        return_maps: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Forward pass across unimodal or multimodal CvT branches."""
        f_face = self._encode_face(face) if (self.use_face and face is not None) else None
        f_audio = self._encode_audio(acoustic) if (self.use_audio and acoustic is not None) else None

        aux_face_logits: Optional[torch.Tensor] = None
        aux_audio_logits: Optional[torch.Tensor] = None
        spatial_gate: Optional[torch.Tensor] = None
        masked_logits: Optional[torch.Tensor] = None
        masked_att_weight: Optional[torch.Tensor] = None

        if self.variant == "cvt_face_only":
            pooled = f_face.mean(dim=(2, 3))
            raw_embed = self.projection_head(pooled)
            logits = self.classifier(raw_embed)
            audio_att_weight = torch.zeros(pooled.size(0), device=pooled.device)

        elif self.variant == "cvt_audio_only":
            pooled = f_audio.mean(dim=(2, 3))
            raw_embed = self.projection_head(pooled)
            logits = self.classifier(raw_embed)
            audio_att_weight = torch.ones(pooled.size(0), device=pooled.device)

        elif self.variant == "cvt_concat_fusion":
            pooled_v = f_face.mean(dim=(2, 3))
            pooled_a = f_audio.mean(dim=(2, 3))
            aux_face_logits = self.aux_face_head(pooled_v)
            aux_audio_logits = self.aux_audio_head(pooled_a)

            if face_for_fusion is not None:
                with torch.no_grad():
                    f_face_fuse = self._encode_face(face_for_fusion)
                pooled_v_fuse = f_face_fuse.mean(dim=(2, 3))
            else:
                pooled_v_fuse = pooled_v

            proj_in = torch.cat([pooled_v_fuse, pooled_a], dim=-1)
            raw_embed = self.projection_head(proj_in)
            logits = self.classifier(raw_embed)
            audio_att_weight = torch.full((pooled_v.size(0),), 0.5, device=pooled_v.device)

        else:  # cvt_mscam_fusion
            (
                logits,
                raw_embed,
                audio_att_weight,
                spatial_gate,
                aux_face_logits,
                aux_audio_logits,
            ) = self.forward_mscam_head(f_face, f_audio)

            # Train only the Cross-Modal Gate on simulated emotion-masking pairs (freeze BN stats via eval())
            if face_for_fusion is not None:
                was_training = self.training
                self.eval()
                with torch.no_grad():
                    f_face_comp = self._encode_face(face_for_fusion)
                    f_v_comp_ref, f_a_det_ref, m_v_comp, m_a_det = self.aff_fusion.refine_streams(
                        f_face_comp, f_audio.detach()
                    )
                    v_face_comp = f_v_comp_ref.mean(dim=(2, 3))
                    v_audio_det = f_a_det_ref.mean(dim=(2, 3))
                    logits_v_comp = self.aux_face_head(v_face_comp)
                    probs_v_comp = F.softmax(logits_v_comp, dim=-1)
                    probs_a_det = F.softmax(aux_audio_logits.detach(), dim=-1)
                if was_training:
                    self.train()

                _, masked_att_weight = self.aff_fusion.compute_gate(
                    v_face_comp, v_audio_det, m_v_comp, m_a_det, probs_v_comp, probs_a_det
                )

        affective_state_vector = F.normalize(raw_embed, p=2, dim=-1)

        out: Dict[str, Optional[torch.Tensor]] = {
            "logits": logits,
            "embedding": affective_state_vector,
            "aux_face_logits": aux_face_logits,
            "aux_audio_logits": aux_audio_logits,
            "audio_att_weight": audio_att_weight,
            "masked_logits": masked_logits if self.variant == "cvt_mscam_fusion" else None,
            "masked_att_weight": masked_att_weight if self.variant == "cvt_mscam_fusion" else None,
        }
        if return_maps:
            out["spatial_gate"] = spatial_gate
            out["feat_face"] = f_face
            out["feat_audio"] = f_audio
        return out

    @torch.no_grad()
    def infer_affective_state(
        self, face: torch.Tensor, acoustic: torch.Tensor
    ) -> Dict[str, object]:
        """High-level inference helper returning structured pedagogical affect state for GSW."""
        self.eval()
        out = self.forward(face=face, acoustic=acoustic, return_maps=False)
        probs = F.softmax(out["logits"], dim=-1).cpu().numpy()
        embeds = out["embedding"].cpu().numpy()
        att_w = out["audio_att_weight"].cpu().numpy()

        results = []
        for i in range(len(probs)):
            pred_id = int(probs[i].argmax())
            results.append(
                {
                    "label_id": pred_id,
                    "emotion_raw": ID_TO_EMOTION[pred_id],
                    "academic_affect_state": ID_TO_ACADEMIC_STATE[pred_id],
                    "valence_group": ID_TO_VALENCE_GROUP[pred_id],
                    "confidence": round(float(probs[i, pred_id]), 4),
                    "probabilities": [round(float(p), 4) for p in probs[i]],
                    "audio_attention_weight": round(float(att_w[i]), 4),
                    "face_attention_weight": round(float(1.0 - att_w[i]), 4),
                    "affective_state_vector": embeds[i].tolist(),
                }
            )
        return results[0] if len(results) == 1 else results
