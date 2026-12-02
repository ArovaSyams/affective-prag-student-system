"""Live Module 1 Inference, Dual Grad-CAM & Multimodal Preprocessing for Module 4 Dashboard.

Provides:
  1. Cached offline loading of the saved Fold-0 checkpoint
     (`experiments/m1_results/checkpoints/cvt_mscam_fusion_fold0.pt`) on CPU so GPU VRAM
     remains 100% free for local Ollama (`qwen2.5:3b`) RAG generation.
  2. Tensor resolution for archived Dataset v2 & Emotion-Masking pairs (`data/processed_v2/`),
     plus a Cross-Modal Masking Mixer to combine any face sample with any vocal sample.
  3. Raw media preprocessing for live uploads (`.png/.jpg` image, `.mp4` video, `.wav` speech)
     using lazy optional `cv2`/`librosa` imports with clean Python-3.13-safe fallbacks.
  4. Full 5-frame multimodal inference + Dual-Stream Grad-CAM & MS-CAM Spatial Gate `M`
     visualization rendered natively via PyTorch bicubic interpolation, Matplotlib, and Pillow
     (no mandatory `cv2` dependency for Grad-CAM visualization).
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.common.config import (
    AUDIO_DURATION,
    EXPERIMENTS_DIR,
    FACE_PAD_RATIO,
    FMAX,
    FRAME_POSITIONS,
    HOP_LENGTH,
    ID_TO_ACADEMIC_STATE,
    ID_TO_EMOTION,
    IMG_SIZE,
    N_FFT,
    N_FRAMES,
    N_MELS,
    N_MFCC,
    PROCESSED_V2_DIR,
    SAMPLE_RATE,
    TRIM_TOP_DB,
    get_actor_fold,
)
from src.dashboard.data_loader import load_processed_v2_catalog
from src.m1_affect.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.m1_affect.models import AffectiveCvtModel

DEFAULT_CKPT_PATH: Path = EXPERIMENTS_DIR / "m1_results" / "checkpoints" / "cvt_mscam_fusion_fold0.pt"
MASKING_GATE_THRESHOLD: float = 0.60

_CACHED_M1_MODELS: Dict[Tuple[str, str], AffectiveCvtModel] = {}


def load_m1_fold0_model(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    device: str = "cpu",
) -> AffectiveCvtModel:
    """Load and cache `AffectiveCvtModel` (`cvt_mscam_fusion`) from local Fold-0 weights."""
    resolved = str(Path(ckpt_path).resolve())
    cache_key = (resolved, device)
    if cache_key in _CACHED_M1_MODELS:
        return _CACHED_M1_MODELS[cache_key]

    if not Path(resolved).exists():
        raise FileNotFoundError(
            f"Missing M1 checkpoint at {resolved}. Verify Phase 2 checkpoint exists locally."
        )

    model = AffectiveCvtModel(
        variant="cvt_mscam_fusion",
        pretrained=False,
    )
    state_dict = torch.load(resolved, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    _CACHED_M1_MODELS[cache_key] = model
    return model


def _normalize_faces_and_acoustic(
    faces_uint8: np.ndarray,
    acoustic_raw: np.ndarray,
    stats: dict,
    fold_key: str = "0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize `(T, 224, 224, 3)` RGB uint8 and `(3, 224, 224)` acoustic tensor using Fold stats."""
    if faces_uint8.ndim != 4 or faces_uint8.shape[1:] != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError(f"Expected faces_uint8 shape (T, 224, 224, 3), got {faces_uint8.shape}")
    if acoustic_raw.shape != (3, IMG_SIZE, IMG_SIZE):
        raise ValueError(f"Expected acoustic_raw shape (3, 224, 224), got {acoustic_raw.shape}")

    norm_frames = []
    for i in range(faces_uint8.shape[0]):
        chw = faces_uint8[i].astype(np.float32).transpose(2, 0, 1) / 255.0
        norm_frames.append((chw - IMAGENET_MEAN) / IMAGENET_STD)
    face_5d = torch.from_numpy(np.stack(norm_frames, axis=0)).unsqueeze(0).float()  # (1, T, 3, 224, 224)

    fold_stats = stats["folds"][str(fold_key)]
    acou_mean = np.asarray(fold_stats["mean"], dtype=np.float32).reshape(3, 1, 1)
    acou_std = np.asarray(fold_stats["std"], dtype=np.float32).reshape(3, 1, 1)
    acou_norm = (acoustic_raw.astype(np.float32) - acou_mean) / acou_std
    acoustic_4d = torch.from_numpy(acou_norm).unsqueeze(0).float()  # (1, 3, 224, 224)
    return face_5d, acoustic_4d


def resolve_sample_tensors(
    source_sample_id: str,
    proc_dir: Path = PROCESSED_V2_DIR,
) -> Dict[str, Any]:
    """Resolve `source_sample_id` (`01-...` or `mask_01-...`) into raw & normalized tensors."""
    proc_dir = Path(proc_dir)
    meta_df, mask_df, stats = load_processed_v2_catalog(proc_dir)

    if source_sample_id.startswith("mask_"):
        sub = mask_df[mask_df["masking_id"] == source_sample_id]
        if sub.empty:
            raise KeyError(f"Masking sample '{source_sample_id}' not found in metadata_masking_test.csv")
        row = sub.iloc[0].to_dict()
        is_masking_pair = True
        face_sample_id = str(row["face_sample_id"])
        audio_sample_id = str(row["audio_sample_id"])
    else:
        sub = meta_df[meta_df["sample_id"] == source_sample_id]
        if sub.empty:
            raise KeyError(f"Sample '{source_sample_id}' not found in metadata_v2.csv")
        row = sub.iloc[0].to_dict()
        is_masking_pair = False
        face_sample_id = str(row["sample_id"])
        audio_sample_id = str(row["sample_id"])

    faces_uint8 = np.load(proc_dir / str(row["face_npy_path"])).astype(np.uint8)
    acoustic_raw = np.load(proc_dir / str(row["acoustic_npy_path"])).astype(np.float32)

    actor_id = int(row["actor_id"])
    sample_fold = int(row.get("fold", get_actor_fold(actor_id)))
    # Fold-0 checkpoint was trained strictly with Fold-0 acoustic normalization stats
    face_5d, acoustic_4d = _normalize_faces_and_acoustic(faces_uint8, acoustic_raw, stats, fold_key="0")

    return {
        "source_sample_id": source_sample_id,
        "face_sample_id": face_sample_id,
        "audio_sample_id": audio_sample_id,
        "actor_id": actor_id,
        "fold": sample_fold,
        "is_masking_pair": is_masking_pair,
        "is_strict_fold0_unseen_test_actor": actor_id in (1, 2, 3, 4),
        "faces_uint8": faces_uint8,
        "acoustic_raw": acoustic_raw,
        "face_5d": face_5d,
        "acoustic_4d": acoustic_4d,
        "metadata": row,
    }


def build_custom_mixer_tensors(
    face_sample_id: str,
    audio_sample_id: str,
    proc_dir: Path = PROCESSED_V2_DIR,
) -> Dict[str, Any]:
    """Combine any Dataset v2 facial clip with any acoustic clip for live masking tests."""
    proc_dir = Path(proc_dir)
    meta_df, _, stats = load_processed_v2_catalog(proc_dir)

    f_sub = meta_df[meta_df["sample_id"] == face_sample_id]
    a_sub = meta_df[meta_df["sample_id"] == audio_sample_id]
    if f_sub.empty:
        raise KeyError(f"Face sample '{face_sample_id}' not found in metadata_v2.csv")
    if a_sub.empty:
        raise KeyError(f"Audio sample '{audio_sample_id}' not found in metadata_v2.csv")

    f_row = f_sub.iloc[0].to_dict()
    a_row = a_sub.iloc[0].to_dict()
    faces_uint8 = np.load(proc_dir / str(f_row["face_npy_path"])).astype(np.uint8)
    acoustic_raw = np.load(proc_dir / str(a_row["acoustic_npy_path"])).astype(np.float32)

    face_5d, acoustic_4d = _normalize_faces_and_acoustic(faces_uint8, acoustic_raw, stats, fold_key="0")
    actor_id = int(a_row["actor_id"])

    return {
        "source_sample_id": f"mixer_{face_sample_id}__{audio_sample_id}",
        "face_sample_id": face_sample_id,
        "audio_sample_id": audio_sample_id,
        "actor_id": actor_id,
        "fold": int(a_row["fold"]),
        "is_masking_pair": str(f_row["emotion_raw"]) in ("neutral", "calm")
        and str(a_row["emotion_raw"]) not in ("neutral", "calm", "happy"),
        "is_strict_fold0_unseen_test_actor": actor_id in (1, 2, 3, 4) and int(f_row["actor_id"]) in (1, 2, 3, 4),
        "faces_uint8": faces_uint8,
        "acoustic_raw": acoustic_raw,
        "face_5d": face_5d,
        "acoustic_4d": acoustic_4d,
        "metadata": {
            "face_emotion": f_row["emotion_raw"],
            "audio_emotion": a_row["emotion_raw"],
            "audio_academic_state": a_row["academic_affect_state"],
        },
    }


def _detect_face_crop_rgb(frame_rgb: np.ndarray) -> Tuple[np.ndarray, str]:
    """Detect & crop face square via OpenCV Haar Cascade if available, else center-square crop."""
    h_img, w_img = frame_rgb.shape[:2]

    try:
        import cv2  # Lazy import so headless smoke tests never fail without opencv-python

        # OpenCV 4.x exposes CascadeClassifier & cv2.data; OpenCV 5.x removed legacy Haar API
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(haar_path)
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if len(faces) > 0:
                x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
                pad_x, pad_y = int(round(FACE_PAD_RATIO * w)), int(round(FACE_PAD_RATIO * h))
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w_img, x + w + pad_x)
                y2 = min(h_img, y + h + pad_y)
                if x2 > x1 + 20 and y2 > y1 + 20:
                    crop = frame_rgb[y1:y2, x1:x2]
                    resized = np.asarray(
                        Image.fromarray(crop).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                    return resized, "opencv_haar"
    except (ImportError, AttributeError):
        pass

    min_dim = min(h_img, w_img)
    sx = (w_img - min_dim) // 2
    sy = (h_img - min_dim) // 2
    crop = frame_rgb[sy : sy + min_dim, sx : sx + min_dim]
    resized = np.asarray(
        Image.fromarray(crop).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    return resized, "center_square_fallback"


def _resize_channel_bicubic(arr_2d: np.ndarray, target_size: int = IMG_SIZE) -> np.ndarray:
    """Resize a 2D float matrix smoothly to `(target_size, target_size)` using `cv2` or PyTorch."""
    try:
        import cv2

        return cv2.resize(
            arr_2d.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_CUBIC
        )
    except ImportError:
        t = torch.from_numpy(arr_2d.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        out = F.interpolate(t, size=(target_size, target_size), mode="bicubic", align_corners=False)
        return out[0, 0].numpy().astype(np.float32)


def preprocess_uploaded_media(
    face_bytes: Optional[bytes] = None,
    face_filename: str = "",
    audio_bytes: Optional[bytes] = None,
    audio_filename: str = "",
    fallback_sample_id: str = "01-01-01-01-01-01",
    proc_dir: Path = PROCESSED_V2_DIR,
) -> Dict[str, Any]:
    """Preprocess raw uploaded face image/video and/or `.wav` speech clip for live M1 inference."""
    proc_dir = Path(proc_dir)
    _, _, stats = load_processed_v2_catalog(proc_dir)
    base_bundle = resolve_sample_tensors(fallback_sample_id, proc_dir)

    detect_method = "dataset_v2_preextracted"
    audio_method = "dataset_v2_preextracted"

    if face_bytes:
        ext = Path(face_filename).suffix.lower()
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            img_rgb = np.asarray(Image.open(io.BytesIO(face_bytes)).convert("RGB"), dtype=np.uint8)
            crop_224, detect_method = _detect_face_crop_rgb(img_rgb)
            faces_uint8 = np.repeat(crop_224[None, ...], N_FRAMES, axis=0).astype(np.uint8)
        elif ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
            try:
                import cv2
            except ImportError as exc:
                raise RuntimeError(
                    "Raw video upload requires `opencv-python`. Install it in Conda env "
                    "`affective-prag-student-system` via:\n  pip install opencv-python"
                ) from exc

            tmp_vid_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(face_bytes)
                    tmp_vid_path = tmp.name

                cap = cv2.VideoCapture(tmp_vid_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames <= 0:
                    cap.release()
                    raise ValueError("Uploaded video contains no readable frames.")
                crops = []
                methods_used = []
                for pos in FRAME_POSITIONS:
                    f_idx = min(max(0, int(round(pos * (total_frames - 1)))), total_frames - 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ret, frame_bgr = cap.read()
                    if not ret or frame_bgr is None:
                        continue
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    crop_rgb, m_used = _detect_face_crop_rgb(frame_rgb)
                    crops.append(crop_rgb)
                    methods_used.append(m_used)
                cap.release()
                if not crops:
                    raise ValueError("Unable to decode video frames from uploaded file.")
                while len(crops) < N_FRAMES:
                    crops.append(crops[-1])
                faces_uint8 = np.stack(crops[:N_FRAMES], axis=0).astype(np.uint8)
                detect_method = (
                    "opencv_haar" if "opencv_haar" in methods_used else "center_square_fallback"
                )
            finally:
                if tmp_vid_path and os.path.exists(tmp_vid_path):
                    os.unlink(tmp_vid_path)
        else:
            raise ValueError(f"Unsupported visual file extension '{ext}'. Use .png, .jpg, or .mp4.")
    else:
        faces_uint8 = base_bundle["faces_uint8"]

    if audio_bytes:
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError(
                "Raw `.wav` upload requires `librosa` and `soundfile`. Run inside Conda env "
                "`affective-prag-student-system`:\n  pip install librosa soundfile opencv-python"
            ) from exc

        aud_ext = Path(audio_filename).suffix.lower() or ".wav"
        tmp_aud_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=aud_ext) as tmp:
                tmp.write(audio_bytes)
                tmp_aud_path = tmp.name

            y, sr = librosa.load(tmp_aud_path, sr=SAMPLE_RATE)
            y_trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
            target_len = int(SAMPLE_RATE * AUDIO_DURATION)
            if len(y_trimmed) < target_len:
                y_fixed = np.pad(y_trimmed, (0, target_len - len(y_trimmed)), mode="constant")
            else:
                y_fixed = y_trimmed[:target_len]

            mel_spec = librosa.feature.melspectrogram(
                y=y_fixed,
                sr=sr,
                n_mels=N_MELS,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                fmax=FMAX,
            )
            log_mel = librosa.power_to_db(mel_spec, ref=1.0, amin=1e-10, top_db=None)
            mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=N_MFCC)
            delta_mfcc = librosa.feature.delta(mfcc)

            ch0 = _resize_channel_bicubic(log_mel, IMG_SIZE)
            ch1 = _resize_channel_bicubic(mfcc, IMG_SIZE)
            ch2 = _resize_channel_bicubic(delta_mfcc, IMG_SIZE)
            acoustic_raw = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
            audio_method = f"librosa_{aud_ext.lstrip('.')}"
        finally:
            if tmp_aud_path and os.path.exists(tmp_aud_path):
                os.unlink(tmp_aud_path)
    else:
        acoustic_raw = base_bundle["acoustic_raw"]

    face_5d, acoustic_4d = _normalize_faces_and_acoustic(faces_uint8, acoustic_raw, stats, fold_key="0")

    return {
        "source_sample_id": f"upload_{face_filename or 'preset'}__{audio_filename or 'preset'}",
        "face_sample_id": face_filename or base_bundle["face_sample_id"],
        "audio_sample_id": audio_filename or base_bundle["audio_sample_id"],
        "actor_id": int(base_bundle["actor_id"]),
        "fold": int(base_bundle["fold"]),
        "is_masking_pair": False,
        "is_strict_fold0_unseen_test_actor": False,
        "faces_uint8": faces_uint8,
        "acoustic_raw": acoustic_raw,
        "face_5d": face_5d,
        "acoustic_4d": acoustic_4d,
        "preprocessing_info": {
            "face_method": detect_method,
            "audio_method": audio_method,
        },
    }


def _upsample_2d_bicubic(arr_2d: np.ndarray, normalize_01: bool = True) -> np.ndarray:
    """Upsample a `(14, 14)` map to `(224, 224)` natively with PyTorch bicubic interpolation."""
    t = torch.from_numpy(arr_2d.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(IMG_SIZE, IMG_SIZE), mode="bicubic", align_corners=False)[0, 0]
    out = up.numpy().astype(np.float32)
    if normalize_01:
        out = np.maximum(out, 0.0)
        cmin, cmax = float(out.min()), float(out.max())
        if cmax - cmin > 1e-6:
            out = (out - cmin) / (cmax - cmin)
        else:
            out = np.zeros_like(out)
    else:
        out = np.clip(out, 0.0, 1.0)
    return out


def _render_gradcam_panel_png(
    face_rgb: np.ndarray,
    acoustic_raw: np.ndarray,
    cam_face: np.ndarray,
    cam_audio: np.ndarray,
    gate_map: np.ndarray,
    pred_state: str,
    pred_emotion: str,
    confidence: float,
    w_audio: float,
    w_face: float,
    acoustic_channel: int = 0,
) -> bytes:
    """Render a clean 4-panel Dual Grad-CAM + MS-CAM Spatial Gate figure as PNG bytes."""
    from src.dashboard.ui_components import humanize_emotion, humanize_state

    jet_cmap = matplotlib.colormaps["jet"]
    heatmap_f = (jet_cmap(np.clip(cam_face, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
    overlay_f = np.clip(0.62 * face_rgb.astype(np.float32) + 0.38 * heatmap_f, 0, 255).astype(np.uint8)

    ch_names = {
        0: "2. Voice Frequency Map (Log-Mel)",
        1: "2. Voice Tone Profile (MFCC)",
        2: "2. Vocal Dynamics (Delta-MFCC)",
    }
    spec_2d = acoustic_raw[acoustic_channel]
    clean_state = humanize_state(pred_state)
    clean_emo = humanize_emotion(pred_emotion)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9))
    fig.patch.set_facecolor("white")

    axes[0].imshow(overlay_f)
    axes[0].set_title(
        f"1. Facial Attention Focus\n(Face Weight: {w_face * 100:.0f}%)",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
    )
    axes[0].axis("off")

    axes[1].imshow(spec_2d, aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title(
        ch_names.get(acoustic_channel, "2. Voice Acoustic Map") + "\n(3-Second Speech Window)",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
    )
    axes[1].axis("off")

    axes[2].imshow(spec_2d, aspect="auto", origin="lower", cmap="gray")
    axes[2].imshow(cam_audio, aspect="auto", origin="lower", cmap="jet", alpha=0.52)
    axes[2].set_title(
        f"3. Vocal Stress Attention\n(Voice Weight: {w_audio * 100:.0f}%)",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
    )
    axes[2].axis("off")

    im_gate = axes[3].imshow(gate_map, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    plt.colorbar(im_gate, ax=axes[3], fraction=0.046, pad=0.04)
    mask_tag = "Hidden Masking" if w_audio >= MASKING_GATE_THRESHOLD else "Aligned Expression"
    axes[3].set_title(
        f"4. Cross-Modal Gate ({mask_tag})\n{clean_state} ({clean_emo}, {confidence * 100:.0f}%)",
        fontsize=9.2,
        fontweight="bold",
        color="#0f172a",
    )
    axes[3].axis("off")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def run_m1_inference_and_explainability(
    face_5d: torch.Tensor,
    acoustic_4d: torch.Tensor,
    faces_uint8: np.ndarray,
    acoustic_raw: np.ndarray,
    frame_idx: int = 2,
    target_class: Optional[int] = None,
    acoustic_channel: int = 0,
    model: Optional[AffectiveCvtModel] = None,
) -> Dict[str, Any]:
    """Execute 5-frame M1 inference + single-frame Dual Grad-CAM & MS-CAM Spatial Gate visualization."""
    if model is None:
        model = load_m1_fold0_model()

    device = next(model.parameters()).device
    face_5d_dev = face_5d.to(device)
    acoustic_4d_dev = acoustic_4d.to(device)

    # 1. Full 5-frame prediction + 256-d affective state vector (matches Phase 2 evaluation protocol)
    infer_out = model.infer_affective_state(face_5d_dev, acoustic_4d_dev)
    pred_id = int(infer_out["label_id"])
    w_audio = float(infer_out["audio_attention_weight"])
    w_face = float(infer_out["face_attention_weight"])
    masking_flag = bool(w_audio >= MASKING_GATE_THRESHOLD)

    # 2. Single-keyframe Dual Grad-CAM + Spatial Gate map M
    safe_idx = max(0, min(int(frame_idx), int(face_5d_dev.shape[1]) - 1))
    face_4d = face_5d_dev[:, safe_idx]
    cls_idx = int(target_class) if target_class is not None else pred_id

    model.eval()
    with torch.enable_grad():
        f_face = model._encode_face(face_4d)
        f_audio = model._encode_audio(acoustic_4d_dev)
        f_face.retain_grad()
        f_audio.retain_grad()

        logits, _, _, spatial_gate, _, _ = model.forward_mscam_head(f_face, f_audio)
        model.zero_grad(set_to_none=True)
        score = logits[0, cls_idx]
        score.backward()

        def _cam_14(feat: torch.Tensor) -> np.ndarray:
            if feat.grad is None:
                return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
            weights = feat.grad[0].mean(dim=(1, 2), keepdim=True)
            cam_14 = F.relu((weights * feat[0]).sum(dim=0)).detach().cpu().numpy()
            return _upsample_2d_bicubic(cam_14, normalize_01=True)

        cam_face = _cam_14(f_face)
        cam_audio = _cam_14(f_audio)
        gate_14 = spatial_gate[0].mean(dim=0).detach().cpu().numpy()
        gate_map = _upsample_2d_bicubic(gate_14, normalize_01=False)
        model.zero_grad(set_to_none=True)

    face_rgb = faces_uint8[min(safe_idx, faces_uint8.shape[0] - 1)]
    panel_png = _render_gradcam_panel_png(
        face_rgb=face_rgb,
        acoustic_raw=acoustic_raw,
        cam_face=cam_face,
        cam_audio=cam_audio,
        gate_map=gate_map,
        pred_state=str(infer_out["academic_affect_state"]),
        pred_emotion=str(infer_out["emotion_raw"]),
        confidence=float(infer_out["confidence"]),
        w_audio=w_audio,
        w_face=w_face,
        acoustic_channel=acoustic_channel,
    )

    return {
        **infer_out,
        "emotion_masking_flag": masking_flag,
        "masking_threshold": MASKING_GATE_THRESHOLD,
        "explained_class_id": cls_idx,
        "explained_class_state": ID_TO_ACADEMIC_STATE[cls_idx],
        "explained_class_emotion": ID_TO_EMOTION[cls_idx],
        "frame_idx_visualized": safe_idx,
        "cam_face": cam_face,
        "cam_audio": cam_audio,
        "gate_map": gate_map,
        "panel_png_bytes": panel_png,
    }
