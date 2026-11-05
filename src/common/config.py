"""Centralized configuration, constants, label schemas, and fold definitions.

All modules strictly target regular classroom students (human-in-the-loop
pedagogical decision support) without any clinical or special-needs framing.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ==============================================================================
# 1. PROJECT PATHS
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Auto-detect raw RAVDESS directories
if (PROJECT_ROOT / "data" / "raw_ravdess" / "video_speech").exists():
    RAW_VIDEO_DIR: Path = PROJECT_ROOT / "data" / "raw_ravdess" / "video_speech"
    RAW_AUDIO_DIR: Path = PROJECT_ROOT / "data" / "raw_ravdess" / "audio_speech"
else:
    RAW_VIDEO_DIR = PROJECT_ROOT / "dataset"
    RAW_AUDIO_DIR = (
        PROJECT_ROOT / "dataset" / "Audio_Speech_Actors_01-24"
        if (PROJECT_ROOT / "dataset" / "Audio_Speech_Actors_01-24").exists()
        else PROJECT_ROOT / "dataset"
    )

PROCESSED_V1_DIR: Path = PROJECT_ROOT / "data" / "processed_dataset"
PROCESSED_V2_DIR: Path = PROJECT_ROOT / "data" / "processed_v2"
LOCAL_MEMORY_DIR: Path = PROJECT_ROOT / "data" / "local_memory"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
QC_DIR: Path = DOCS_DIR / "qc"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"

# ==============================================================================
# 2. REPRODUCIBILITY & GLOBAL SEED
# ==============================================================================
DEFAULT_SEED: int = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (if available)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ==============================================================================
# 3. MULTIMODAL FEATURE EXTRACTION PARAMETERS (M1: CvT + MS-CAM)
# ==============================================================================
IMG_SIZE: int = 224  # Standard input resolution for microsoft/cvt-13
N_FRAMES: int = 5  # Multi-frame sampling per video clip
FRAME_POSITIONS: Tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70)
FACE_PAD_RATIO: float = 0.12  # Bounding box padding around detected face

SAMPLE_RATE: int = 16000  # 16 kHz standard speech sample rate
AUDIO_DURATION: float = 3.0  # Fixed duration in seconds after silence trimming
TRIM_TOP_DB: int = 25  # Silence trimming threshold (dB below peak)
N_MELS: int = 128
N_FFT: int = 1024
HOP_LENGTH: int = 256
FMAX: float = 8000.0
N_MFCC: int = 40

# ==============================================================================
# 4. INTEGRATED LABEL SCHEMA (M1 -> M2 GSW -> M3 Local RAG -> M4 Dashboard)
# ==============================================================================
@dataclass(frozen=True)
class AffectLabelInfo:
    ravdess_code: str
    label_id: int
    emotion_raw: str
    academic_affect_state: str
    valence_group: str


LABEL_SCHEMA: Dict[str, Tuple[int, str, str, str]] = {
    "01": (0, "neutral", "Focused_Attentive", "Neutral_Constructive"),
    "02": (1, "calm", "Calm_Receptive", "Positive_Constructive"),
    "03": (2, "happy", "Engaged_Enthusiastic", "Positive_Constructive"),
    "04": (3, "sad", "Fatigued_Disengaged", "Negative_Needs_Support"),
    "05": (4, "angry", "Frustrated_Agitated", "Negative_Needs_Support"),
    "06": (5, "fearful", "Anxious_Stressed", "Negative_Needs_Support"),
    "07": (6, "disgust", "Bored_Averse", "Negative_Needs_Support"),
    "08": (7, "surprised", "Confused_Startled", "Neutral_Needs_Clarification"),
}

NUM_CLASSES: int = len(LABEL_SCHEMA)

ID_TO_EMOTION: Dict[int, str] = {v[0]: v[1] for v in LABEL_SCHEMA.values()}
ID_TO_ACADEMIC_STATE: Dict[int, str] = {v[0]: v[2] for v in LABEL_SCHEMA.values()}
ID_TO_VALENCE_GROUP: Dict[int, str] = {v[0]: v[3] for v in LABEL_SCHEMA.values()}
EMOTION_TO_ID: Dict[str, int] = {v[1]: v[0] for v in LABEL_SCHEMA.values()}

# ==============================================================================
# 5. SUBJECT-INDEPENDENT 6-FOLD CROSS-VALIDATION & LEGACY SPLIT
# ==============================================================================
NUM_FOLDS: int = 6

# Each fold contains 4 actors (2 male [odd], 2 female [even]):
# Fold 0: 1..4, Fold 1: 5..8, Fold 2: 9..12, Fold 3: 13..16, Fold 4: 17..20, Fold 5: 21..24
FOLD_TO_ACTORS: Dict[int, Tuple[int, ...]] = {
    fold_idx: tuple(range(4 * fold_idx + 1, 4 * fold_idx + 5))
    for fold_idx in range(NUM_FOLDS)
}


def get_actor_fold(actor_id: int) -> int:
    """Return the 0-indexed fold (0..5) for a given RAVDESS actor ID (1..24)."""
    if not (1 <= actor_id <= 24):
        raise ValueError(f"actor_id must be in 1..24, got {actor_id}")
    return (actor_id - 1) // 4


def get_fold_splits(test_fold: int) -> Tuple[List[int], int, int]:
    """Return (train_folds, val_fold, test_fold) for 6-fold subject-independent CV.

    For a given test_fold k in 0..5:
      - test_fold = k (4 actors, 240 samples)
      - val_fold  = (k + 1) % 6 (4 actors, 240 samples)
      - train_folds = remaining 4 folds (16 actors, 960 samples)
    """
    if not (0 <= test_fold < NUM_FOLDS):
        raise ValueError(f"test_fold must be in 0..{NUM_FOLDS - 1}, got {test_fold}")
    val_fold = (test_fold + 1) % NUM_FOLDS
    train_folds = [f for f in range(NUM_FOLDS) if f not in (test_fold, val_fold)]
    return train_folds, val_fold, test_fold


def get_legacy_split(actor_id: int) -> str:
    """Return legacy hold-out split ('train' 1-18, 'val' 19-20, 'test' 21-24)."""
    if actor_id <= 18:
        return "train"
    if actor_id <= 20:
        return "val"
    return "test"
