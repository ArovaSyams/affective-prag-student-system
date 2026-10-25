"""PyTorch Dataset and DataLoader utilities for M1 (CvT + MS-CAM) on Dataset v2.

Supports:
- 6-fold subject-independent cross-validation (`test_fold` in 0..5) and legacy hold-out.
- Multi-frame facial sampling:
    * Training mode (`is_train=True`): randomly selects 1 of the 5 frames per epoch +
      random horizontal flip -> `(3, 224, 224)` float32 tensor. Also provides a
      composed (`neutral`/`calm`) face tensor from the same training actor (`face_composed`)
      to train MS-CAM gating under cross-modal emotion masking without corrupting
      unimodal visual backbone supervision.
    * Evaluation mode (`is_train=False`): returns all 5 frames `(5, 3, 224, 224)` for
      multi-frame logit averaging (or center frame `(3, 224, 224)` if `multi_frame_eval=False`).
- Fold-specific per-channel acoustic standardization (`(x - mean) / std`) loaded from
  `acoustic_norm_stats.json` (computed strictly on training folds) + mild SpecAugment
  (frequency and time masking) during training.
- Inverse-frequency class weights calculation to handle RAVDESS `neutral` class half-size.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.config import (
    NUM_CLASSES,
    PROCESSED_V2_DIR,
    get_fold_splits,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# In-memory tensor cache (~1.5 GB total for all 1,440 samples) to eliminate repeated disk I/O
_GLOBAL_NPY_CACHE: Dict[str, np.ndarray] = {}


def _cache_key(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


def _load_cached_npy(path: Path) -> np.ndarray:
    key = _cache_key(path)
    arr = _GLOBAL_NPY_CACHE.get(key)
    if arr is None:
        arr = np.load(path)
        _GLOBAL_NPY_CACHE[key] = arr
    return arr


def preload_dataset_to_ram(data_root: Path, max_workers: int = 32) -> int:
    """Preload all 2,880 `.npy` tensors into `_GLOBAL_NPY_CACHE`.

    Uses a single sequential bundle read (`ram_cache_v2.pkl`) if available on `data_root`
    (avoiding FUSE small-file latency on cloud volumes), or falls back to multi-threaded
    loading via `ThreadPoolExecutor`.
    """
    data_root = Path(data_root)
    if len(_GLOBAL_NPY_CACHE) >= 2880:
        return len(_GLOBAL_NPY_CACHE)

    bundle_path = data_root / "ram_cache_v2.pkl"
    if bundle_path.exists():
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
        _GLOBAL_NPY_CACHE.update(bundle)
        return len(_GLOBAL_NPY_CACHE)

    meta_df = pd.read_csv(data_root / "metadata_v2.csv")
    paths: List[Path] = []
    for _, row in meta_df.iterrows():
        paths.append(data_root / str(row["face_npy_path"]))
        paths.append(data_root / str(row["acoustic_npy_path"]))

    def _read_one(p: Path) -> Tuple[str, np.ndarray]:
        return _cache_key(p), np.load(p)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (k, arr) in enumerate(pool.map(_read_one, paths), start=1):
            _GLOBAL_NPY_CACHE[k] = arr
            if idx % 400 == 0 or idx == len(paths):
                print(f"  [Preload] {idx}/{len(paths)} tensors loaded...", flush=True)

    return len(_GLOBAL_NPY_CACHE)


class RavdessMultimodalDatasetV2(Dataset):
    """Multimodal (Face + Acoustic) Dataset for RAVDESS v2."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path = PROCESSED_V2_DIR,
        acoustic_mean: Optional[Sequence[float]] = None,
        acoustic_std: Optional[Sequence[float]] = None,
        is_train: bool = False,
        multi_frame_eval: bool = True,
        is_masking_set: bool = False,
        spec_augment: bool = True,
    ) -> None:
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.is_train = is_train
        self.multi_frame_eval = multi_frame_eval
        self.is_masking_set = is_masking_set
        self.spec_augment = spec_augment

        if acoustic_mean is None or acoustic_std is None:
            stats_path = self.data_root / "acoustic_norm_stats.json"
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)["legacy_holdout"]
            acoustic_mean = stats["mean"]
            acoustic_std = stats["std"]

        self.acou_mean = np.asarray(acoustic_mean, dtype=np.float32).reshape(3, 1, 1)
        self.acou_std = np.asarray(acoustic_std, dtype=np.float32).reshape(3, 1, 1)

        # Index composed ('neutral'/'calm') face paths per actor strictly within this split
        self.actor_composed_faces: Dict[int, List[Path]] = {}
        if self.is_train and not self.is_masking_set and "emotion_raw" in self.df.columns:
            composed_df = self.df[self.df["emotion_raw"].isin(["neutral", "calm"])]
            for actor_id, grp in composed_df.groupby("actor_id"):
                self.actor_composed_faces[int(actor_id)] = [
                    self.data_root / str(p) for p in grp["face_npy_path"].tolist()
                ]

    def __len__(self) -> int:
        return len(self.df)

    def _normalize_face_chw(self, img_hwc_uint8: np.ndarray) -> np.ndarray:
        """Convert `(H, W, 3)` uint8 RGB to ImageNet-normalized `(3, H, W)` float32."""
        chw = img_hwc_uint8.astype(np.float32).transpose(2, 0, 1) / 255.0
        return (chw - IMAGENET_MEAN) / IMAGENET_STD

    @staticmethod
    def _apply_spec_augment(acou_norm: np.ndarray) -> np.ndarray:
        """Apply mild frequency and time masking on `(3, 224, 224)` normalized spectrogram."""
        out = acou_norm.copy()
        _, h, w = out.shape
        # Frequency mask (up to 24 bins)
        if np.random.rand() < 0.5:
            f_len = np.random.randint(8, 25)
            f0 = np.random.randint(0, h - f_len)
            out[:, f0 : f0 + f_len, :] = 0.0
        # Time mask (up to 28 frames)
        if np.random.rand() < 0.5:
            t_len = np.random.randint(8, 29)
            t0 = np.random.randint(0, w - t_len)
            out[:, :, t0 : t0 + t_len] = 0.0
        return out

    def _sample_random_frame_tensor(self, faces_arr: np.ndarray) -> torch.Tensor:
        f_idx = np.random.randint(0, faces_arr.shape[0])
        frame_rgb = faces_arr[f_idx]
        if np.random.rand() < 0.5:
            frame_rgb = np.ascontiguousarray(frame_rgb[:, ::-1, :])
        return torch.from_numpy(self._normalize_face_chw(frame_rgb))

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        actor_id = int(row["actor_id"])
        face_path = self.data_root / str(row["face_npy_path"])
        acou_path = self.data_root / str(row["acoustic_npy_path"])

        faces_arr = _load_cached_npy(face_path)  # (5, 224, 224, 3) uint8
        acou_arr = _load_cached_npy(acou_path).astype(np.float32)  # (3, 224, 224) float32
        acou_norm = (acou_arr - self.acou_mean) / self.acou_std

        if self.is_train:
            face_tensor = self._sample_random_frame_tensor(faces_arr)
            comp_paths = self.actor_composed_faces.get(actor_id)
            if comp_paths:
                comp_path = comp_paths[np.random.randint(0, len(comp_paths))]
                comp_arr = _load_cached_npy(comp_path)
                face_composed_tensor = self._sample_random_frame_tensor(comp_arr)
            else:
                face_composed_tensor = face_tensor.clone()

            if self.spec_augment:
                acou_norm = self._apply_spec_augment(acou_norm)
            acou_tensor = torch.from_numpy(acou_norm)
        else:
            if self.multi_frame_eval:
                norm_frames = np.stack(
                    [self._normalize_face_chw(faces_arr[i]) for i in range(faces_arr.shape[0])],
                    axis=0,
                )
                face_tensor = torch.from_numpy(norm_frames)
            else:
                mid_idx = faces_arr.shape[0] // 2
                face_tensor = torch.from_numpy(self._normalize_face_chw(faces_arr[mid_idx]))
            face_composed_tensor = face_tensor
            acou_tensor = torch.from_numpy(acou_norm)

        label_col = "true_label_id" if self.is_masking_set else "label_id"
        id_col = "masking_id" if self.is_masking_set else "sample_id"
        label = int(row[label_col])

        return {
            "sample_id": str(row[id_col]),
            "actor_id": actor_id,
            "fold": int(row["fold"]),
            "face": face_tensor,
            "face_composed": face_composed_tensor,
            "acoustic": acou_tensor,
            "label": torch.tensor(label, dtype=torch.long),
        }


def compute_class_weights(df_train: pd.DataFrame, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights `N / (K * count_k)`."""
    counts = df_train["label_id"].value_counts().reindex(range(num_classes), fill_value=1).values
    total = float(counts.sum())
    weights = total / (float(num_classes) * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


def create_fold_dataloaders(
    test_fold: int,
    data_root: Path = PROCESSED_V2_DIR,
    batch_size: int = 16,
    num_workers: int = 0,
    multi_frame_eval: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Create (train_loader, val_loader, test_loader, masking_loader, class_weights) for a CV fold."""
    data_root = Path(data_root)
    meta_df = pd.read_csv(data_root / "metadata_v2.csv")
    mask_df = pd.read_csv(data_root / "metadata_masking_test.csv")
    with open(data_root / "acoustic_norm_stats.json", "r", encoding="utf-8") as f:
        fold_stats = json.load(f)["folds"][str(test_fold)]

    train_folds, val_fold, _ = get_fold_splits(test_fold)
    df_train = meta_df[meta_df["fold"].isin(train_folds)].copy()
    df_val = meta_df[meta_df["fold"] == val_fold].copy()
    df_test = meta_df[meta_df["fold"] == test_fold].copy()
    df_mask_test = mask_df[mask_df["fold"] == test_fold].copy()

    acou_mean = fold_stats["mean"]
    acou_std = fold_stats["std"]

    train_ds = RavdessMultimodalDatasetV2(
        df_train, data_root, acou_mean, acou_std, is_train=True, multi_frame_eval=False
    )
    val_ds = RavdessMultimodalDatasetV2(
        df_val, data_root, acou_mean, acou_std, is_train=False, multi_frame_eval=multi_frame_eval
    )
    test_ds = RavdessMultimodalDatasetV2(
        df_test, data_root, acou_mean, acou_std, is_train=False, multi_frame_eval=multi_frame_eval
    )
    mask_ds = RavdessMultimodalDatasetV2(
        df_mask_test,
        data_root,
        acou_mean,
        acou_std,
        is_train=False,
        multi_frame_eval=multi_frame_eval,
        is_masking_set=True,
    )

    class_weights = compute_class_weights(df_train)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    mask_loader = DataLoader(
        mask_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, test_loader, mask_loader, class_weights
