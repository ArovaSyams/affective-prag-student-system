"""Build Emotion-Masking Robustness Test Set (`data/processed_v2/metadata_masking_test.csv`).

Models the psychological display-rules / emotion-masking phenomenon in regular classroom
settings: a student maintains a composed facial expression (`neutral` or `calm`) while
vocal prosody reveals underlying academic distress or confusion (`fearful`, `angry`,
`sad`, `surprised`).

For scientific rigor, pairs are matched within the EXACT same actor, verbal statement
(`statement_id` 1 or 2), and repetition (`repetition` 1 or 2), ensuring lexical/lip-movement
consistency while isolating cross-modal affective discordance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import PROCESSED_V2_DIR

MASKED_VOCAL_EMOTIONS = ("fearful", "angry", "sad", "surprised")
COMPOSED_FACE_EMOTIONS = ("neutral", "calm")


def build_masking_test_set() -> pd.DataFrame:
    meta_path = PROCESSED_V2_DIR / "metadata_v2.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Dataset v2 metadata not found at {meta_path}. Run scripts/extract_ravdess_v2.py first."
        )

    df = pd.read_csv(meta_path)
    composed_faces = df[df["emotion_raw"].isin(COMPOSED_FACE_EMOTIONS)].copy()
    distress_vocals = df[df["emotion_raw"].isin(MASKED_VOCAL_EMOTIONS)].copy()

    pairs: List[dict] = []
    for _, audio_row in distress_vocals.iterrows():
        actor_id = int(audio_row["actor_id"])
        stmt_id = int(audio_row["statement_id"])
        rep_id = int(audio_row["repetition"])
        intensity = str(audio_row["intensity"])

        # Prefer 'neutral' face for normal intensity and 'calm' face (normal intensity) for strong
        preferred_emotion = "neutral" if intensity == "normal" else "calm"
        candidates = composed_faces[
            (composed_faces["actor_id"] == actor_id)
            & (composed_faces["statement_id"] == stmt_id)
            & (composed_faces["repetition"] == rep_id)
            & (composed_faces["emotion_raw"] == preferred_emotion)
        ]
        if candidates.empty:
            candidates = composed_faces[
                (composed_faces["actor_id"] == actor_id)
                & (composed_faces["statement_id"] == stmt_id)
            ]
        face_row = candidates.iloc[0]

        pairs.append(
            {
                "masking_id": f"mask_{audio_row['sample_id']}",
                "audio_sample_id": str(audio_row["sample_id"]),
                "face_sample_id": str(face_row["sample_id"]),
                "actor_id": actor_id,
                "gender": str(audio_row["gender"]),
                "fold": int(audio_row["fold"]),
                "split": str(audio_row["split"]),
                "statement_id": stmt_id,
                "repetition": rep_id,
                "vocal_intensity": intensity,
                "apparent_face_label_id": int(face_row["label_id"]),
                "apparent_face_emotion": str(face_row["emotion_raw"]),
                "apparent_academic_state": str(face_row["academic_affect_state"]),
                "true_label_id": int(audio_row["label_id"]),
                "true_vocal_emotion": str(audio_row["emotion_raw"]),
                "true_academic_state": str(audio_row["academic_affect_state"]),
                "true_valence_group": str(audio_row["valence_group"]),
                "face_npy_path": str(face_row["face_npy_path"]),
                "acoustic_npy_path": str(audio_row["acoustic_npy_path"]),
            }
        )

    mask_df = pd.DataFrame(pairs).sort_values("masking_id").reset_index(drop=True)
    out_csv = PROCESSED_V2_DIR / "metadata_masking_test.csv"
    mask_df.to_csv(out_csv, index=False)

    print(f"Saved {len(mask_df)} emotion-masking test pairs to: {out_csv}")
    print("Pairs per fold:", mask_df["fold"].value_counts().sort_index().to_dict())
    print("True vocal emotions:", mask_df["true_vocal_emotion"].value_counts().to_dict())
    return mask_df


if __name__ == "__main__":
    build_masking_test_set()
