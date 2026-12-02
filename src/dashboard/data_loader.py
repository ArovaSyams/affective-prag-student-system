"""Canonical Read-Only Data Loaders & Triage Builders for Module 4 (Teacher Dashboard).

Reads 100% locally stored artifacts across:
  - `data/local_memory/1_raw_episodes/` (768 episodes, 256-d M1 vectors, 120 QA items, optional GT)
  - `data/local_memory/2_gsw_workspaces/` (24 GSW workspaces, 768 operator semantic nodes)
  - `data/processed_v2/` (`metadata_v2.csv`, `metadata_masking_test.csv`, `acoustic_norm_stats.json`)
  - `experiments/` (M1 6-fold CV ablation table, Phase 4 GSW report, Phase 5 RAG ablation tables)

Designed to execute identically under both live Streamlit sessions and headless CLI smoke tests
without requiring `streamlit` to be installed at module import time.
"""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR, PROCESSED_V2_DIR
from src.m2_gsw.operator import AFFECT_SEVERITY_WEIGHTS, CONSTRUCTIVE_STATES

RAW_EPISODES_DIR: Path = LOCAL_MEMORY_DIR / "1_raw_episodes"
GSW_WORKSPACES_DIR: Path = LOCAL_MEMORY_DIR / "2_gsw_workspaces"
RAG_INDEX_DIR: Path = LOCAL_MEMORY_DIR / "3_local_rag_index"


def load_canonical_episodes(raw_dir: Path = RAW_EPISODES_DIR) -> List[dict]:
    """Load all 768 canonical longitudinal classroom episodes."""
    path = Path(raw_dir) / "daily_classroom_episodes.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical episodes JSONL: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def index_episodes_by_id_and_student(
    episodes: List[dict],
) -> Tuple[Dict[str, dict], Dict[str, List[dict]]]:
    """Build fast lookup dictionaries keyed by `episode_id` and `student_id`."""
    by_id: Dict[str, dict] = {}
    by_student: Dict[str, List[dict]] = defaultdict(list)
    for ep in episodes:
        by_id[str(ep["episode_id"])] = ep
        by_student[str(ep["student_id"])].append(ep)
    for sid in by_student:
        by_student[sid].sort(
            key=lambda e: (
                int(e["lms_schedule_context"]["week"]),
                int(e["lms_schedule_context"]["day_index"]),
                str(e["episode_id"]),
            )
        )
    return by_id, dict(by_student)


def load_episode_vectors_256d(raw_dir: Path = RAW_EPISODES_DIR) -> np.ndarray:
    """Load the `(768, 256)` float32 M1 `affective_state_vector` matrix."""
    path = Path(raw_dir) / "m1_episode_vectors_256d.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing M1 256-d episode vectors matrix: {path}")
    return np.load(path).astype(np.float32)


def load_canonical_gsw_workspaces(gsw_dir: Path = GSW_WORKSPACES_DIR) -> Dict[str, dict]:
    """Load the 24 reconciled per-student Generative Semantic Workspaces."""
    path = Path(gsw_dir) / "student_gsw_workspaces.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical GSW workspaces JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_operator_nodes(gsw_dir: Path = GSW_WORKSPACES_DIR) -> List[dict]:
    """Load all 768 Neocortical Operator semantic event node records."""
    path = Path(gsw_dir) / "operator_semantic_nodes.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing operator semantic nodes JSONL: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_student_scenarios_gt(raw_dir: Path = RAW_EPISODES_DIR) -> Dict[str, dict]:
    """Load held-out thesis scenario profiles (hidden unless evaluation toggle is enabled)."""
    path = Path(raw_dir) / "student_scenarios_ground_truth.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_qa_benchmark(raw_dir: Path = RAW_EPISODES_DIR) -> List[dict]:
    """Load the 120-item teacher evaluation QA benchmark."""
    path = Path(raw_dir) / "qa_benchmark.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@lru_cache(maxsize=4)
def _load_processed_v2_catalog_cached(
    proc_dir_str: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    proc_dir = Path(proc_dir_str)
    meta_path = proc_dir / "metadata_v2.csv"
    mask_path = proc_dir / "metadata_masking_test.csv"
    stats_path = proc_dir / "acoustic_norm_stats.json"

    for p in (meta_path, mask_path, stats_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing Dataset v2 artifact: {p}")

    meta_df = pd.read_csv(meta_path)
    mask_df = pd.read_csv(mask_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return meta_df, mask_df, stats


def load_processed_v2_catalog(
    proc_dir: Path = PROCESSED_V2_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load Dataset v2 metadata, emotion-masking pair catalog, and fold normalization stats."""
    meta_df, mask_df, stats = _load_processed_v2_catalog_cached(str(Path(proc_dir).resolve()))
    return meta_df.copy(), mask_df.copy(), stats


def load_thesis_benchmark_reports(exp_dir: Path = EXPERIMENTS_DIR) -> Dict[str, Any]:
    """Load Chapter 4 empirical validation reports & tables across Phases 2, 4, and 5."""
    exp_dir = Path(exp_dir)
    m1_table_path = exp_dir / "m1_results" / "ablation_summary_table.csv"
    gsw_report_path = exp_dir / "phase4_gsw" / "gsw_consolidation_report.json"
    gsw_stu_path = exp_dir / "phase4_gsw" / "gsw_student_summary_table.csv"
    rag_sum_path = exp_dir / "phase5_rag" / "rag_ablation_summary.csv"
    rag_qt_path = exp_dir / "phase5_rag" / "rag_ablation_by_query_type.csv"
    rag_rep_path = exp_dir / "phase5_rag" / "rag_ablation_report.json"

    return {
        "m1_table": pd.read_csv(m1_table_path) if m1_table_path.exists() else pd.DataFrame(),
        "gsw_report": json.loads(gsw_report_path.read_text(encoding="utf-8"))
        if gsw_report_path.exists()
        else {},
        "gsw_student_table": pd.read_csv(gsw_stu_path) if gsw_stu_path.exists() else pd.DataFrame(),
        "rag_summary": pd.read_csv(rag_sum_path) if rag_sum_path.exists() else pd.DataFrame(),
        "rag_by_query_type": pd.read_csv(rag_qt_path) if rag_qt_path.exists() else pd.DataFrame(),
        "rag_report": json.loads(rag_rep_path.read_text(encoding="utf-8"))
        if rag_rep_path.exists()
        else {},
    }


def build_classroom_triage_dataframe(
    workspaces: Dict[str, dict],
    episodes: Optional[List[dict]] = None,
) -> pd.DataFrame:
    """Construct ranked pedagogical triage table across all active students."""
    ep_counts_by_student: Dict[str, int] = defaultdict(int)
    if episodes:
        for ep in episodes:
            ep_counts_by_student[str(ep["student_id"])] += 1

    rows: List[dict] = []
    for sid, ws in sorted(workspaces.items()):
        pats = ws.get("consolidated_recurring_patterns", [])
        has_pat = len(pats) > 0
        if has_pat:
            p0 = pats[0]
            prim_subj = str(p0.get("subject", "Unknown"))
            dom_state = str(p0.get("dominant_affect_state", "Support_Needed"))
            onset_w = int(p0.get("onset_week", 0))
            last_w = int(p0.get("last_active_week", 0))
            w8_rec = bool(p0.get("week_8_recovery_observed", False))
            salience = float(p0.get("pattern_salience_score", 0.0))
            mean_gate = float(p0.get("mean_mscam_audio_gate", 0.0))
        else:
            prim_subj = "None_Constructive"
            dom_state = "Constructive_Baseline"
            onset_w = 0
            last_w = 0
            w8_rec = False
            salience = 0.0
            mean_gate = 0.44

        t_stats = ws.get("token_efficiency_stats", {})
        c_ratio = float(ws.get("constructive_episode_ratio", 1.0)) * 100.0
        rows.append(
            {
                "student_id": sid,
                "actor_id": int(ws.get("actor_id", 0)),
                "gender": str(ws.get("gender", "")),
                "last_reconciled_week": int(ws.get("last_reconciled_week", 8)),
                "total_episodes_logged": int(
                    ep_counts_by_student.get(sid, ws.get("total_episodes_logged", 32))
                ),
                "constructive_ratio_pct": round(c_ratio, 1),
                "total_masking_episodes": int(ws.get("total_emotion_masking_episodes", 0)),
                "has_recurring_pattern": has_pat,
                "primary_subject": prim_subj,
                "dominant_affect_state": dom_state,
                "onset_week": onset_w,
                "last_active_week": last_w,
                "week_8_recovery": w8_rec,
                "pattern_salience_score": round(salience, 4),
                "mean_mscam_audio_gate": round(mean_gate, 3),
                "pedagogical_focus_tag": str(ws.get("pedagogical_focus_tag", "")),
                "gsw_summary_tokens": int(t_stats.get("gsw_entity_summary_tokens", 0)),
                "token_reduction_vs_top8_pct": float(t_stats.get("reduction_vs_top8_raw_rag_pct", 0.0)),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values(
        by=[
            "has_recurring_pattern",
            "pattern_salience_score",
            "total_masking_episodes",
            "constructive_ratio_pct",
            "student_id",
        ],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)
    df.insert(0, "triage_priority_rank", range(1, len(df) + 1))
    return df


def build_class_weekly_heatmap_matrices(
    episodes: List[dict],
    subject_filter: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build `(severity_df, hover_text_df, masking_flag_df)` indexed by Student ID x Week.

    When `subject_filter` is `None` or `'All_Subjects'`, computes max severity across subjects
    within each `(student, week)` cell so localized subject distress is never masked by average
    constructive sessions in other subjects.
    """
    students = sorted({str(e["student_id"]) for e in episodes})
    weeks = sorted({int(e["lms_schedule_context"]["week"]) for e in episodes})
    week_cols = [f"Week {w}" for w in weeks]

    grouped: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    use_subj = subject_filter if (subject_filter and subject_filter != "All_Subjects") else None
    for ep in episodes:
        subj = str(ep["lms_schedule_context"]["subject"])
        if use_subj and subj != use_subj:
            continue
        grouped[(str(ep["student_id"]), int(ep["lms_schedule_context"]["week"]))].append(ep)

    sev_mat = np.full((len(students), len(weeks)), np.nan, dtype=np.float32)
    mask_mat = np.zeros((len(students), len(weeks)), dtype=bool)
    hover_rows: List[List[str]] = []

    for r_idx, sid in enumerate(students):
        h_row: List[str] = []
        for c_idx, wk in enumerate(weeks):
            cell_eps = sorted(
                grouped.get((sid, wk), []),
                key=lambda x: int(x["lms_schedule_context"]["day_index"]),
            )
            if not cell_eps:
                h_row.append(f"<b>{sid} — Week {wk}</b><br>No session recorded")
                continue

            sevs = [
                AFFECT_SEVERITY_WEIGHTS.get(str(e["m1_affective_telemetry"]["pred_academic_state"]), 0.30)
                for e in cell_eps
            ]
            has_mask = any(bool(e["m1_affective_telemetry"]["emotion_masking_flag"]) for e in cell_eps)
            sev_mat[r_idx, c_idx] = float(max(sevs))
            mask_mat[r_idx, c_idx] = has_mask

            tip_lines = [f"<b>{sid} — Week {wk}</b>"]
            for e in cell_eps:
                lms = e["lms_schedule_context"]
                tel = e["m1_affective_telemetry"]
                m_badge = " [MASKING ALERT]" if tel["emotion_masking_flag"] else ""
                tip_lines.append(
                    f"• {lms['subject']} ({lms['activity_type']}): "
                    f"<b>{tel['pred_academic_state']}</b> "
                    f"(conf={float(tel['confidence']):.2f}, w_audio={float(tel['audio_att_weight']):.2f}){m_badge}"
                    f" [{e['episode_id']}]"
                )
            h_row.append("<br>".join(tip_lines))
        hover_rows.append(h_row)

    severity_df = pd.DataFrame(sev_mat, index=students, columns=week_cols)
    hover_df = pd.DataFrame(hover_rows, index=students, columns=week_cols)
    masking_df = pd.DataFrame(mask_mat, index=students, columns=week_cols)
    return severity_df, hover_df, masking_df


def summarize_student_episodes_df(
    student_episodes: List[dict],
) -> pd.DataFrame:
    """Format a student's episode list into a readable table for Tab 2 & Tab 3."""
    rows: List[dict] = []
    for ep in student_episodes:
        lms = ep["lms_schedule_context"]
        tel = ep["m1_affective_telemetry"]
        state = str(tel["pred_academic_state"])
        rows.append(
            {
                "episode_id": str(ep["episode_id"]),
                "week": int(lms["week"]),
                "day_of_week": str(lms["day_of_week"]),
                "date": str(lms["date"]),
                "subject": str(lms["subject"]),
                "activity_type": str(lms["activity_type"]),
                "topic": str(lms["topic"]),
                "pred_academic_state": state,
                "pred_valence_group": str(tel["pred_valence_group"]),
                "is_constructive": state in CONSTRUCTIVE_STATES,
                "severity_score": AFFECT_SEVERITY_WEIGHTS.get(state, 0.30),
                "confidence": round(float(tel["confidence"]), 4),
                "audio_att_weight": round(float(tel["audio_att_weight"]), 4),
                "emotion_masking_flag": bool(tel["emotion_masking_flag"]),
                "source_sample_id": str(tel["source_sample_id"]),
                "auto_telemetry_note": str(tel["auto_telemetry_note"]),
            }
        )
    return pd.DataFrame(rows)
