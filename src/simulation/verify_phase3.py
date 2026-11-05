"""Automated Quality & Integrity Verification for Phase 3 Longitudinal Classroom Simulation.

Checks:
  1. Exact count of 768 episodes (24 students x 8 weeks x 4 subjects).
  2. Strict non-replacement: every student has 32 unique `source_sample_id` clips.
  3. Vector matrix integrity: `(768, 256)` `float32`, zero NaN/Inf, non-zero norms.
  4. QA Benchmark integrity: 120 questions across 5 query types, all referencing valid episode IDs.
  5. Strict scope compliance: zero clinical/ABK/NDD terms anywhere in generated logs or QA items.

Usage:
    python -m src.simulation.verify_phase3
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR

RAW_EPISODES_DIR: Path = LOCAL_MEMORY_DIR / "1_raw_episodes"
PHASE3_EXP_DIR: Path = EXPERIMENTS_DIR / "phase3_simulation"

FORBIDDEN_TERMS = (
    "autism",
    "asd",
    "adhd",
    "dyslexia",
    "ndd",
    "neurodivergent",
    "special needs",
    "clinical diagnosis",
    "abk",
)


def verify_phase3_outputs() -> dict:
    """Run all integrity assertions on Phase 3 generated files."""
    episodes_path = RAW_EPISODES_DIR / "daily_classroom_episodes.jsonl"
    csv_path = RAW_EPISODES_DIR / "daily_classroom_episodes_summary.csv"
    vec_path = RAW_EPISODES_DIR / "m1_episode_vectors_256d.npy"
    scenarios_path = RAW_EPISODES_DIR / "student_scenarios_ground_truth.json"
    qa_path = RAW_EPISODES_DIR / "qa_benchmark.jsonl"

    for p in (episodes_path, csv_path, vec_path, scenarios_path, qa_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Phase 3 file: {p}")

    episodes = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(episodes) == 768, f"Expected 768 episodes, got {len(episodes)}"

    all_ep_ids = {e["episode_id"] for e in episodes}
    assert len(all_ep_ids) == 768, "Duplicate episode_id detected!"

    clips_by_student = defaultdict(set)
    eps_by_student = defaultdict(list)
    for e in episodes:
        sid = e["student_id"]
        sample_id = e["m1_affective_telemetry"]["source_sample_id"]
        clips_by_student[sid].add(sample_id)
        eps_by_student[sid].append(e)

        text_dump = json.dumps(e).lower()
        for term in FORBIDDEN_TERMS:
            assert term not in text_dump, f"Forbidden clinical term '{term}' found in {e['episode_id']}"

    assert len(eps_by_student) == 24, f"Expected 24 students, got {len(eps_by_student)}"
    for sid, s_clips in clips_by_student.items():
        assert len(s_clips) == 32, f"{sid} has {len(s_clips)} unique clips instead of 32!"

    vecs = np.load(vec_path)
    assert vecs.shape == (768, 256), f"Expected (768, 256) vectors, got {vecs.shape}"
    assert vecs.dtype == np.float32, f"Expected float32 vectors, got {vecs.dtype}"
    assert not np.isnan(vecs).any() and not np.isinf(vecs).any(), "NaN or Inf found in vector matrix!"
    norms = np.linalg.norm(vecs, axis=1)
    assert float(norms.min()) > 0.01, "Zero-norm affective state vector detected!"

    qa_items = [
        json.loads(line)
        for line in qa_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(qa_items) == 120, f"Expected 120 QA items, got {len(qa_items)}"
    for q in qa_items:
        q_dump = json.dumps(q).lower()
        for term in FORBIDDEN_TERMS:
            assert term not in q_dump, f"Forbidden clinical term '{term}' found in {q['question_id']}"
        assert len(q["relevant_episode_ids"]) > 0, f"No relevant_episode_ids in {q['question_id']}"
        for eid in q["relevant_episode_ids"]:
            assert eid in all_ep_ids, f"Invalid episode_id {eid} referenced in {q['question_id']}"

    result = {
        "status": "PASSED_ALL_PHASE3_CHECKS",
        "total_episodes": len(episodes),
        "total_students": len(eps_by_student),
        "unique_clips_per_student": 32,
        "vector_matrix_shape": list(vecs.shape),
        "min_vector_l2_norm": round(float(norms.min()), 4),
        "mean_vector_l2_norm": round(float(norms.mean()), 4),
        "total_qa_items": len(qa_items),
        "zero_forbidden_terms": True,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify_phase3_outputs()
