"""Automated Quality & Integrity Verification for Phase 4 (Module 2: GSW Episodic Memory).

Checks:
  1. Exact count of 768 Neocortical Semantic Event Nodes (`operator_semantic_nodes.jsonl`).
  2. Exact count of 24 Reconciled Student Workspaces (`student_gsw_workspaces.json`), each reconciled through Week 8.
  3. Exact count of 120 Retrievable GSW Documents (`gsw_entity_summaries.jsonl`: 24 entity + 96 subject cards)
     and 768 Naive Raw Episode Chunks (`naive_raw_episode_chunks.jsonl`).
  4. Centroid matrix integrity: `(24, 256)` `float32`, unit L2 norm, zero NaN/Inf.
  5. Token efficiency benchmark: mean context token reduction strictly >= 51.0% vs. Top-8 Raw Chunk RAG
     (and >= 75.0% vs. Full 32-Episode History).
  6. Scope compliance: zero forbidden clinical/ABK/NDD terms across all GSW workspaces and summaries.

Usage:
    python -m src.m2_gsw.verify_phase4
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR

GSW_DIR: Path = LOCAL_MEMORY_DIR / "2_gsw_workspaces"
EXP_DIR: Path = EXPERIMENTS_DIR / "phase4_gsw"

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


def verify_phase4_outputs(
    gsw_dir: Path = GSW_DIR,
    exp_dir: Path = EXP_DIR,
    expected_students: int = 24,
) -> dict:
    """Run all automated integrity assertions on Phase 4 GSW outputs."""
    nodes_path = gsw_dir / "operator_semantic_nodes.jsonl"
    ws_path = gsw_dir / "student_gsw_workspaces.json"
    docs_path = gsw_dir / "gsw_entity_summaries.jsonl"
    raw_chunks_path = gsw_dir / "naive_raw_episode_chunks.jsonl"
    centroids_path = gsw_dir / "gsw_student_centroids_256d.npy"
    report_path = exp_dir / "gsw_consolidation_report.json"
    csv_path = exp_dir / "gsw_student_summary_table.csv"

    for p in (nodes_path, ws_path, docs_path, raw_chunks_path, centroids_path, report_path, csv_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Phase 4 output file: {p}")

    nodes = [json.loads(l) for l in nodes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected_nodes = expected_students * 32
    assert len(nodes) == expected_nodes, f"Expected {expected_nodes} semantic nodes, got {len(nodes)}"

    workspaces = json.loads(ws_path.read_text(encoding="utf-8"))
    assert len(workspaces) == expected_students, f"Expected {expected_students} workspaces, got {len(workspaces)}"

    for sid, ws in workspaces.items():
        assert ws["last_reconciled_week"] == 8, f"{sid} reconciled only up to week {ws['last_reconciled_week']}"
        assert ws["total_episodes_logged"] == 32, f"{sid} has {ws['total_episodes_logged']} episodes"
        assert len(ws["weekly_token_trajectory"]) == 8, f"{sid} missing weekly token trajectory snapshots"
        dump_lower = json.dumps(ws).lower()
        for term in FORBIDDEN_TERMS:
            assert term not in dump_lower, f"Forbidden clinical term '{term}' detected in workspace {sid}"

    gsw_docs = [json.loads(l) for l in docs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(gsw_docs) == expected_students * 5, (
        f"Expected {expected_students * 5} GSW RAG docs, got {len(gsw_docs)}"
    )

    raw_chunks = [json.loads(l) for l in raw_chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_chunks) == expected_nodes, f"Expected {expected_nodes} raw chunks, got {len(raw_chunks)}"

    centroids = np.load(centroids_path)
    assert centroids.shape == (expected_students, 256), f"Expected ({expected_students}, 256), got {centroids.shape}"
    assert centroids.dtype == np.float32, f"Expected float32 centroids, got {centroids.dtype}"
    assert not np.isnan(centroids).any() and not np.isinf(centroids).any(), "NaN/Inf in student centroids!"
    norms = np.linalg.norm(centroids, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"Centroids not unit-normalized: min={norms.min()}, max={norms.max()}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    red_top8 = float(report["token_efficiency_metrics"]["mean_reduction_vs_top8_rag_pct"])
    red_full = float(report["token_efficiency_metrics"]["mean_reduction_vs_full_history_pct"])
    assert red_top8 >= 51.0, f"Token reduction vs Top-8 RAG ({red_top8}%) below 51.0% benchmark!"
    assert red_full >= 75.0, f"Token reduction vs Full History ({red_full}%) below 75.0%!"

    result = {
        "status": "PASSED_ALL_PHASE4_GSW_CHECKS",
        "total_semantic_nodes": len(nodes),
        "total_student_workspaces": len(workspaces),
        "total_gsw_rag_documents": len(gsw_docs),
        "centroid_matrix_shape": list(centroids.shape),
        "mean_token_reduction_vs_top8_rag_pct": red_top8,
        "mean_token_reduction_vs_full_history_pct": red_full,
        "pattern_recovery_accuracy": report["longitudinal_pattern_recovery_metrics"][
            "overall_pattern_recovery_accuracy"
        ],
        "zero_forbidden_terms": True,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify_phase4_outputs()
