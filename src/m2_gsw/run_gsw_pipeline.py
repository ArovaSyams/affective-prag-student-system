"""Phase 4 Pipeline Orchestrator: Module 2 (Generative Semantic Workspace - GSW).

Executes:
  1. Neocortical Operator (`src/m2_gsw/operator.py`) over the 768 daily classroom
     episodes from Phase 3 (`daily_classroom_episodes.jsonl`).
  2. Recursive Weekly Hippocampal Reconciler (`src/m2_gsw/reconciler.py`) across
     Weeks 1..8, building 24 persistent `StudentSemanticWorkspace` objects.
  3. Token-Efficiency & Pattern-Recovery Evaluation against held-out scenario
     ground truth (`student_scenarios_ground_truth.json`), generating Chapter 4
     tables and figures.

Usage:
    # Full local Phase 4 pipeline:
    python -m src.m2_gsw.run_gsw_pipeline

    # Optional: polish summaries using a local Ollama model (e.g. qwen2.5:3b):
    python -m src.m2_gsw.run_gsw_pipeline --ollama-model qwen2.5:3b

    # Lightweight smoke test (2 students in a temporary scratch directory):
    python -m src.m2_gsw.run_gsw_pipeline --smoke-test
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR
from src.m2_gsw.operator import NeocorticalOperator, SemanticEventNode
from src.m2_gsw.reconciler import HippocampalReconciler, StudentSemanticWorkspace

DEFAULT_RAW_DIR: Path = LOCAL_MEMORY_DIR / "1_raw_episodes"
DEFAULT_GSW_DIR: Path = LOCAL_MEMORY_DIR / "2_gsw_workspaces"
DEFAULT_EXP_DIR: Path = EXPERIMENTS_DIR / "phase4_gsw"


def _evaluate_against_heldout_scenarios(
    workspaces: Dict[str, StudentSemanticWorkspace],
    scenarios_gt: Dict[str, dict],
) -> Dict[str, object]:
    """Evaluate how accurately Hippocampal Reconciliation recovered longitudinal patterns from noisy M1 telemetry."""
    total_students = len(workspaces)
    subject_match_count = 0
    control_tn_count = 0
    control_total = 0
    trigger_student_total = 0
    trigger_detected_count = 0
    onset_errors: List[int] = []
    per_student_rows: List[dict] = []

    for sid, ws in sorted(workspaces.items()):
        gt = scenarios_gt[sid]
        gt_triggers: List[str] = list(gt.get("trigger_subjects", []))
        gt_onset: int = int(gt.get("onset_week", 0))
        gt_is_control = len(gt_triggers) == 0

        prim = ws.consolidated_recurring_patterns[0] if ws.consolidated_recurring_patterns else None
        detected_subjects = [p.subject for p in ws.consolidated_recurring_patterns]

        if gt_is_control:
            control_total += 1
            is_accurate = prim is None
            if is_accurate:
                control_tn_count += 1
                subject_match_count += 1
        else:
            trigger_student_total += 1
            if prim is not None:
                trigger_detected_count += 1
            is_accurate = any(s in gt_triggers for s in detected_subjects)
            if is_accurate:
                subject_match_count += 1
                matched_pat = next(p for p in ws.consolidated_recurring_patterns if p.subject in gt_triggers)
                onset_errors.append(abs(int(matched_pat.onset_week) - gt_onset))

        t_stats = ws.token_efficiency_stats
        per_student_rows.append(
            {
                "student_id": sid,
                "gender": ws.gender,
                "gt_archetype": gt["archetype_code"],
                "gt_trigger_subjects": ",".join(gt_triggers) if gt_triggers else "None_Control",
                "gt_onset_week": gt_onset,
                "gsw_primary_subject": prim.subject if prim else "None_Constructive",
                "gsw_dominant_state": prim.dominant_affect_state if prim else "Constructive_Baseline",
                "gsw_detected_onset_week": prim.onset_week if prim else 0,
                "gsw_masking_episodes": ws.total_emotion_masking_episodes,
                "gsw_filtered_noise_episodes": len(ws.filtered_transient_episode_ids),
                "pattern_match_gt": is_accurate,
                "raw_32_episodes_tokens": int(t_stats["raw_all_episodes_tokens"]),
                "raw_top8_chunks_tokens": round(float(t_stats["raw_top8_chunks_tokens"]), 1),
                "gsw_summary_tokens": int(t_stats["gsw_entity_summary_tokens"]),
                "token_reduction_vs_full_pct": t_stats["reduction_vs_full_history_pct"],
                "token_reduction_vs_top8_pct": t_stats["reduction_vs_top8_raw_rag_pct"],
            }
        )

    return {
        "overall_pattern_recovery_accuracy": round(subject_match_count / max(1, total_students), 4),
        "trigger_student_sensitivity": round(trigger_detected_count / max(1, trigger_student_total), 4),
        "control_student_specificity": round(control_tn_count / max(1, control_total), 4),
        "mean_onset_week_mae": round(float(np.mean(onset_errors)), 3) if onset_errors else 0.0,
        "per_student_rows": per_student_rows,
    }


def _render_phase4_plots(
    workspaces: Dict[str, StudentSemanticWorkspace],
    out_dir: Path,
) -> None:
    """Render Chapter 4 figures: (1) Per-student token reduction bar chart, (2) 8-week longitudinal context curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sids = sorted(workspaces.keys())
    raw_full = [workspaces[s].token_efficiency_stats["raw_all_episodes_tokens"] for s in sids]
    raw_top8 = [workspaces[s].token_efficiency_stats["raw_top8_chunks_tokens"] for s in sids]
    gsw_toks = [workspaces[s].token_efficiency_stats["gsw_entity_summary_tokens"] for s in sids]

    mean_red_full = float(
        np.mean([workspaces[s].token_efficiency_stats["reduction_vs_full_history_pct"] for s in sids])
    )
    mean_red_top8 = float(
        np.mean([workspaces[s].token_efficiency_stats["reduction_vs_top8_raw_rag_pct"] for s in sids])
    )

    # Figure 1: Token Comparison Across Students
    x = np.arange(len(sids))
    w = 0.28
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.bar(
        x - w,
        raw_full,
        width=w,
        color="#b0bec5",
        label="Full Raw Episodic Log (32 Daily Chunks)",
    )
    ax.bar(
        x,
        raw_top8,
        width=w,
        color="#f28e2b",
        label="Naive Chunk RAG Context (Top-8 Raw Chunks)",
    )
    ax.bar(
        x + w,
        gsw_toks,
        width=w,
        color="#2b5c8f",
        label="Proposed GSW Entity-Specific Summary",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("Student_", "S") for s in sids], fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Context Token Count (Tokens)", fontsize=10)
    ax.set_title(
        f"GSW Episodic Memory Context Token Efficiency Across Students\n"
        f"Mean Reduction: -{mean_red_full:.1f}% vs. Full Raw History | -{mean_red_top8:.1f}% vs. Top-8 Naive Chunk RAG (Paper Target >= 51%)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "gsw_token_reduction_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Weekly Cumulative Raw Tokens vs. Bounded GSW Workspace Tokens (Weeks 1..8)
    max_week = max(ws.last_reconciled_week for ws in workspaces.values())
    weeks = list(range(1, max_week + 1))
    mean_cum_raw = []
    mean_gsw_w = []
    for wk in weeks:
        r_vals = [
            snap.cumulative_raw_tokens
            for ws in workspaces.values()
            for snap in ws.weekly_token_trajectory
            if snap.week == wk
        ]
        g_vals = [
            snap.gsw_workspace_tokens
            for ws in workspaces.values()
            for snap in ws.weekly_token_trajectory
            if snap.week == wk
        ]
        mean_cum_raw.append(float(np.mean(r_vals)))
        mean_gsw_w.append(float(np.mean(g_vals)))

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.plot(
        weeks,
        mean_cum_raw,
        marker="o",
        linewidth=2.5,
        color="#d95f02",
        label="Unconsolidated Raw Daily Logs (Linear Context Growth)",
    )
    ax.plot(
        weeks,
        mean_gsw_w,
        marker="s",
        linewidth=2.5,
        color="#1b7837",
        label="GSW Reconciled Workspace Summary (Bounded Episodic Memory)",
    )
    ax.fill_between(weeks, mean_gsw_w, mean_cum_raw, color="#a6dba0", alpha=0.25, label="Saved Context Tokens")

    for wk, r_v, g_v in zip(weeks, mean_cum_raw, mean_gsw_w):
        ax.annotate(f"{int(r_v)}", (wk, r_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.annotate(f"{int(g_v)}", (wk, g_v), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#1b7837", fontweight="bold")

    ax.set_xticks(weeks)
    ax.set_xticklabels([f"Week {wk}" for wk in weeks], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean Tokens per Student", fontsize=10)
    ax.set_title(
        "Longitudinal Memory Scaling (Weeks 1-8): Raw Log Accumulation vs. GSW Hippocampal Consolidation",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "gsw_weekly_consolidation_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_gsw_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    gsw_out_dir: Path = DEFAULT_GSW_DIR,
    exp_out_dir: Path = DEFAULT_EXP_DIR,
    ollama_model: str | None = None,
    limit_students: int | None = None,
) -> Dict[str, object]:
    """Run the end-to-end Module 2 (GSW Operator + Reconciler) pipeline."""
    t0 = time.time()
    gsw_out_dir.mkdir(parents=True, exist_ok=True)
    exp_out_dir.mkdir(parents=True, exist_ok=True)

    episodes_path = raw_dir / "daily_classroom_episodes.jsonl"
    vectors_path = raw_dir / "m1_episode_vectors_256d.npy"
    scenarios_path = raw_dir / "student_scenarios_ground_truth.json"

    for p in (episodes_path, vectors_path, scenarios_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 3 input file: {p}")

    episodes = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    episode_vectors = np.load(vectors_path)
    scenarios_gt = json.loads(scenarios_path.read_text(encoding="utf-8"))

    if limit_students is not None:
        keep_sids = sorted(scenarios_gt.keys())[:limit_students]
        keep_set = set(keep_sids)
        episodes = [e for e in episodes if e["student_id"] in keep_set]
        scenarios_gt = {k: v for k, v in scenarios_gt.items() if k in keep_set}

    # 1. Neocortical Operator: extract structured SemanticEventNodes
    operator = NeocorticalOperator()
    all_nodes: List[SemanticEventNode] = operator.process_episode_stream(episodes)

    nodes_jsonl_path = gsw_out_dir / "operator_semantic_nodes.jsonl"
    with open(nodes_jsonl_path, "w", encoding="utf-8") as f:
        for node in all_nodes:
            f.write(json.dumps(node.to_dict(), ensure_ascii=False) + "\n")

    # Also export verbatim raw episode chunks for Phase 5 Naive Chunk RAG baseline comparison
    raw_chunks_path = gsw_out_dir / "naive_raw_episode_chunks.jsonl"
    with open(raw_chunks_path, "w", encoding="utf-8") as f:
        for node in all_nodes:
            f.write(
                json.dumps(
                    {
                        "chunk_id": f"RAW_{node.episode_id}",
                        "episode_id": node.episode_id,
                        "student_id": node.actor_entity,
                        "week": node.spatio_temporal_coords.week,
                        "subject": node.spatio_temporal_coords.subject_domain,
                        "activity_type": node.semantic_roles.activity_type,
                        "affective_state": node.semantic_roles.affective_state,
                        "emotion_masking_detected": node.semantic_roles.emotion_masking_detected,
                        "token_count": node.raw_chunk_tokens,
                        "text": node.raw_chunk_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 2. Hippocampal Reconciler: recursive weekly integration (Week 1 -> Week 8)
    reconciler = HippocampalReconciler()
    max_week = max(n.spatio_temporal_coords.week for n in all_nodes)
    for wk in range(1, max_week + 1):
        wk_nodes = [n for n in all_nodes if n.spatio_temporal_coords.week == wk]
        reconciler.reconcile_week(week=wk, week_nodes=wk_nodes, episode_vectors=episode_vectors)

    if ollama_model:
        print(f"[GSW] Polishing entity summaries via local Ollama model '{ollama_model}'...")
        n_pol = reconciler.polish_summaries_with_ollama(model_name=ollama_model)
        print(f"[GSW] Polished {n_pol} student workspaces via Ollama.")

    workspaces = reconciler.workspaces

    # 3. Save persistent workspaces, RAG memory documents, and 256-d student centroids
    ws_json_path = gsw_out_dir / "student_gsw_workspaces.json"
    ws_serializable = {sid: ws.to_dict() for sid, ws in sorted(workspaces.items())}
    with open(ws_json_path, "w", encoding="utf-8") as f:
        json.dump(ws_serializable, f, indent=2, ensure_ascii=False)

    rag_docs = reconciler.build_rag_memory_documents()
    rag_docs_path = gsw_out_dir / "gsw_entity_summaries.jsonl"
    with open(rag_docs_path, "w", encoding="utf-8") as f:
        for doc in rag_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    ordered_sids = sorted(workspaces.keys())
    centroid_mat = np.stack([reconciler.student_centroids[sid] for sid in ordered_sids], axis=0)
    centroids_path = gsw_out_dir / "gsw_student_centroids_256d.npy"
    np.save(centroids_path, centroid_mat)

    # 4. Evaluate token efficiency & pattern recovery and render plots
    eval_res = _evaluate_against_heldout_scenarios(workspaces, scenarios_gt)
    df_summary = pd.DataFrame(eval_res["per_student_rows"])
    summary_csv_path = exp_out_dir / "gsw_student_summary_table.csv"
    df_summary.to_csv(summary_csv_path, index=False)

    _render_phase4_plots(workspaces, exp_out_dir)

    mean_raw_full = float(df_summary["raw_32_episodes_tokens"].mean())
    mean_raw_top8 = float(df_summary["raw_top8_chunks_tokens"].mean())
    mean_gsw_tok = float(df_summary["gsw_summary_tokens"].mean())
    mean_red_full = float(df_summary["token_reduction_vs_full_pct"].mean())
    mean_red_top8 = float(df_summary["token_reduction_vs_top8_pct"].mean())
    total_noise_filtered = int(df_summary["gsw_filtered_noise_episodes"].sum())

    elapsed = round(time.time() - t0, 3)
    report = {
        "phase": "Phase 4 - Module 2: Generative Semantic Workspace (GSW) Episodic Memory",
        "elapsed_sec": elapsed,
        "total_students_reconciled": len(workspaces),
        "total_semantic_event_nodes": len(all_nodes),
        "total_gsw_rag_documents": len(rag_docs),
        "student_centroid_matrix_shape": list(centroid_mat.shape),
        "token_efficiency_metrics": {
            "mean_raw_32_episodes_tokens": round(mean_raw_full, 1),
            "mean_naive_top8_chunks_tokens": round(mean_raw_top8, 1),
            "mean_gsw_entity_summary_tokens": round(mean_gsw_tok, 1),
            "mean_reduction_vs_full_history_pct": round(mean_red_full, 2),
            "mean_reduction_vs_top8_rag_pct": round(mean_red_top8, 2),
            "exceeds_paper_51pct_benchmark": bool(mean_red_top8 >= 51.0),
        },
        "longitudinal_pattern_recovery_metrics": {
            "overall_pattern_recovery_accuracy": eval_res["overall_pattern_recovery_accuracy"],
            "trigger_student_sensitivity": eval_res["trigger_student_sensitivity"],
            "control_student_specificity": eval_res["control_student_specificity"],
            "mean_onset_week_mae": eval_res["mean_onset_week_mae"],
            "total_transient_fluctuations_filtered": total_noise_filtered,
        },
        "output_files": {
            "operator_nodes_jsonl": str(nodes_jsonl_path),
            "student_workspaces_json": str(ws_json_path),
            "gsw_entity_summaries_jsonl": str(rag_docs_path),
            "naive_raw_chunks_jsonl": str(raw_chunks_path),
            "student_centroids_npy": str(centroids_path),
            "student_summary_table_csv": str(summary_csv_path),
            "token_reduction_plot": str(exp_out_dir / "gsw_token_reduction_comparison.png"),
            "weekly_consolidation_plot": str(exp_out_dir / "gsw_weekly_consolidation_curve.png"),
        },
    }

    report_path = exp_out_dir / "gsw_consolidation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 76)
    print("PHASE 4 - GSW EPISODIC MEMORY PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 76)
    print(f"Students Reconciled (Weeks 1..8)  : {report['total_students_reconciled']}")
    print(f"Neocortical Semantic Event Nodes  : {report['total_semantic_event_nodes']}")
    print(
        f"GSW Retrievable Memory Documents  : {report['total_gsw_rag_documents']} "
        f"({len(workspaces)} Entity + {len(workspaces) * 4} Subject Cards)"
    )
    print(f"Mean Tokens (Full 32 Raw Chunks)  : {mean_raw_full:.1f} tokens/student")
    print(f"Mean Tokens (Top-8 Raw RAG Chunks): {mean_raw_top8:.1f} tokens/student")
    print(f"Mean Tokens (GSW Entity Summary)  : {mean_gsw_tok:.1f} tokens/student")
    print(f"Token Reduction vs Full History   : -{mean_red_full:.2f}%")
    print(f"Token Reduction vs Top-8 Raw RAG  : -{mean_red_top8:.2f}% (Paper Claim >= 51%)")
    print(f"Pattern Recovery Accuracy (vs GT) : {eval_res['overall_pattern_recovery_accuracy'] * 100:.2f}%")
    print(f"Onset-Week Detection MAE          : {eval_res['mean_onset_week_mae']:.3f} weeks")
    print(f"Transient Noise Episodes Filtered : {total_noise_filtered}")
    print(f"Saved GSW Workspaces to           : {gsw_out_dir}")
    print(f"Saved Chapter 4 Report & Plots to : {exp_out_dir}")
    print("=" * 76)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 2 (GSW Episodic Memory) local pipeline.")
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Optional local Ollama model name (e.g. qwen2.5:3b) to polish entity summaries.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a lightweight 2-student smoke test inside a temporary directory without writing to production paths.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        from src.m2_gsw.verify_phase4 import verify_phase4_outputs

        with tempfile.TemporaryDirectory(prefix="gsw_smoke_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            res = run_gsw_pipeline(
                raw_dir=DEFAULT_RAW_DIR,
                gsw_out_dir=tmp_path / "2_gsw_workspaces",
                exp_out_dir=tmp_path / "phase4_gsw",
                ollama_model=None,
                limit_students=2,
            )
            assert res["total_students_reconciled"] == 2
            assert res["total_semantic_event_nodes"] == 64
            verify_phase4_outputs(
                gsw_dir=tmp_path / "2_gsw_workspaces",
                exp_dir=tmp_path / "phase4_gsw",
                expected_students=2,
            )
            print("[SMOKE TEST PASSED] 2-student GSW pipeline & verifier verified cleanly in temporary directory.")
        return

    run_gsw_pipeline(ollama_model=args.ollama_model)


if __name__ == "__main__":
    main()
