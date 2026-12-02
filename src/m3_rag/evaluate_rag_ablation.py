"""Chapter 4 Ablation & Benchmark Evaluator for Module 3 (Local Affective RAG).

Evaluates 4 local RAG configurations across the 120-item teacher evaluation
benchmark (`data/local_memory/1_raw_episodes/qa_benchmark.jsonl`):
  - V1: `V1_Pure_Dense_Naive`     (Pure FAISS Top-8 over raw chunks, no entity filter)
  - V2: `V2_Filtered_Naive_Top8`  (Student-filtered FAISS Top-8 over raw chunks)
  - V3: `V3_Visual_Only_GSW`      (GSW from `cvt_face_only`, MS-CAM audio signal removed)
  - V4: `V4_Full_Affective_GSW`   (Proposed: M1 CvT+MS-CAM + M2 GSW + M3 Local RAG)

Supports incremental checkpointing (`--resume`), single/subset testing (`--limit`),
and lightweight offline unit validation (`--smoke-test`).

Usage:
    # Full 4-variant ablation over 120 questions (requires Ollama + BGE/FAISS):
    python -m src.m3_rag.evaluate_rag_ablation --resume

    # Lightweight smoke test (5 questions / 1 student in a temp directory):
    python -m src.m3_rag.evaluate_rag_ablation --smoke-test
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR
from src.m3_rag.generator import DEFAULT_LLM_MODEL, DEFAULT_OLLAMA_URL, PedagogicalRAGGenerator
from src.m3_rag.index_builder import DEFAULT_INDEX_DIR, DEFAULT_M1_RESULTS_DIR, build_all_local_indexes
from src.m3_rag.retriever import (
    ALL_VARIANTS,
    VARIANT_V1,
    VARIANT_V2,
    VARIANT_V3,
    VARIANT_V4,
    LocalAffectiveRAGRetriever,
)

DEFAULT_RAW_DIR: Path = LOCAL_MEMORY_DIR / "1_raw_episodes"
DEFAULT_GSW_DIR: Path = LOCAL_MEMORY_DIR / "2_gsw_workspaces"
DEFAULT_EXP_DIR: Path = EXPERIMENTS_DIR / "phase5_rag"

STATE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Calm_Receptive": ("calm_receptive", "calm receptive", "calm"),
    "Focused_Attentive": ("focused_attentive", "focused attentive", "focused"),
    "Engaged_Enthusiastic": ("engaged_enthusiastic", "engaged enthusiastic", "engaged", "enthusiastic"),
    "Anxious_Stressed": ("anxious_stressed", "anxious stressed", "anxious", "anxiety", "stressed"),
    "Frustrated_Agitated": ("frustrated_agitated", "frustrated agitated", "frustrated", "frustration", "agitated"),
    "Fatigued_Disengaged": ("fatigued_disengaged", "fatigued disengaged", "fatigued", "fatigue", "disengaged"),
    "Confused_Startled": ("confused_startled", "confused startled", "confused", "confusion", "startled"),
    "Bored_Averse": ("bored_averse", "bored averse", "bored", "boredom", "averse"),
}

SUBJECT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Mathematics": ("mathematics", "math"),
    "Science": ("science", "laboratory", "lab"),
    "English_Language": ("english_language", "english language", "english"),
    "History": ("history",),
}

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "before", "based", "by", "during", "for", "from",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "other", "should", "such",
    "than", "that", "the", "their", "this", "to", "with", "over", "when", "where", "which",
    "student", "pattern", "recommended", "pedagogical", "strategy", "strategies", "classroom",
    "teacher", "adjustments", "implement", "non-clinical",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("_", " ")).strip()


def _contains_subject(norm_text: str, subj: str) -> bool:
    return any(re.search(rf"\b{re.escape(alias.replace('_', ' '))}\b", norm_text) for alias in SUBJECT_ALIASES.get(subj, (subj.lower(),)))


def _contains_state(norm_text: str, state: str, allow_short: bool = True) -> bool:
    aliases = STATE_ALIASES.get(state, (state.lower().replace("_", " "),))
    targets = aliases if allow_short else aliases[:2]
    return any(re.search(rf"\b{re.escape(a)}\b", norm_text) for a in targets)


def _rouge_l_f1(hypothesis: str, reference: str) -> float:
    """Compute token-level ROUGE-L F1 via Longest Common Subsequence."""
    hyp_toks = re.findall(r"\w+", _normalize_text(hypothesis))
    ref_toks = re.findall(r"\w+", _normalize_text(reference))
    if not hyp_toks or not ref_toks:
        return 0.0
    m, n = len(ref_toks), len(hyp_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if ref_toks[i - 1] == hyp_toks[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    prec = lcs / n
    rec = lcs / m
    if prec + rec == 0:
        return 0.0
    return round(2.0 * prec * rec / (prec + rec), 4)


def compute_structured_key_fact_score(qa_row: dict, answer_text: str) -> float:
    """Evaluate structured atomic ground-truth facts per teacher query type in [0.0, 1.0]."""
    norm = _normalize_text(answer_text)
    qtype = qa_row["query_type"]
    facts: List[str] = qa_row["ground_truth_facts"]
    target_subj = qa_row.get("target_subject", "All_Subjects")

    neg_cues = (
        "no recurring", "not exhibit", "does not exhibit", "did not exhibit",
        "does not show", "did not show", "not observed", "not detected",
        "no negative", "without recurring", "without emotion masking",
        "no significant", "no clear evidence", "no evidence of",
        "no signs of", "no emotion masking", "no masking",
        "0 emotion masking", "zero emotion masking",
        "not show recurring", "did not experience",
        "remained constructive", "remained consistently constructive", "stable constructive",
    )
    has_neg_stance = any(cue in norm for cue in neg_cues)

    if qtype == "Longitudinal_Student_Trajectory":
        target_state = facts[2].split(":", 1)[1].strip() if len(facts) > 2 and ":" in facts[2] else ""
        if target_subj == "All_Subjects":
            c1 = float(any(w in norm for w in ("constructive", "calm", "focused", "engaged", "stable")))
            c2 = float(has_neg_stance or "baseline" in norm)
            return round((c1 + c2) / 2.0, 4)

        # Trigger student: check trigger subject(s), target affective state, and temporal/activity evidence
        subj_candidates = [target_subj]
        if "history" in _normalize_text(facts[1]):
            subj_candidates.append("History")
        c1 = float(any(_contains_subject(norm, s) for s in subj_candidates))
        c2 = float(bool(target_state) and _contains_state(norm, target_state))
        c3 = float(bool(re.search(r"\bweek\s*[2-8]\b", norm)) or any(w in norm for w in ("quiz", "lab", "oral", "lecture", "drill", "masking", "recover")))
        return round((c1 + c2 + c3) / 3.0, 4)

    if qtype == "Emotion_Masking_Detection":
        uses_masking = "true" in facts[0].lower()
        if not uses_masking:
            # Non-masking control/student: reward saying no recurring masking; penalize false masking claim
            if has_neg_stance:
                return 1.0
            if re.search(r"\b(yes|exhibits? emotion masking|detected emotion masking)\b", norm):
                return 0.0
            return 0.5

        # Masking trigger student: parse primary subject & target state from facts[2]
        m_state = re.search(r"target state\s+([A-Za-z_]+)", facts[2])
        target_state = m_state.group(1) if m_state else ""
        # Require positive masking detection (explicit denial or missing masking cue scores 0.0)
        vocal_contrast = "vocal" in norm and any(
            w in norm for w in ("composed", "calm", "tense", "stressed", "agitated", "hesitation")
        )
        pos_mask = (
            ("emotion masking" in norm or "masking" in norm or "audio gate" in norm or vocal_contrast)
            and not re.match(r"^\s*no\b", norm)
            and not has_neg_stance
        )
        if not pos_mask:
            return 0.0
        c_subj = 0.25 if (target_subj != "All_Subjects" and _contains_subject(norm, target_subj)) else 0.0
        c_state = 0.25 if (target_state and _contains_state(norm, target_state)) else 0.0
        return round(0.5 + c_subj + c_state, 4)

    if qtype == "Cross_Subject_Comparison":
        # Split into clean subject-scoped clauses so neither forward nor backward phrasing
        # ("Subject=State" or "State in Subject and Subject") bleeds across subjects.
        subj_pat = r"(?:mathematics|math|science|english language|english|history)"
        state_pat = (
            r"(?:calm receptive|focused attentive|engaged enthusiastic|anxious stressed|"
            r"frustrated agitated|fatigued disengaged|confused startled|bored averse|"
            r"calm|focused|engaged|enthusiastic|anxious|anxiety|stressed|"
            r"frustrated|frustration|agitated|fatigued|fatigue|disengaged|"
            r"confused|confusion|startled|bored|boredom|averse)"
        )
        clause_split_re = re.compile(
            rf"(?:[;\n]+|\.(?:\s+|$)|"
            rf",?\s*\b(?:while|whereas)\b\s*|"
            rf",\s*(?:and\s+)?(?={subj_pat}\s*(?:=|:|\b(?:is|was|were|remained|maintained|showed|exhibited|displayed|had|predominant)\b))|"
            rf",\s*(?:and\s+)?(?=\b(?:in|during|for)\s+{subj_pat}\b)|"
            rf",\s*(?:and\s+)?(?={state_pat}\s+(?:[a-z]+\s+){{0,2}}(?:in|during|for)\s+{subj_pat}\b))"
        )
        clauses = [c.strip() for c in clause_split_re.split(norm) if c.strip()]
        matched_subjs = 0
        for fact in facts:
            if "predominant state:" not in fact.lower():
                continue
            subj_part, state_part = fact.split("predominant state:", 1)
            subj = subj_part.strip()
            gt_state = state_part.strip()
            if any(_contains_subject(cl, subj) and _contains_state(cl, gt_state, allow_short=True) for cl in clauses):
                matched_subjs += 1
        return round(matched_subjs / 4.0, 4)

    if qtype == "Temporal_Onset_Analysis":
        onset_fact = facts[1] if len(facts) > 1 else ""
        if "no negative onset" in onset_fact.lower():
            c1 = float(has_neg_stance or "constructive" in norm)
            c2 = float(any(w in norm for w in ("weeks 1", "week 1", "weeks 1-8", "across")))
            return round((c1 + c2) / 2.0, 4)

        m_onset = re.search(r"Onset week:\s*Week\s*(\d+)", onset_fact, re.IGNORECASE)
        onset_wk = m_onset.group(1) if m_onset else ""
        c_baseline = float(any(w in norm for w in ("week 1", "weeks 1", "baseline", "calm", "focused", "engaged", "constructive")))
        # Guard against echoing "Weeks 1 and 2" when onset_wk == "2"
        cleaned_for_onset = re.sub(r"\bweeks?\s*1\s*(?:and|-|to|through)\s*2\b", " ", norm)
        c_onset = float(
            bool(onset_wk)
            and bool(
                re.search(rf"(?:onset|start|starting|began|begin|shift|shifted|from)\D{{0,24}}\bweeks?\s*{onset_wk}\b", cleaned_for_onset)
                or re.search(rf"\bweek\s*{onset_wk}\b", cleaned_for_onset)
            )
        )
        subj_candidates = [target_subj]
        if "history" in _normalize_text(onset_fact):
            subj_candidates.append("History")
        c_subj = float(any(_contains_subject(norm, s) for s in subj_candidates))
        return round((c_baseline + c_onset + c_subj) / 3.0, 4)

    if qtype == "Pedagogical_Support_Recommendation":
        strat_text = facts[1].split(":", 1)[1] if len(facts) > 1 and ":" in facts[1] else facts[0]
        raw_words = re.findall(r"[a-z]+", _normalize_text(strat_text))
        content_words = list(dict.fromkeys(w for w in raw_words if len(w) >= 5 and w not in STOPWORDS))
        if not content_words:
            return 1.0
        hits = sum(1 for w in content_words if w[:5] in norm)
        # Expect matching at least 35% of domain strategy concept roots for full mark
        return round(min(1.0, hits / max(1.0, 0.40 * len(content_words))), 4)

    return 0.0


def _render_phase5_plots(summary_df: pd.DataFrame, by_qtype_df: pd.DataFrame, exp_dir: Path) -> None:
    """Render 3 publication-quality Chapter 4 RAG ablation plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [v for v in ALL_VARIANTS if v in summary_df["variant"].values]
    df_ord = summary_df.set_index("variant").loc[order].reset_index()

    short_labels = {
        VARIANT_V1: "V1: Pure Dense\nNaive (k=8)",
        VARIANT_V2: "V2: Student-Filtered\nNaive (k=8)",
        VARIANT_V3: "V3: Visual-Only GSW\n(No MS-CAM)",
        VARIANT_V4: "V4: Full Affective\nGSW-RAG (Ours)",
    }
    colors = {
        VARIANT_V1: "#9e9e9e",
        VARIANT_V2: "#f28e2b",
        VARIANT_V3: "#76b7b2",
        VARIANT_V4: "#1b7837",
    }

    # Plot 1: Overall Ablation Comparison Bar Chart
    metrics = [
        ("key_fact_match_pct", "Key-Fact Accuracy (%)"),
        ("semantic_similarity_pct", "BGE Semantic Sim (%)"),
        ("student_entity_precision_pct", "Entity Precision (%)"),
        ("citation_grounding_pct", "Citation Grounding (%)"),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for i, var in enumerate(order):
        row = df_ord[df_ord["variant"] == var].iloc[0]
        vals = [float(row[m[0]]) for m in metrics]
        offset = (i - (len(order) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, color=colors[var], label=short_labels[var].replace("\n", " "))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_title(
        "Phase 5 RAG Ablation Across 120 Teacher Queries (Qwen2.5-3B + BAAI/bge-small-en-v1.5)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(exp_dir / "rag_ablation_overall_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Breakdown by 5 Teacher Query Categories
    qtypes = [
        "Longitudinal_Student_Trajectory",
        "Emotion_Masking_Detection",
        "Cross_Subject_Comparison",
        "Temporal_Onset_Analysis",
        "Pedagogical_Support_Recommendation",
    ]
    qshort = {
        "Longitudinal_Student_Trajectory": "Longitudinal\nTrajectory",
        "Emotion_Masking_Detection": "Emotion-Masking\nDetection",
        "Cross_Subject_Comparison": "Cross-Subject\nComparison",
        "Temporal_Onset_Analysis": "Temporal Onset\nAnalysis",
        "Pedagogical_Support_Recommendation": "Pedagogical\nRecommendation",
    }
    x2 = np.arange(len(qtypes))
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    for i, var in enumerate(order):
        sub = by_qtype_df[by_qtype_df["variant"] == var].set_index("query_type")
        vals = [float(sub.loc[q, "key_fact_match_pct"]) if q in sub.index else 0.0 for q in qtypes]
        offset = (i - (len(order) - 1) / 2.0) * w
        bars = ax.bar(x2 + offset, vals, width=w, color=colors[var], label=short_labels[var].replace("\n", " "))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x2)
    ax.set_xticklabels([qshort[q] for q in qtypes], fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Key-Fact Accuracy (%)", fontsize=10)
    ax.set_title(
        "Accuracy by Teacher Question Category: Impact of GSW Consolidation & M1 MS-CAM Masking Signal",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(exp_dir / "rag_ablation_by_query_type.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Pareto Trade-Off (Context Tokens vs. Key-Fact Accuracy)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for var in order:
        row = df_ord[df_ord["variant"] == var].iloc[0]
        tok = float(row["mean_context_tokens"])
        acc = float(row["key_fact_match_pct"])
        size = 320 if var == VARIANT_V4 else 220
        ax.scatter(tok, acc, s=size, color=colors[var], edgecolors="black", linewidth=1.3, zorder=4)
        dx = 18 if tok < 500 else -20
        ha = "left" if tok < 500 else "right"
        ax.annotate(
            f"{short_labels[var].replace(chr(10), ' ')}\n({tok:.0f} tok, {acc:.1f}%)",
            xy=(tok, acc),
            xytext=(dx, -6 if var != VARIANT_V1 else -18),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            fontweight="bold" if var == VARIANT_V4 else "normal",
        )

    ax.set_xlabel("Mean Retrieved Context Fed to Local LLM (Tokens / Query) [Lower = Better]", fontsize=10)
    ax.set_ylabel("Key-Fact Match Accuracy (%) [Higher = Better]", fontsize=10)
    ax.set_title(
        "Token Efficiency vs. Accuracy Trade-Off (Sweet Spot = Top-Left: Low Tokens, High Accuracy)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_xlim(0, max(1150.0, float(df_ord["mean_context_tokens"].max()) * 1.18))
    ax.set_ylim(0, 108)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(exp_dir / "rag_token_vs_accuracy_pareto.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_rag_ablation(
    raw_dir: Path = DEFAULT_RAW_DIR,
    gsw_dir: Path = DEFAULT_GSW_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    exp_dir: Path = DEFAULT_EXP_DIR,
    variants: Sequence[str] = ALL_VARIANTS,
    llm_backend: str = "ollama",
    model_name: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    limit: Optional[int] = None,
    resume: bool = True,
) -> dict:
    """Execute the full Phase 5 RAG ablation evaluation and save CSV/JSON/PNG outputs."""
    t0 = time.time()
    exp_dir.mkdir(parents=True, exist_ok=True)

    qa_path = raw_dir / "qa_benchmark.jsonl"
    if not qa_path.exists():
        raise FileNotFoundError(f"Missing Phase 3 QA benchmark: {qa_path}")
    qa_rows = [json.loads(l) for l in qa_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit is not None:
        qa_rows = qa_rows[:limit]

    scenarios_gt = json.loads((raw_dir / "student_scenarios_ground_truth.json").read_text(encoding="utf-8"))

    retriever = LocalAffectiveRAGRetriever(index_dir=index_dir, gsw_dir=gsw_dir, device="cpu")
    generator = PedagogicalRAGGenerator(
        llm_backend=llm_backend,
        model_name=model_name,
        ollama_url=ollama_url,
        check_connection=(llm_backend == "ollama"),
    )

    active_model = model_name if llm_backend == "ollama" else "mock_smoke"
    preds_path = exp_dir / "rag_ablation_predictions.jsonl"
    existing_records: Dict[Tuple[str, str], dict] = {}
    if resume and preds_path.exists():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("llm_model", active_model) == active_model:
                existing_records[(rec["variant"], rec["question_id"])] = rec
        if existing_records:
            print(f"[RESUME] Loaded {len(existing_records)} completed prediction rows ({active_model}) from {preds_path.name}")

    # Pre-encode reference answers once for symmetric semantic similarity
    ref_texts = [q["reference_answer"] for q in qa_rows]
    ref_vecs = retriever.embedder.encode_passages(ref_texts)
    ref_vec_map = {q["question_id"]: ref_vecs[i] for i, q in enumerate(qa_rows)}

    total_calls = len(variants) * len(qa_rows)
    completed_now = 0
    mode = "a" if (resume and preds_path.exists()) else "w"

    all_records: List[dict] = list(existing_records.values()) if (resume and preds_path.exists()) else []
    with open(preds_path, mode, encoding="utf-8") as f_out:
        for var in variants:
            for idx, q in enumerate(qa_rows, start=1):
                key = (var, q["question_id"])
                if key in existing_records:
                    continue

                ret = retriever.retrieve(q["teacher_question"], variant=var)
                gen = generator.generate(ret)

                ans_vec = retriever.embedder.encode_passages([gen.answer_text])[0]
                sem_sim = round(float(max(0.0, min(1.0, float(np.dot(ans_vec, ref_vec_map[q["question_id"]]))))), 4)
                rouge_l = _rouge_l_f1(gen.answer_text, q["reference_answer"])
                kf_score = compute_structured_key_fact_score(q, gen.answer_text)

                rel_eps = set(q.get("relevant_episode_ids", []))
                ret_eps = set(ret.retrieved_episode_ids)
                ev_rec = round(len(rel_eps & ret_eps) / max(1, len(rel_eps)), 4)

                gt_uses_masking = bool(scenarios_gt.get(q["target_student_id"], {}).get("uses_emotion_masking", False))

                record = {
                    "variant": var,
                    "llm_model": gen.model_name,
                    "question_id": q["question_id"],
                    "query_type": q["query_type"],
                    "target_student_id": q["target_student_id"],
                    "target_subject": q["target_subject"],
                    "gt_uses_emotion_masking": gt_uses_masking,
                    "retrieval_latency_ms": ret.latency_ms,
                    "generation_latency_ms": gen.generation_latency_ms,
                    "total_latency_ms": gen.total_latency_ms,
                    "context_tokens": ret.context_tokens,
                    "prompt_tokens_est": gen.prompt_tokens_est,
                    "ollama_prompt_tokens": gen.prompt_eval_count_ollama,
                    "ollama_eval_tokens": gen.eval_count_ollama,
                    "student_entity_precision": ret.student_entity_precision if ret.student_entity_precision is not None else 1.0,
                    "evidence_overlap_recall": ev_rec,
                    "key_fact_match_score": kf_score,
                    "semantic_answer_similarity": sem_sim,
                    "rouge_l_f1": rouge_l,
                    "citation_grounding_precision": gen.citation_grounding_precision,
                    "is_non_clinical_safe": gen.is_non_clinical_safe,
                    "answer_text": gen.answer_text,
                    "context_text": ret.context_text,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                f_out.flush()
                all_records.append(record)
                completed_now += 1

                if completed_now % 20 == 0 or idx == len(qa_rows):
                    print(
                        f"[{var}] {idx}/{len(qa_rows)} | tok={ret.context_tokens} | "
                        f"kf={kf_score:.2f} | sem={sem_sim:.2f} | lat={gen.generation_latency_ms:.0f}ms"
                    )

    # Filter to evaluated slice cleanly
    q_ids_eval = {q["question_id"] for q in qa_rows}
    eval_records = [
        r
        for r in all_records
        if r["variant"] in variants and r["question_id"] in q_ids_eval and r.get("llm_model", active_model) == active_model
    ]
    df = pd.DataFrame(eval_records)

    # Compute overall summary metrics per variant
    summary_rows: List[dict] = []
    for var in variants:
        sub = df[df["variant"] == var]
        cit_vals = sub["citation_grounding_precision"].dropna()
        mask_sub = sub[sub["gt_uses_emotion_masking"] == True]  # noqa: E712
        mask_q_sub = sub[(sub["gt_uses_emotion_masking"] == True) & (sub["query_type"] == "Emotion_Masking_Detection")]  # noqa: E712

        summary_rows.append(
            {
                "variant": var,
                "num_queries": int(len(sub)),
                "mean_context_tokens": round(float(sub["context_tokens"].mean()), 1),
                "mean_retrieval_ms": round(float(sub["retrieval_latency_ms"].mean()), 2),
                "mean_generation_ms": round(float(sub["generation_latency_ms"].mean()), 1),
                "student_entity_precision_pct": round(float(sub["student_entity_precision"].mean() * 100.0), 2),
                "key_fact_match_pct": round(float(sub["key_fact_match_score"].mean() * 100.0), 2),
                "semantic_similarity_pct": round(float(sub["semantic_answer_similarity"].mean() * 100.0), 2),
                "rouge_l_f1_pct": round(float(sub["rouge_l_f1"].mean() * 100.0), 2),
                "masking_student_key_fact_pct": round(float(mask_sub["key_fact_match_score"].mean() * 100.0), 2) if len(mask_sub) else 0.0,
                "masking_query_accuracy_pct": round(float(mask_q_sub["key_fact_match_score"].mean() * 100.0), 2) if len(mask_q_sub) else 0.0,
                "citation_grounding_pct": round(float(cit_vals.mean() * 100.0), 2) if len(cit_vals) else 100.0,
                "non_clinical_safety_pct": round(float(sub["is_non_clinical_safe"].mean() * 100.0), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    # Add token reduction vs V2 Filtered Naive Top-8
    v2_rows = summary_df[summary_df["variant"] == VARIANT_V2]
    v2_tok = float(v2_rows["mean_context_tokens"].iloc[0]) if len(v2_rows) else float(summary_df["mean_context_tokens"].max())
    summary_df["token_reduction_vs_v2_naive_pct"] = summary_df["mean_context_tokens"].apply(
        lambda t: round(100.0 * (1.0 - float(t) / max(1.0, v2_tok)), 2)
    )
    summary_csv_path = exp_dir / "rag_ablation_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    # Breakdown by query_type
    by_q_rows: List[dict] = []
    for (var, qtype), grp in df.groupby(["variant", "query_type"]):
        by_q_rows.append(
            {
                "variant": var,
                "query_type": qtype,
                "num_queries": int(len(grp)),
                "mean_context_tokens": round(float(grp["context_tokens"].mean()), 1),
                "key_fact_match_pct": round(float(grp["key_fact_match_score"].mean() * 100.0), 2),
                "semantic_similarity_pct": round(float(grp["semantic_answer_similarity"].mean() * 100.0), 2),
                "rouge_l_f1_pct": round(float(grp["rouge_l_f1"].mean() * 100.0), 2),
            }
        )
    by_qtype_df = pd.DataFrame(by_q_rows)
    by_qtype_csv_path = exp_dir / "rag_ablation_by_query_type.csv"
    by_qtype_df.to_csv(by_qtype_csv_path, index=False)

    _render_phase5_plots(summary_df, by_qtype_df, exp_dir)

    elapsed = round(time.time() - t0, 2)
    report = {
        "phase": "Phase 5 - Module 3: Local Affective-Episodic RAG Ablation",
        "llm_backend": llm_backend,
        "llm_model": model_name if llm_backend == "ollama" else "mock_smoke",
        "embed_model": retriever.manifest["embed_model_name"],
        "faiss_enabled": retriever.manifest["faiss_enabled"],
        "questions_per_variant": len(qa_rows),
        "total_evaluated_predictions": len(df),
        "elapsed_sec": elapsed,
        "summary_by_variant": summary_df.to_dict(orient="records"),
        "output_files": {
            "predictions_jsonl": str(preds_path),
            "summary_csv": str(summary_csv_path),
            "by_query_type_csv": str(by_qtype_csv_path),
        },
    }
    report_path = exp_dir / "rag_ablation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print("PHASE 5 - LOCAL AFFECTIVE-EPISODIC RAG ABLATION COMPLETED")
    print("=" * 78)
    print(summary_df[["variant", "mean_context_tokens", "token_reduction_vs_v2_naive_pct", "student_entity_precision_pct", "key_fact_match_pct", "semantic_similarity_pct", "non_clinical_safety_pct"]].to_string(index=False))
    print("-" * 78)
    print(f"Saved report & plots under: {exp_dir} (elapsed {elapsed:.2f}s, {total_calls} target pairs)")
    print("=" * 78)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Module 3 Local Affective-Episodic RAG ablation.")
    parser.add_argument("--variants", nargs="+", default=list(ALL_VARIANTS), choices=list(ALL_VARIANTS))
    parser.add_argument("--model", type=str, default=DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of QA items (e.g. 10 for quick check).")
    parser.add_argument("--resume", action="store_true", help="Resume from existing predictions JSONL.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run lightweight end-to-end 10-question ablation smoke test in temporary directory using offline mock LLM.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        from src.m3_rag.verify_phase5 import verify_phase5_outputs

        with tempfile.TemporaryDirectory(prefix="m3_eval_smoke_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            idx_dir = tmp_path / "3_local_rag_index"
            exp_dir = tmp_path / "phase5_rag"
            build_all_local_indexes(
                raw_dir=DEFAULT_RAW_DIR,
                gsw_dir=DEFAULT_GSW_DIR,
                m1_results_dir=DEFAULT_M1_RESULTS_DIR,
                out_dir=idx_dir,
                embedder_backend="tfidf_smoke",
                limit_students=4,
            )
            rep = run_rag_ablation(
                raw_dir=DEFAULT_RAW_DIR,
                gsw_dir=DEFAULT_GSW_DIR,
                index_dir=idx_dir,
                exp_dir=exp_dir,
                variants=ALL_VARIANTS,
                llm_backend="mock_smoke",
                limit=10,
                resume=False,
            )
            assert rep["total_evaluated_predictions"] == 40
            v_res = verify_phase5_outputs(
                index_dir=idx_dir,
                exp_dir=exp_dir,
                expected_questions=10,
                expected_students=4,
            )
            assert v_res["status"] == "PASSED_ALL_PHASE5_LOCAL_RAG_CHECKS"
            print("[SMOKE TEST PASSED] Full 4-variant RAG ablation, verifier, & plots verified cleanly in temporary directory.")
        return

    run_rag_ablation(
        variants=args.variants,
        llm_backend="ollama",
        model_name=args.model,
        ollama_url=args.ollama_url,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
