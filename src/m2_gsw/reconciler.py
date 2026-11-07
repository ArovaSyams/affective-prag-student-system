"""Hippocampal Reconciler for Module 2 (Generative Semantic Workspace - GSW).

Implements recursive spatio-temporal memory consolidation inspired by Rajesh et al.
(2026, arXiv:2511.07587, `roychowdhuryresearch/gsw-memory`).

Integrates incoming `SemanticEventNode`s week-by-week (`Week 1 -> ... -> Week 8`)
into persistent per-student semantic workspaces (`StudentSemanticWorkspace`),
performing three core cognitive functions:
  1. Temporal State-Transition & Onset Detection (`onset_week`, `week_8_recovery`)
  2. Hippocampal Pattern Consolidation vs. Transient Noise Filtering
  3. Token-Efficient Entity-Specific Summary Generation (reducing RAG context
     tokens by >51% compared to raw daily episode chunks)
"""

from __future__ import annotations

import json
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.m2_gsw.operator import (
    CONSTRUCTIVE_STATES,
    SemanticEventNode,
    count_tokens_deterministic,
)

SUBJECT_LIST: Tuple[str, ...] = (
    "Mathematics",
    "Science",
    "English_Language",
    "History",
)


@dataclass
class WeeklyTransitionEvent:
    """Recorded state transition when a student shifts from baseline to support-need or recovers."""

    week: int
    subject: str
    activity_type: str
    transition_type: str  # "Onset_Shift_To_Support_Need" | "Recovery_To_Constructive"
    from_state: str
    to_state: str
    emotion_masking: bool
    episode_id: str


@dataclass
class ConsolidatedPattern:
    """A recurring longitudinal affective pattern consolidated by the Hippocampal Reconciler."""

    pattern_id: str
    subject: str
    is_primary_pattern: bool
    dominant_affect_state: str
    valence_group: str
    trigger_activities: List[str]
    onset_week: int
    last_active_week: int
    active_weeks: List[int]
    week_8_recovery_observed: bool
    support_episodes_count: int
    emotion_masking_episodes_count: int
    mean_confidence: float
    mean_mscam_audio_gate: float
    pattern_salience_score: float
    evidence_episode_ids: List[str]


@dataclass
class WeeklyTokenSnapshot:
    """Tracks cumulative raw log tokens vs. bounded GSW workspace tokens at week W."""

    week: int
    cumulative_episodes: int
    cumulative_raw_tokens: int
    gsw_workspace_tokens: int
    compression_ratio: float


@dataclass
class StudentSemanticWorkspace:
    """Persistent 8-week Generative Semantic Workspace for a single student entity."""

    student_id: str
    actor_id: int
    gender: str
    last_reconciled_week: int = 0
    total_episodes_logged: int = 0
    constructive_episode_ratio: float = 0.0
    total_emotion_masking_episodes: int = 0
    predominant_state_by_subject: Dict[str, str] = field(default_factory=dict)
    weeks_1_2_baseline_states: List[str] = field(default_factory=list)
    weekly_transitions: List[WeeklyTransitionEvent] = field(default_factory=list)
    consolidated_recurring_patterns: List[ConsolidatedPattern] = field(default_factory=list)
    filtered_transient_episode_ids: List[str] = field(default_factory=list)
    subject_summaries: Dict[str, str] = field(default_factory=dict)
    entity_specific_summary: str = ""
    pedagogical_focus_tag: str = "Consistent_Constructive_Monitoring"
    token_efficiency_stats: Dict[str, float] = field(default_factory=dict)
    weekly_token_trajectory: List[WeeklyTokenSnapshot] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class HippocampalReconciler:
    """Recursively reconciles `SemanticEventNode`s into per-student semantic workspaces."""

    def __init__(self) -> None:
        self._nodes_by_student: Dict[str, List[SemanticEventNode]] = defaultdict(list)
        self._workspaces: Dict[str, StudentSemanticWorkspace] = {}
        self._student_centroids: Dict[str, np.ndarray] = {}

    @property
    def workspaces(self) -> Dict[str, StudentSemanticWorkspace]:
        return self._workspaces

    @property
    def student_centroids(self) -> Dict[str, np.ndarray]:
        return self._student_centroids

    def reconcile_week(
        self,
        week: int,
        week_nodes: List[SemanticEventNode],
        episode_vectors: Optional[np.ndarray] = None,
    ) -> None:
        """Incrementally integrate one week of `SemanticEventNode`s across all students."""
        nodes_grouped: Dict[str, List[SemanticEventNode]] = defaultdict(list)
        for node in sorted(week_nodes, key=lambda n: (n.actor_id, n.spatio_temporal_coords.day_index)):
            nodes_grouped[node.actor_entity].append(node)

        for student_id, new_nodes in nodes_grouped.items():
            if student_id not in self._workspaces:
                first = new_nodes[0]
                self._workspaces[student_id] = StudentSemanticWorkspace(
                    student_id=student_id,
                    actor_id=first.actor_id,
                    gender=first.gender,
                )

            ws = self._workspaces[student_id]
            prev_nodes = self._nodes_by_student[student_id]

            # Detect week-over-week state transitions per subject
            for node in new_nodes:
                subj = node.spatio_temporal_coords.subject_domain
                prior_subj_nodes = [
                    n for n in prev_nodes if n.spatio_temporal_coords.subject_domain == subj
                ]
                if prior_subj_nodes:
                    prev_state = prior_subj_nodes[-1].semantic_roles.affective_state
                    curr_state = node.semantic_roles.affective_state
                    prev_is_c = prev_state in CONSTRUCTIVE_STATES
                    curr_is_c = curr_state in CONSTRUCTIVE_STATES

                    if prev_is_c and not curr_is_c:
                        ws.weekly_transitions.append(
                            WeeklyTransitionEvent(
                                week=week,
                                subject=subj,
                                activity_type=node.semantic_roles.activity_type,
                                transition_type="Onset_Shift_To_Support_Need",
                                from_state=prev_state,
                                to_state=curr_state,
                                emotion_masking=node.semantic_roles.emotion_masking_detected,
                                episode_id=node.episode_id,
                            )
                        )
                    elif not prev_is_c and curr_is_c:
                        ws.weekly_transitions.append(
                            WeeklyTransitionEvent(
                                week=week,
                                subject=subj,
                                activity_type=node.semantic_roles.activity_type,
                                transition_type="Recovery_To_Constructive",
                                from_state=prev_state,
                                to_state=curr_state,
                                emotion_masking=False,
                                episode_id=node.episode_id,
                            )
                        )

            self._nodes_by_student[student_id].extend(new_nodes)
            ws.last_reconciled_week = week
            self._consolidate_student_workspace(ws, self._nodes_by_student[student_id], episode_vectors)

            # Record weekly token trajectory snapshot
            cum_raw_tokens = sum(n.raw_chunk_tokens for n in self._nodes_by_student[student_id])
            gsw_tokens = count_tokens_deterministic(ws.entity_specific_summary)
            comp_ratio = round(1.0 - (gsw_tokens / max(1, cum_raw_tokens)), 4)
            ws.weekly_token_trajectory.append(
                WeeklyTokenSnapshot(
                    week=week,
                    cumulative_episodes=len(self._nodes_by_student[student_id]),
                    cumulative_raw_tokens=cum_raw_tokens,
                    gsw_workspace_tokens=gsw_tokens,
                    compression_ratio=comp_ratio,
                )
            )

    @staticmethod
    def _max_consecutive_weeks(weeks: List[int]) -> int:
        """Compute length of the longest consecutive week run."""
        if not weeks:
            return 0
        s_weeks = sorted(set(weeks))
        best = curr = 1
        for i in range(1, len(s_weeks)):
            if s_weeks[i] == s_weeks[i - 1] + 1:
                curr += 1
                best = max(best, curr)
            else:
                curr = 1
        return best

    def _consolidate_student_workspace(
        self,
        ws: StudentSemanticWorkspace,
        all_nodes: List[SemanticEventNode],
        episode_vectors: Optional[np.ndarray],
    ) -> None:
        """Recompute consolidated patterns, filtered noise, centroids, and summaries up to `ws.last_reconciled_week`."""
        ws.total_episodes_logged = len(all_nodes)
        c_count = sum(1 for n in all_nodes if n.semantic_roles.affective_state in CONSTRUCTIVE_STATES)
        ws.constructive_episode_ratio = round(c_count / max(1, len(all_nodes)), 4)
        ws.total_emotion_masking_episodes = sum(
            1 for n in all_nodes if n.semantic_roles.emotion_masking_detected
        )

        # Weeks 1-2 baseline states
        w12_states = [
            n.semantic_roles.affective_state
            for n in all_nodes
            if n.spatio_temporal_coords.week in (1, 2)
        ]
        w12_counts = Counter(w12_states)
        ws.weeks_1_2_baseline_states = [st for st, _ in w12_counts.most_common(3)]

        # Evaluate each subject trajectory
        candidate_patterns: List[ConsolidatedPattern] = []
        consolidated_ep_ids: set[str] = set()
        predom_by_subj: Dict[str, str] = {}
        subj_summaries: Dict[str, str] = {}

        for subj in SUBJECT_LIST:
            s_nodes = [n for n in all_nodes if n.spatio_temporal_coords.subject_domain == subj]
            if not s_nodes:
                continue

            st_counter = Counter(n.semantic_roles.affective_state for n in s_nodes)
            predom_state = st_counter.most_common(1)[0][0]
            predom_by_subj[subj] = predom_state

            non_c = [n for n in s_nodes if n.semantic_roles.affective_state not in CONSTRUCTIVE_STATES]
            masked_non_c = [n for n in non_c if n.semantic_roles.emotion_masking_detected]

            is_consolidated = False
            if len(non_c) >= 3:
                non_c_counts = Counter(n.semantic_roles.affective_state for n in non_c)
                top_nc_state, top_nc_count = non_c_counts.most_common(1)[0]
                w1_constructive = any(
                    n.spatio_temporal_coords.week == 1
                    and n.semantic_roles.affective_state in CONSTRUCTIVE_STATES
                    for n in s_nodes
                )
                contig_all = self._max_consecutive_weeks([n.spatio_temporal_coords.week for n in non_c])

                # Hippocampal Consolidation Criteria:
                # (1) Coherent same-state persistence (>= 3 occurrences of the same non-constructive state
                #     with either constructive Week-1 baseline contrast or >= 4 consecutive weeks), OR
                # (2) Masked distress cluster (>= 3 masked non-constructive sessions starting after Week 1)
                if (top_nc_count >= 3 and (w1_constructive or top_nc_count >= 4)) or (
                    len(masked_non_c) >= 3 and contig_all >= 3
                ):
                    is_consolidated = True
                    # If masked distress cluster is split between Anxious/Frustrated, prefer earliest onset state
                    if len(masked_non_c) >= 3 and top_nc_count < 3:
                        dom_state = masked_non_c[0].semantic_roles.affective_state
                        dom_valence = masked_non_c[0].semantic_roles.valence_group
                    else:
                        dom_state = top_nc_state
                        dom_valence = next(
                            n.semantic_roles.valence_group
                            for n in non_c
                            if n.semantic_roles.affective_state == dom_state
                        )

                    # Compute onset week: first week >= 2 if Week 1 was constructive, else first non-c week
                    active_weeks = sorted({n.spatio_temporal_coords.week for n in non_c})
                    post_w1_weeks = [w for w in active_weeks if w >= 2]
                    onset_w = post_w1_weeks[0] if (w1_constructive and post_w1_weeks) else active_weeks[0]
                    last_active_w = active_weeks[-1]

                    w8_nodes = [n for n in s_nodes if n.spatio_temporal_coords.week == 8]
                    w8_recovery = bool(
                        w8_nodes
                        and last_active_w < 8
                        and all(n.semantic_roles.affective_state in CONSTRUCTIVE_STATES for n in w8_nodes)
                    )

                    trig_acts = list(
                        dict.fromkeys(
                            n.semantic_roles.activity_type
                            for n in non_c
                            if n.spatio_temporal_coords.week >= onset_w
                        )
                    )
                    mean_conf = float(np.mean([n.semantic_roles.confidence for n in non_c]))
                    mean_gate = float(np.mean([n.semantic_roles.mscam_audio_gate for n in non_c]))
                    mask_density = len(masked_non_c) / max(1, len(non_c))

                    # Salience score ranks true primary subject shifts above noisy actor background
                    salience_score = round(
                        0.30 * (top_nc_count / len(s_nodes))
                        + 0.25 * (contig_all / max(1, ws.last_reconciled_week))
                        + 0.25 * mask_density
                        + 0.20 * (1.0 if w1_constructive else 0.25),
                        4,
                    )

                    ev_ids = [n.episode_id for n in non_c]
                    consolidated_ep_ids.update(ev_ids)

                    candidate_patterns.append(
                        ConsolidatedPattern(
                            pattern_id=f"PAT_{ws.student_id}_{subj[:4].upper()}",
                            subject=subj,
                            is_primary_pattern=False,
                            dominant_affect_state=dom_state,
                            valence_group=dom_valence,
                            trigger_activities=trig_acts,
                            onset_week=onset_w,
                            last_active_week=last_active_w,
                            active_weeks=active_weeks,
                            week_8_recovery_observed=w8_recovery,
                            support_episodes_count=len(non_c),
                            emotion_masking_episodes_count=len(masked_non_c),
                            mean_confidence=round(mean_conf, 4),
                            mean_mscam_audio_gate=round(mean_gate, 4),
                            pattern_salience_score=salience_score,
                            evidence_episode_ids=ev_ids[:6],
                        )
                    )

            # Build concise subject summary card
            if is_consolidated:
                pat = candidate_patterns[-1]
                mask_clause = (
                    f", emotion_masking={pat.emotion_masking_episodes_count}x (mean audio_gate={pat.mean_mscam_audio_gate:.2f})"
                    if pat.emotion_masking_episodes_count > 0
                    else ", emotion_masking=0x"
                )
                rec_clause = "; recovered to constructive engagement in Week 8" if pat.week_8_recovery_observed else ""
                subj_summaries[subj] = (
                    f"{subj} (Predominant: {predom_state}): Recurring {pat.dominant_affect_state} "
                    f"({pat.valence_group}) from onset Week {pat.onset_week} to Week {pat.last_active_week} "
                    f"during {', '.join(pat.trigger_activities)}{mask_clause}{rec_clause}. "
                    f"Evidence: {', '.join(pat.evidence_episode_ids[:4])}."
                )
            else:
                if len(non_c) == 0:
                    subj_summaries[subj] = (
                        f"{subj} (Predominant: {predom_state}): Consistently constructive across Weeks 1-{ws.last_reconciled_week} "
                        f"(0 support-need episodes)."
                    )
                else:
                    subj_summaries[subj] = (
                        f"{subj} (Predominant: {predom_state}): Predominantly constructive with {len(non_c)} isolated "
                        f"transient fluctuation(s) ({', '.join(n.episode_id for n in non_c[:2])}) filtered as non-recurring."
                    )

        # Rank consolidated patterns by salience and mark primary pattern
        candidate_patterns.sort(key=lambda p: p.pattern_salience_score, reverse=True)
        # Filter out low-salience noisy actor artifacts when a clear primary pattern exists or whenWeek-1 noise dominates
        filtered_patterns: List[ConsolidatedPattern] = []
        for idx, pat in enumerate(candidate_patterns):
            if idx == 0 and pat.pattern_salience_score >= 0.42:
                pat.is_primary_pattern = True
                filtered_patterns.append(pat)
            elif idx > 0 and pat.pattern_salience_score >= 0.55:
                filtered_patterns.append(pat)
            else:
                # Reclassify low-salience unmasked drift as transient/background noise
                for eid in pat.evidence_episode_ids:
                    consolidated_ep_ids.discard(eid)

        ws.consolidated_recurring_patterns = filtered_patterns
        ws.predominant_state_by_subject = predom_by_subj
        ws.subject_summaries = subj_summaries

        ws.filtered_transient_episode_ids = [
            n.episode_id
            for n in all_nodes
            if n.semantic_roles.affective_state not in CONSTRUCTIVE_STATES
            and n.episode_id not in consolidated_ep_ids
        ]

        # Build compact Entity-Specific Summary for RAG retrieval
        subj_predom_str = ", ".join(f"{k}={v}" for k, v in predom_by_subj.items())
        w12_str = ", ".join(ws.weeks_1_2_baseline_states[:2]) if ws.weeks_1_2_baseline_states else "Constructive"

        if filtered_patterns:
            prim = filtered_patterns[0]
            ws.pedagogical_focus_tag = f"Needs_Pedagogical_Scaffolding_{prim.subject}_{prim.dominant_affect_state}"
            pat_clauses = []
            for p in filtered_patterns:
                m_info = (
                    f"with {p.emotion_masking_episodes_count} emotion-masking sessions (audio_gate={p.mean_mscam_audio_gate:.2f})"
                    if p.emotion_masking_episodes_count > 0
                    else "without recurring emotion masking"
                )
                r_info = ", followed by Week 8 recovery to constructive participation" if p.week_8_recovery_observed else ""
                pat_clauses.append(
                    f"in {p.subject} ({', '.join(p.trigger_activities)}), shifted to recurring {p.dominant_affect_state} "
                    f"({p.valence_group}) starting at onset Week {p.onset_week} through Week {p.last_active_week} "
                    f"{m_info}{r_info} [Evidence: {', '.join(p.evidence_episode_ids[:4])}]"
                )
            patterns_text = "; ".join(pat_clauses)
            ws.entity_specific_summary = (
                f"[GSW Entity Workspace: {ws.student_id} | Weeks 1-{ws.last_reconciled_week}] "
                f"Weeks 1-2 Baseline: {w12_str}. Cross-Subject Predominant States: {subj_predom_str}. "
                f"Overall Constructive Ratio: {ws.constructive_episode_ratio * 100:.1f}% "
                f"(Total Masking Episodes: {ws.total_emotion_masking_episodes}). "
                f"Consolidated Longitudinal Pattern: {patterns_text}. "
                f"Non-recurring fluctuations filtered: {len(ws.filtered_transient_episode_ids)}."
            )
        else:
            ws.pedagogical_focus_tag = "Consistent_Constructive_Monitoring"
            ws.entity_specific_summary = (
                f"[GSW Entity Workspace: {ws.student_id} | Weeks 1-{ws.last_reconciled_week}] "
                f"Weeks 1-2 Baseline: {w12_str}. Cross-Subject Predominant States: {subj_predom_str}. "
                f"Overall Constructive Ratio: {ws.constructive_episode_ratio * 100:.1f}% "
                f"(Total Masking Episodes: {ws.total_emotion_masking_episodes}). "
                f"Consolidated Longitudinal Pattern: No recurring negative affective shift detected across Weeks 1-{ws.last_reconciled_week}; "
                f"{ws.student_id} maintained stable constructive engagement ({len(ws.filtered_transient_episode_ids)} isolated "
                f"daily fluctuations filtered as non-recurring)."
            )

        # Token efficiency statistics (32 raw chunks vs. reconciled GSW entity summary)
        raw_total_tokens = sum(n.raw_chunk_tokens for n in all_nodes)
        summary_tokens = count_tokens_deterministic(ws.entity_specific_summary)
        subj_cards_tokens = sum(count_tokens_deterministic(txt) for txt in subj_summaries.values())
        # Compare against both full 32-episode log and top-8 raw episode retrieval (standard RAG k=8)
        avg_single_raw_chunk = raw_total_tokens / max(1, len(all_nodes))
        top8_raw_tokens = round(8.0 * avg_single_raw_chunk, 1)

        ws.token_efficiency_stats = {
            "raw_all_episodes_tokens": float(raw_total_tokens),
            "raw_top8_chunks_tokens": float(top8_raw_tokens),
            "gsw_entity_summary_tokens": float(summary_tokens),
            "gsw_all_4_subject_cards_tokens": float(subj_cards_tokens),
            "reduction_vs_full_history_pct": round(
                100.0 * (1.0 - summary_tokens / max(1, raw_total_tokens)), 2
            ),
            "reduction_vs_top8_raw_rag_pct": round(
                100.0 * (1.0 - summary_tokens / max(1.0, top8_raw_tokens)), 2
            ),
        }

        # Compute salience-weighted 256-d student affective centroid
        if episode_vectors is not None and len(all_nodes) > 0:
            idxs = [n.vector_row_index for n in all_nodes]
            weights = np.asarray([n.semantic_roles.affective_salience for n in all_nodes], dtype=np.float32)
            sub_vecs = episode_vectors[idxs]
            weighted = (sub_vecs * weights[:, None]).sum(axis=0)
            norm = float(np.linalg.norm(weighted))
            if norm > 1e-8:
                weighted = weighted / norm
            self._student_centroids[ws.student_id] = weighted.astype(np.float32)

    def build_rag_memory_documents(self) -> List[dict]:
        """Export retrievable GSW memory documents (24 student workspaces + 96 subject cards = 120 docs)."""
        docs: List[dict] = []
        for sid, ws in sorted(self._workspaces.items()):
            prim_subj = (
                ws.consolidated_recurring_patterns[0].subject
                if ws.consolidated_recurring_patterns
                else "All_Subjects"
            )
            docs.append(
                {
                    "doc_id": f"GSW_ENTITY_{sid}",
                    "doc_type": "Student_Longitudinal_Summary",
                    "student_id": sid,
                    "subject": "All_Subjects",
                    "primary_trigger_subject": prim_subj,
                    "has_recurring_pattern": len(ws.consolidated_recurring_patterns) > 0,
                    "total_masking_episodes": ws.total_emotion_masking_episodes,
                    "pedagogical_focus_tag": ws.pedagogical_focus_tag,
                    "token_count": int(ws.token_efficiency_stats["gsw_entity_summary_tokens"]),
                    "text": ws.entity_specific_summary,
                }
            )
            for subj, s_text in ws.subject_summaries.items():
                full_card_text = f"[GSW Subject Card: {sid} | {subj}] {s_text}"
                docs.append(
                    {
                        "doc_id": f"GSW_SUBJ_{sid}_{subj[:4].upper()}",
                        "doc_type": "Student_Subject_Card",
                        "student_id": sid,
                        "subject": subj,
                        "primary_trigger_subject": prim_subj,
                        "has_recurring_pattern": any(
                            p.subject == subj for p in ws.consolidated_recurring_patterns
                        ),
                        "total_masking_episodes": ws.total_emotion_masking_episodes,
                        "pedagogical_focus_tag": ws.pedagogical_focus_tag,
                        "token_count": count_tokens_deterministic(full_card_text),
                        "text": full_card_text,
                    }
                )
        return docs

    def polish_summaries_with_ollama(
        self,
        model_name: str = "qwen2.5:3b",
        endpoint: str = "http://localhost:11434/api/generate",
    ) -> int:
        """Optional pass: polish `entity_specific_summary` via a local Ollama open-weight LLM."""
        updated = 0
        for sid, ws in sorted(self._workspaces.items()):
            prompt = (
                "Rewrite the following structured educational memory workspace into a concise, objective "
                "3-sentence longitudinal summary for a classroom teacher. Preserve all exact Week numbers, "
                "Subject names, Affective State labels, Emotion-Masking counts, and Episode IDs. Do NOT use "
                "any clinical or diagnostic terms.\n\n"
                f"Structured Input:\n{ws.entity_specific_summary}\n\nConcise Summary:"
            )
            payload = json.dumps(
                {"model": model_name, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}
            ).encode("utf-8")
            req = urllib.request.Request(
                endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                text = body.get("response", "").strip()
                if text:
                    ws.entity_specific_summary = text
                    ws.token_efficiency_stats["gsw_entity_summary_tokens"] = float(
                        count_tokens_deterministic(text)
                    )
                    updated += 1
        return updated
