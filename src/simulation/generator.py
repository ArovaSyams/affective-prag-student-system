"""Phase 3 Longitudinal Classroom Episode & Episodic QA Benchmark Generator.

Combines:
  1. Authentic Out-of-Fold (OOF) predictions and 256-d Affective State Vectors
     from Module 1 (`experiments/m1_results/m1_oof_predictions_cvt_mscam_fusion.json`
     and `experiments/m1_results/oof_masking_cvt_mscam_fusion.csv`).
  2. The 8-week x 4-subject academic curriculum and 24 student scenario profiles
     (`src/simulation/scenarios.py`).

Outputs (100% local under `data/local_memory/1_raw_episodes/` and `experiments/phase3_simulation/`):
  - `daily_classroom_episodes.jsonl` (768 complete multimodal classroom episodes)
  - `daily_classroom_episodes_summary.csv` (flat CSV table for quick inspection)
  - `m1_episode_vectors_256d.npy` (`(768, 256)` float32 affective state vectors)
  - `student_scenarios_ground_truth.json` (ground-truth profiles + realized episode stats)
  - `qa_benchmark.jsonl` (120 teacher evaluation questions with ground-truth facts & episode IDs)
  - `phase3_simulation_report.json` + summary figures (`phase3_affect_distribution.png`,
    `phase3_student_trajectories_heatmap.png`)

Usage:
    python -m src.simulation.generator
"""

from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from src.common.config import (
    DEFAULT_SEED,
    EXPERIMENTS_DIR,
    LOCAL_MEMORY_DIR,
    set_global_seed,
)
from src.simulation.scenarios import (
    CurriculumSessionSpec,
    StudentScenarioProfile,
    build_8week_curriculum,
    build_student_scenarios,
    scenarios_to_serializable,
)

RAW_EPISODES_DIR: Path = LOCAL_MEMORY_DIR / "1_raw_episodes"
PHASE3_EXP_DIR: Path = EXPERIMENTS_DIR / "phase3_simulation"

CONSTRUCTIVE_STATES: Tuple[str, ...] = (
    "Calm_Receptive",
    "Focused_Attentive",
    "Engaged_Enthusiastic",
)


def _load_m1_oof_pools() -> Tuple[Dict[int, List[dict]], Dict[int, List[dict]]]:
    """Load Concordant (1,440) and Emotion-Masking (768) OOF predictions grouped by actor_id."""
    concordant_path = EXPERIMENTS_DIR / "m1_results" / "m1_oof_predictions_cvt_mscam_fusion.json"
    masking_path = EXPERIMENTS_DIR / "m1_results" / "oof_masking_cvt_mscam_fusion.csv"

    if not concordant_path.exists():
        raise FileNotFoundError(f"Missing M1 concordant OOF file: {concordant_path}")
    if not masking_path.exists():
        raise FileNotFoundError(f"Missing M1 masking OOF file: {masking_path}")

    with open(concordant_path, "r", encoding="utf-8") as f:
        concordant_list = json.load(f)

    concordant_by_actor: Dict[int, List[dict]] = defaultdict(list)
    for rec in concordant_list:
        rec_copy = dict(rec)
        rec_copy["is_masking_source"] = False
        concordant_by_actor[int(rec["actor_id"])].append(rec_copy)

    df_mask = pd.read_csv(masking_path)
    masking_by_actor: Dict[int, List[dict]] = defaultdict(list)
    for _, row in df_mask.iterrows():
        probs = ast.literal_eval(str(row["probs"])) if isinstance(row["probs"], str) else row["probs"]
        vec = (
            ast.literal_eval(str(row["affective_state_vector"]))
            if isinstance(row["affective_state_vector"], str)
            else row["affective_state_vector"]
        )
        masking_by_actor[int(row["actor_id"])].append(
            {
                "sample_id": str(row["sample_id"]),
                "actor_id": int(row["actor_id"]),
                "fold": int(row["fold"]),
                "true_label_id": int(row["true_label_id"]),
                "true_emotion": str(row["true_emotion"]),
                "true_academic_state": str(row["true_academic_state"]),
                "pred_label_id": int(row["pred_label_id"]),
                "pred_emotion": str(row["pred_emotion"]),
                "pred_academic_state": str(row["pred_academic_state"]),
                "pred_valence_group": str(row["pred_valence_group"]),
                "confidence": float(row["confidence"]),
                "audio_att_weight": float(row["audio_att_weight"]),
                "probs": [float(x) for x in probs],
                "affective_state_vector": [float(x) for x in vec],
                "is_masking_source": True,
            }
        )

    return concordant_by_actor, masking_by_actor


def _is_trigger_session(
    profile: StudentScenarioProfile,
    session: CurriculumSessionSpec,
) -> bool:
    """Determine if `session` falls within the student's recurring trigger pattern."""
    if profile.archetype_code == "F_CONSISTENT_CONSTRUCTIVE":
        return False
    if session.subject not in profile.trigger_subjects:
        return False
    if not (profile.onset_week <= session.week <= profile.end_week):
        return False
    if profile.archetype_code == "E_DRILL_BOREDOM_RECOVERY":
        # Archetype E triggers specifically on Worksheet_Drill / Afternoon_Lecture in Weeks 4..7
        return session.activity_type in profile.trigger_activities
    return True


def _select_m1_clip_for_session(
    profile: StudentScenarioProfile,
    session: CurriculumSessionSpec,
    is_trigger: bool,
    concordant_pool: List[dict],
    masking_pool: List[dict],
    used_ids: Set[str],
) -> Tuple[dict, str]:
    """Select a unique, unused M1 OOF clip for `(profile, session)` without replacement."""
    unused_concordant = [c for c in concordant_pool if c["sample_id"] not in used_ids]
    unused_masking = [c for c in masking_pool if c["sample_id"] not in used_ids]

    if is_trigger:
        target = profile.target_affect_state
        if profile.uses_emotion_masking:
            # Prefer masking clips matching target state (prioritize accurate M1 detection & high audio gate)
            candidates = [
                c
                for c in unused_masking
                if c["pred_academic_state"] == target or c["true_academic_state"] == target
            ]
            if not candidates:
                candidates = [
                    c
                    for c in unused_concordant
                    if c["pred_academic_state"] == target or c["true_academic_state"] == target
                ]
            if not candidates:
                candidates = unused_masking or unused_concordant
            candidates.sort(
                key=lambda c: (
                    int(c["pred_academic_state"] == target),
                    int(c["true_academic_state"] == target),
                    float(c["audio_att_weight"]),
                    float(c["confidence"]),
                ),
                reverse=True,
            )
        else:
            # Non-masking trigger: prefer concordant clips matching target state
            candidates = [
                c
                for c in unused_concordant
                if c["pred_academic_state"] == target or c["true_academic_state"] == target
            ]
            if not candidates:
                candidates = [
                    c
                    for c in unused_masking
                    if c["pred_academic_state"] == target or c["true_academic_state"] == target
                ]
            if not candidates:
                candidates = unused_concordant or unused_masking
            candidates.sort(
                key=lambda c: (
                    int(c["pred_academic_state"] == target),
                    int(c["true_academic_state"] == target),
                    float(c["confidence"]),
                ),
                reverse=True,
            )
        chosen = candidates[0]
        used_ids.add(chosen["sample_id"])
        return chosen, "Scenario_Recurring_Trigger"

    # Baseline session: prioritize clips predicted as constructive (Calm_Receptive, Focused_Attentive, Engaged_Enthusiastic)
    # Include low-gate calm-face clips from unused_masking where M1 predicted a constructive state
    low_gate_masking_constructive = [
        c
        for c in unused_masking
        if c["pred_academic_state"] in CONSTRUCTIVE_STATES and float(c["audio_att_weight"]) < 0.55
    ]
    combined_baseline_pool = unused_concordant + low_gate_masking_constructive

    constructive_candidates = [
        c for c in combined_baseline_pool if c["pred_academic_state"] in CONSTRUCTIVE_STATES
    ]
    if not constructive_candidates:
        constructive_candidates = [
            c for c in unused_concordant if c["true_academic_state"] in CONSTRUCTIVE_STATES
        ]
    if not constructive_candidates:
        # Fallback to low-severity clips (Confused_Startled / Bored_Averse) rather than high stress
        constructive_candidates = sorted(
            unused_concordant,
            key=lambda c: (
                int(c["pred_academic_state"] in ("Confused_Startled", "Fatigued_Disengaged", "Bored_Averse")),
                -float(c["confidence"]),
            ),
            reverse=True,
        )

    preferred_state = profile.baseline_states[(session.week + session.day_index) % len(profile.baseline_states)]
    constructive_candidates.sort(
        key=lambda c: (
            int(c["pred_academic_state"] in CONSTRUCTIVE_STATES),
            int(not c["is_masking_source"]),
            int(c["pred_academic_state"] == preferred_state),
            float(c["confidence"]),
        ),
        reverse=True,
    )
    chosen = constructive_candidates[0]
    used_ids.add(chosen["sample_id"])
    episode_role = (
        "Baseline_Constructive"
        if chosen["pred_academic_state"] in CONSTRUCTIVE_STATES
        else "Transient_Daily_Fluctuation"
    )
    return chosen, episode_role


def _build_auto_telemetry_note(
    student_id: str,
    session: CurriculumSessionSpec,
    clip: dict,
    masking_flag: bool,
) -> str:
    """Format the machine-generated telemetry log combining LMS schedule + M1 sensor output."""
    pred_state = clip["pred_academic_state"]
    conf = clip["confidence"]
    w_audio = clip["audio_att_weight"]

    if masking_flag:
        return (
            f"[Auto-Log] Triggered during {session.trigger_event} in {session.subject} ({session.activity_type}: "
            f"'{session.topic}'). M1 classified state as {pred_state} (conf={conf:.2f}, valence={clip['pred_valence_group']}) "
            f"with Emotion-Masking flag ACTIVE (composed facial appearance vs. stressed vocal prosody, "
            f"MS-CAM audio_gate={w_audio:.2f})."
        )
    return (
        f"[Auto-Log] Triggered during {session.trigger_event} in {session.subject} ({session.activity_type}: "
        f"'{session.topic}'). M1 classified state as {pred_state} (conf={conf:.2f}, valence={clip['pred_valence_group']}, "
        f"MS-CAM audio_gate={w_audio:.2f}, Emotion-Masking=Inactive)."
    )


def _generate_qa_benchmark(
    profiles: Dict[str, StudentScenarioProfile],
    episodes_by_student: Dict[str, List[dict]],
) -> List[dict]:
    """Generate 120 structured teacher evaluation QA pairs (5 per student across 5 query types)."""
    qa_items: List[dict] = []
    q_counter = 1

    for sid, prof in sorted(profiles.items()):
        s_eps = episodes_by_student[sid]
        trigger_eps = [e for e in s_eps if e["scenario_ground_truth"]["episode_role"] == "Scenario_Recurring_Trigger"]
        masking_eps = [e for e in s_eps if e["m1_affective_telemetry"]["emotion_masking_flag"]]
        all_ep_ids = [e["episode_id"] for e in s_eps]
        trig_ep_ids = [e["episode_id"] for e in trigger_eps] or all_ep_ids[:6]

        # Predominant state per subject
        subj_states: Dict[str, str] = {}
        for subj in ("Mathematics", "Science", "English_Language", "History"):
            counts = Counter(
                e["m1_affective_telemetry"]["pred_academic_state"]
                for e in s_eps
                if e["lms_schedule_context"]["subject"] == subj
            )
            subj_states[subj] = counts.most_common(1)[0][0]

        # Q1: Longitudinal Overview & Trajectory Question
        qa_items.append(
            {
                "question_id": f"QA_{q_counter:03d}",
                "query_type": "Longitudinal_Student_Trajectory",
                "target_student_id": sid,
                "target_subject": prof.trigger_subjects[0] if prof.trigger_subjects else "All_Subjects",
                "teacher_question": (
                    f"How has {sid}'s affective state evolved across the 8-week term, and in which subject "
                    f"or activity does {sid} show a recurring shift?"
                ),
                "ground_truth_facts": [
                    f"Archetype: {prof.archetype_name}",
                    prof.scenario_summary,
                    f"Target affect state during trigger sessions: {prof.target_affect_state}",
                ],
                "reference_answer": prof.scenario_summary,
                "relevant_episode_ids": trig_ep_ids,
            }
        )
        q_counter += 1

        # Q2: Emotion-Masking Detection Question
        has_masking = len(masking_eps) >= 2
        qa_items.append(
            {
                "question_id": f"QA_{q_counter:03d}",
                "query_type": "Emotion_Masking_Detection",
                "target_student_id": sid,
                "target_subject": prof.trigger_subjects[0] if prof.trigger_subjects else "All_Subjects",
                "teacher_question": (
                    f"Does {sid} exhibit signs of emotion masking (composed face but tense or distressed vocal "
                    f"prosody) during classroom interactions, and if so, during which sessions?"
                ),
                "ground_truth_facts": [
                    f"Exhibits recurring emotion masking: {prof.uses_emotion_masking}",
                    f"Total episodes with MS-CAM emotion_masking_flag active: {len(masking_eps)}",
                    (
                        f"Primary masking context: {', '.join(prof.trigger_subjects)} ({', '.join(prof.trigger_activities)}) "
                        f"with target state {prof.target_affect_state}"
                        if prof.uses_emotion_masking
                        else f"{sid} generally displays concordant facial and vocal expressions without recurring masking."
                    ),
                ],
                "reference_answer": (
                    f"Yes. {sid} exhibits emotion masking across {len(masking_eps)} recorded sessions, primarily "
                    f"during {', '.join(prof.trigger_subjects)} ({', '.join(prof.trigger_activities)}) starting in "
                    f"Week {prof.onset_week}, where the MS-CAM audio gate rises above 0.60 to capture vocal "
                    f"{prof.target_affect_state} despite a composed facial expression."
                    if has_masking and prof.uses_emotion_masking
                    else f"No recurring emotion-masking pattern is observed for {sid}; facial and vocal streams remain "
                    f"predominantly concordant across the 8 weeks."
                ),
                "relevant_episode_ids": [e["episode_id"] for e in masking_eps] or trig_ep_ids[:4],
            }
        )
        q_counter += 1

        # Q3: Cross-Subject Comparison Question
        qa_items.append(
            {
                "question_id": f"QA_{q_counter:03d}",
                "query_type": "Cross_Subject_Comparison",
                "target_student_id": sid,
                "target_subject": "Multi_Subject",
                "teacher_question": (
                    f"Compare {sid}'s affective engagement across Mathematics, Science, English_Language, and History "
                    f"over the 8 weeks."
                ),
                "ground_truth_facts": [
                    f"Mathematics predominant state: {subj_states['Mathematics']}",
                    f"Science predominant state: {subj_states['Science']}",
                    f"English_Language predominant state: {subj_states['English_Language']}",
                    f"History predominant state: {subj_states['History']}",
                ],
                "reference_answer": (
                    f"Across the 8 weeks for {sid}, the predominant affective states by subject are: "
                    f"Mathematics = {subj_states['Mathematics']}, Science = {subj_states['Science']}, "
                    f"English_Language = {subj_states['English_Language']}, and History = {subj_states['History']}. "
                    f"{prof.scenario_summary}"
                ),
                "relevant_episode_ids": all_ep_ids[::4],
            }
        )
        q_counter += 1

        # Q4: Temporal Onset & Transition Question
        qa_items.append(
            {
                "question_id": f"QA_{q_counter:03d}",
                "query_type": "Temporal_Onset_Analysis",
                "target_student_id": sid,
                "target_subject": prof.trigger_subjects[0] if prof.trigger_subjects else "All_Subjects",
                "teacher_question": (
                    f"When (which week) did {sid}'s affective shift toward {prof.target_affect_state} begin, "
                    f"and how did {sid} behave during Weeks 1 and 2?"
                ),
                "ground_truth_facts": [
                    f"Weeks 1-2 baseline states: {', '.join(prof.baseline_states)}",
                    (
                        f"Onset week: Week {prof.onset_week} through Week {prof.end_week} in {', '.join(prof.trigger_subjects)}"
                        if prof.onset_week > 0
                        else f"No negative onset week; {sid} remained constructive from Week 1 through Week 8."
                    ),
                ],
                "reference_answer": (
                    f"During Weeks 1 and 2, {sid} maintained constructive baseline states ({', '.join(prof.baseline_states)}). "
                    f"The shift toward {prof.target_affect_state} began in Week {prof.onset_week} and persisted through "
                    f"Week {prof.end_week} during {', '.join(prof.trigger_subjects)} ({', '.join(prof.trigger_activities)})."
                    if prof.onset_week > 0
                    else f"{sid} did not experience a negative affective shift; across Weeks 1-8, {sid} remained "
                    f"consistently in constructive states ({', '.join(prof.baseline_states)})."
                ),
                "relevant_episode_ids": trig_ep_ids,
            }
        )
        q_counter += 1

        # Q5: Pedagogical Intervention Recommendation Question
        qa_items.append(
            {
                "question_id": f"QA_{q_counter:03d}",
                "query_type": "Pedagogical_Support_Recommendation",
                "target_student_id": sid,
                "target_subject": prof.trigger_subjects[0] if prof.trigger_subjects else "All_Subjects",
                "teacher_question": (
                    f"Based on {sid}'s 8-week longitudinal affective history, what non-clinical classroom pedagogical "
                    f"adjustments should the teacher implement?"
                ),
                "ground_truth_facts": [
                    f"Student pattern: {prof.archetype_name}",
                    f"Recommended pedagogical strategy: {prof.expected_pedagogical_recommendation}",
                ],
                "reference_answer": (
                    f"For {sid} ({prof.archetype_name}): {prof.expected_pedagogical_recommendation}"
                ),
                "relevant_episode_ids": trig_ep_ids,
            }
        )
        q_counter += 1

    return qa_items


def _render_phase3_plots(episodes: List[dict], out_dir: Path) -> None:
    """Render publication-ready visualizations of the 768 longitudinal classroom episodes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Subject x Academic Affect State stacked bar chart
    df = pd.DataFrame(
        [
            {
                "student_id": e["student_id"],
                "week": e["lms_schedule_context"]["week"],
                "subject": e["lms_schedule_context"]["subject"],
                "pred_state": e["m1_affective_telemetry"]["pred_academic_state"],
                "valence": e["m1_affective_telemetry"]["pred_valence_group"],
                "masking": e["m1_affective_telemetry"]["emotion_masking_flag"],
            }
            for e in episodes
        ]
    )

    state_order = [
        "Focused_Attentive",
        "Calm_Receptive",
        "Engaged_Enthusiastic",
        "Confused_Startled",
        "Fatigued_Disengaged",
        "Bored_Averse",
        "Anxious_Stressed",
        "Frustrated_Agitated",
    ]
    colors = {
        "Focused_Attentive": "#4e79a7",
        "Calm_Receptive": "#59a14f",
        "Engaged_Enthusiastic": "#76b7b2",
        "Confused_Startled": "#edc948",
        "Fatigued_Disengaged": "#b07aa1",
        "Bored_Averse": "#9c755f",
        "Anxious_Stressed": "#f28e2b",
        "Frustrated_Agitated": "#e15759",
    }

    ctab = pd.crosstab(df["subject"], df["pred_state"]).reindex(
        index=["Mathematics", "Science", "English_Language", "History"],
        columns=state_order,
        fill_value=0,
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bottom = np.zeros(len(ctab))
    x = np.arange(len(ctab.index))
    for st in state_order:
        vals = ctab[st].values
        ax.bar(x, vals, bottom=bottom, label=st.replace("_", " "), color=colors[st], width=0.55)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ") for s in ctab.index], fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Classroom Episodes (Total = 192 / Subject)", fontsize=10)
    ax.set_title(
        "Phase 3 Longitudinal Classroom Simulation: M1 Affective State Distribution by Subject (N = 768 Episodes)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_affect_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. 24 Students x 8 Weeks Affective Trajectory Heatmap (Trigger-Focused Severity Score)
    severity_map = {
        "Engaged_Enthusiastic": 0,
        "Calm_Receptive": 0,
        "Focused_Attentive": 0,
        "Confused_Startled": 1,
        "Bored_Averse": 2,
        "Fatigued_Disengaged": 2,
        "Anxious_Stressed": 3,
        "Frustrated_Agitated": 3,
    }
    rows_heat = []
    for e in episodes:
        st = e["m1_affective_telemetry"]["pred_academic_state"]
        role = e["scenario_ground_truth"]["episode_role"]
        # Highlight recurring scenario triggers vs baseline constructive states
        sev = severity_map.get(st, 1) if role == "Scenario_Recurring_Trigger" else (
            0 if st in CONSTRUCTIVE_STATES else 1
        )
        rows_heat.append(
            {
                "student_id": e["student_id"],
                "archetype": e["scenario_ground_truth"]["archetype_code"].split("_")[0],
                "week": e["lms_schedule_context"]["week"],
                "severity": sev,
            }
        )
    df_h = pd.DataFrame(rows_heat)
    pivot = df_h.groupby(["student_id", "week"])["severity"].max().unstack(fill_value=0)
    student_ids = [f"Student_{i:02d}" for i in range(1, 25)]
    pivot = pivot.reindex(index=student_ids, columns=list(range(1, 9)), fill_value=0)

    arch_short = {}
    for e in episodes:
        sid = e["student_id"]
        if sid not in arch_short:
            code = e["scenario_ground_truth"]["archetype_code"]
            tag = "_".join(code.split("_")[:3])
            arch_short[sid] = f"{sid} ({tag})"

    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=3)
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"Week {w}" for w in range(1, 9)], fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(24))
    ax.set_yticklabels([arch_short[s] for s in student_ids], fontsize=8.5)
    ax.set_title(
        "Longitudinal 8-Week Affective Trajectory per Virtual Student (24 Students, 768 Episodes)\n"
        "0 = Constructive Baseline | 1 = Clarification Needed (Confused) | 2 = Fatigue/Boredom | 3 = High Stress/Frustration",
        fontsize=10,
        fontweight="bold",
    )
    for i in range(24):
        for j in range(8):
            val = int(pivot.values[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val >= 2 else "black",
                fontsize=8,
                fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], shrink=0.8)
    cbar.ax.set_yticklabels(
        ["0: Constructive", "1: Clarification", "2: Fatigue/Boredom", "3: Anxious/Frustrated"],
        fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_student_trajectories_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_phase3_simulation(seed: int = DEFAULT_SEED) -> Dict[str, object]:
    """Execute the full Phase 3 longitudinal simulation and save all local files."""
    set_global_seed(seed)
    RAW_EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_EXP_DIR.mkdir(parents=True, exist_ok=True)

    concordant_by_actor, masking_by_actor = _load_m1_oof_pools()
    curriculum = build_8week_curriculum()
    profiles = build_student_scenarios()

    all_episodes: List[dict] = []
    flat_rows: List[dict] = []
    vectors_list: List[List[float]] = []
    episodes_by_student: Dict[str, List[dict]] = defaultdict(list)
    used_ids_per_actor: Dict[int, Set[str]] = defaultdict(set)

    subj_short = {
        "Mathematics": "MATH",
        "Science": "SCI",
        "English_Language": "ENG",
        "History": "HIST",
    }

    for student_id, prof in sorted(profiles.items()):
        actor_id = prof.actor_id
        c_pool = concordant_by_actor[actor_id]
        m_pool = masking_by_actor[actor_id]
        used_ids = used_ids_per_actor[actor_id]

        # Two-pass allocation: allocate scheduled trigger sessions first, then baseline sessions
        # interleaved across weeks so constructive clips are distributed evenly across all 8 weeks
        trigger_sessions = [s for s in curriculum if _is_trigger_session(prof, s)]
        baseline_sessions = [s for s in curriculum if not _is_trigger_session(prof, s)]
        # Interleave baseline sessions (even weeks then odd weeks) to avoid end-of-term depletion
        baseline_interleaved = baseline_sessions[::2] + baseline_sessions[1::2]

        allocated_map: Dict[Tuple[int, int], Tuple[dict, str, bool]] = {}
        for session in trigger_sessions:
            clip, episode_role = _select_m1_clip_for_session(
                profile=prof,
                session=session,
                is_trigger=True,
                concordant_pool=c_pool,
                masking_pool=m_pool,
                used_ids=used_ids,
            )
            allocated_map[(session.week, session.day_index)] = (clip, episode_role, True)

        for session in baseline_interleaved:
            clip, episode_role = _select_m1_clip_for_session(
                profile=prof,
                session=session,
                is_trigger=False,
                concordant_pool=c_pool,
                masking_pool=m_pool,
                used_ids=used_ids,
            )
            allocated_map[(session.week, session.day_index)] = (clip, episode_role, False)

        for session in curriculum:
            clip, episode_role, is_trig = allocated_map[(session.week, session.day_index)]

            # Emotion-masking flag is active when clip comes from masking set on a non-constructive state
            # or when MS-CAM audio gate >= 0.60 on a non-constructive state
            masking_flag = bool(
                clip["pred_academic_state"] not in CONSTRUCTIVE_STATES
                and (clip["is_masking_source"] or clip["audio_att_weight"] >= 0.60)
            )

            ep_idx = len(all_episodes)
            episode_id = (
                f"EP_S{actor_id:02d}_W{session.week:02d}_D{session.day_index}_{subj_short[session.subject]}"
            )
            auto_note = _build_auto_telemetry_note(student_id, session, clip, masking_flag)

            episode_record = {
                "episode_id": episode_id,
                "vector_row_index": ep_idx,
                "student_id": student_id,
                "actor_id": actor_id,
                "gender": prof.gender,
                "fold": prof.fold,
                "lms_schedule_context": {
                    "week": session.week,
                    "day_index": session.day_index,
                    "day_of_week": session.day_of_week,
                    "date": session.date_str,
                    "session_window": session.session_window,
                    "trigger_timestamp": session.trigger_timestamp,
                    "trigger_event": session.trigger_event,
                    "location": session.location,
                    "subject": session.subject,
                    "topic": session.topic,
                    "activity_type": session.activity_type,
                },
                "m1_affective_telemetry": {
                    "source_sample_id": clip["sample_id"],
                    "is_masking_clip_source": bool(clip["is_masking_source"]),
                    "true_label_id": clip["true_label_id"],
                    "true_emotion": clip["true_emotion"],
                    "true_academic_state": clip["true_academic_state"],
                    "pred_label_id": clip["pred_label_id"],
                    "pred_emotion": clip["pred_emotion"],
                    "pred_academic_state": clip["pred_academic_state"],
                    "pred_valence_group": clip["pred_valence_group"],
                    "confidence": round(float(clip["confidence"]), 4),
                    "audio_att_weight": round(float(clip["audio_att_weight"]), 4),
                    "emotion_masking_flag": masking_flag,
                    "probs": [round(float(p), 4) for p in clip["probs"]],
                    "auto_telemetry_note": auto_note,
                },
                "scenario_ground_truth": {
                    "archetype_code": prof.archetype_code,
                    "archetype_name": prof.archetype_name,
                    "episode_role": episode_role,
                    "is_scheduled_trigger": is_trig,
                },
            }

            all_episodes.append(episode_record)
            episodes_by_student[student_id].append(episode_record)
            vectors_list.append(clip["affective_state_vector"])

            flat_rows.append(
                {
                    "episode_id": episode_id,
                    "student_id": student_id,
                    "actor_id": actor_id,
                    "gender": prof.gender,
                    "archetype_code": prof.archetype_code,
                    "week": session.week,
                    "day_of_week": session.day_of_week,
                    "date": session.date_str,
                    "trigger_timestamp": session.trigger_timestamp,
                    "subject": session.subject,
                    "activity_type": session.activity_type,
                    "topic": session.topic,
                    "trigger_event": session.trigger_event,
                    "source_sample_id": clip["sample_id"],
                    "pred_academic_state": clip["pred_academic_state"],
                    "pred_valence_group": clip["pred_valence_group"],
                    "confidence": round(float(clip["confidence"]), 4),
                    "audio_att_weight": round(float(clip["audio_att_weight"]), 4),
                    "emotion_masking_flag": masking_flag,
                    "episode_role": episode_role,
                    "auto_telemetry_note": auto_note,
                }
            )

    # 1. Save daily_classroom_episodes.jsonl
    episodes_jsonl_path = RAW_EPISODES_DIR / "daily_classroom_episodes.jsonl"
    with open(episodes_jsonl_path, "w", encoding="utf-8") as f:
        for ep in all_episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # 2. Save flat summary CSV
    summary_csv_path = RAW_EPISODES_DIR / "daily_classroom_episodes_summary.csv"
    pd.DataFrame(flat_rows).to_csv(summary_csv_path, index=False)

    # 3. Save (768, 256) float32 affective state vectors
    vectors_arr = np.asarray(vectors_list, dtype=np.float32)
    vectors_npy_path = RAW_EPISODES_DIR / "m1_episode_vectors_256d.npy"
    np.save(vectors_npy_path, vectors_arr)

    # 4. Save student_scenarios_ground_truth.json with realized statistics
    scenarios_dict = scenarios_to_serializable(profiles)
    for sid, s_eps in episodes_by_student.items():
        state_counts = Counter(e["m1_affective_telemetry"]["pred_academic_state"] for e in s_eps)
        mask_count = sum(1 for e in s_eps if e["m1_affective_telemetry"]["emotion_masking_flag"])
        trig_count = sum(1 for e in s_eps if e["scenario_ground_truth"]["is_scheduled_trigger"])
        scenarios_dict[sid]["realized_stats"] = {
            "total_episodes": len(s_eps),
            "scheduled_trigger_episodes": trig_count,
            "emotion_masking_episodes": mask_count,
            "pred_state_distribution": dict(state_counts),
        }

    scenarios_json_path = RAW_EPISODES_DIR / "student_scenarios_ground_truth.json"
    with open(scenarios_json_path, "w", encoding="utf-8") as f:
        json.dump(scenarios_dict, f, indent=2, ensure_ascii=False)

    # 5. Generate and save 120 QA Benchmark items
    qa_items = _generate_qa_benchmark(profiles, episodes_by_student)
    qa_jsonl_path = RAW_EPISODES_DIR / "qa_benchmark.jsonl"
    with open(qa_jsonl_path, "w", encoding="utf-8") as f:
        for q in qa_items:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # 6. Render plots and save Phase 3 report
    _render_phase3_plots(all_episodes, PHASE3_EXP_DIR)

    overall_state_counts = Counter(e["m1_affective_telemetry"]["pred_academic_state"] for e in all_episodes)
    overall_role_counts = Counter(e["scenario_ground_truth"]["episode_role"] for e in all_episodes)
    overall_qa_types = Counter(q["query_type"] for q in qa_items)
    total_masking = sum(1 for e in all_episodes if e["m1_affective_telemetry"]["emotion_masking_flag"])

    report = {
        "phase": "Phase 3 - Longitudinal Classroom Simulation & QA Benchmark",
        "total_students": len(profiles),
        "total_weeks": 8,
        "subjects_per_week": 4,
        "episodes_per_student": 32,
        "total_episodes": len(all_episodes),
        "vector_matrix_shape": list(vectors_arr.shape),
        "unique_clips_per_student_guaranteed": all(
            len(used_ids_per_actor[a]) == 32 for a in range(1, 25)
        ),
        "total_emotion_masking_episodes": total_masking,
        "episode_role_counts": dict(overall_role_counts),
        "predicted_academic_state_counts": dict(overall_state_counts),
        "total_qa_benchmark_questions": len(qa_items),
        "qa_query_type_counts": dict(overall_qa_types),
        "output_files": {
            "episodes_jsonl": str(episodes_jsonl_path),
            "episodes_summary_csv": str(summary_csv_path),
            "vectors_npy": str(vectors_npy_path),
            "scenarios_json": str(scenarios_json_path),
            "qa_benchmark_jsonl": str(qa_jsonl_path),
            "affect_distribution_plot": str(PHASE3_EXP_DIR / "phase3_affect_distribution.png"),
            "trajectories_heatmap_plot": str(PHASE3_EXP_DIR / "phase3_student_trajectories_heatmap.png"),
        },
    }

    report_path = PHASE3_EXP_DIR / "phase3_simulation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("PHASE 3 LONGITUDINAL CLASSROOM SIMULATION COMPLETED SUCCESSFULLY")
    print("=" * 72)
    print(f"Total Virtual Students          : {report['total_students']} (Student_01..Student_24)")
    print(f"Total Classroom Episodes        : {report['total_episodes']} (8 weeks x 4 subjects x 24 students)")
    print(f"M1 Affective Vector Matrix      : {report['vector_matrix_shape']} float32")
    print(f"Emotion-Masking Flagged Episodes: {report['total_emotion_masking_episodes']} / {report['total_episodes']}")
    print(f"QA Benchmark Questions          : {report['total_qa_benchmark_questions']} across 5 query categories")
    print(f"Saved local memory files to     : {RAW_EPISODES_DIR}")
    print(f"Saved report & plots to         : {PHASE3_EXP_DIR}")
    print("=" * 72)
    return report


if __name__ == "__main__":
    generate_phase3_simulation()
