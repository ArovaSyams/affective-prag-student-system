"""Module 4 (M4): Local Affective-Episodic RAG Teacher Decision Support Dashboard.

Clean, natural-language Streamlit web interface integrating:
  - Multimodal Face & Voice Affect Analysis (Dual-Stream CvT-13 + MS-CAM & Grad-CAM)
  - Longitudinal Student Memory (Generative Semantic Workspace)
  - Local AI Teaching Assistant (FAISS + BGE-small & Ollama Qwen2.5-3B)

Launch inside Conda env `affective-prag-student-system`:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import html
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import EXPERIMENTS_DIR, PROCESSED_V2_DIR
from src.dashboard.data_loader import (
    build_class_weekly_heatmap_matrices,
    build_classroom_triage_dataframe,
    index_episodes_by_id_and_student,
    load_processed_v2_catalog,
    load_qa_benchmark,
    load_student_scenarios_gt,
    load_thesis_benchmark_reports,
    summarize_student_episodes_df,
)
from src.dashboard.m1_live import (
    build_custom_mixer_tensors,
    load_m1_fold0_model,
    preprocess_uploaded_media,
    resolve_sample_tensors,
    run_m1_inference_and_explainability,
)
from src.dashboard.sandbox_engine import SUBJECT_SCHEDULE_DEFAULTS, SessionSandboxEngine
from src.dashboard.ui_components import (
    ACTIVITY_LABELS,
    SUBJECT_LABELS,
    build_ablation_comparison_figures,
    build_class_heatmap_figure,
    build_m1_probabilities_figure,
    build_natural_student_narrative,
    build_natural_subject_card,
    build_student_longitudinal_figure,
    build_token_trajectory_figure,
    format_episode_option_label,
    format_playbook_card_html,
    get_dashboard_css,
    humanize_activity,
    humanize_emotion,
    humanize_focus_tag,
    humanize_prose_text,
    humanize_state,
    humanize_student,
    humanize_subject,
    humanize_variant,
)
from src.m3_rag.generator import DEFAULT_LLM_MODEL, DEFAULT_OLLAMA_URL, verify_ollama_connection
from src.m3_rag.pedagogical_kb import select_playbook_for_workspace
from src.m3_rag.retriever import VARIANT_V2, VARIANT_V3, VARIANT_V4


@st.cache_resource(show_spinner="Loading Face & Voice AI Model on CPU...")
def _get_cached_m1_model():
    return load_m1_fold0_model(device="cpu")


@st.cache_data(show_spinner=False)
def _get_cached_static_catalogs():
    meta_df, mask_df, _ = load_processed_v2_catalog(PROCESSED_V2_DIR)
    qa_items = load_qa_benchmark()
    scenarios_gt = load_student_scenarios_gt()
    reports = load_thesis_benchmark_reports(EXPERIMENTS_DIR)
    return meta_df, mask_df, qa_items, scenarios_gt, reports


def _check_ollama_status(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model_name: str = DEFAULT_LLM_MODEL,
) -> tuple[bool, str]:
    try:
        verify_ollama_connection(ollama_url=ollama_url, model_name=model_name)
        return True, f"Connected ({model_name})"
    except Exception as exc:
        return False, str(exc)


def _init_session_state() -> None:
    existing_sb = st.session_state.get("sandbox_engine")
    if existing_sb is None or getattr(existing_sb, "_schema_version", 0) < 2:
        import importlib
        import src.dashboard.sandbox_engine as _sb_mod
        import src.dashboard.ui_components as _ui_mod
        import src.m3_rag.generator as _gen_mod
        import src.m3_rag.retriever as _ret_mod

        importlib.reload(_ret_mod)
        importlib.reload(_gen_mod)
        importlib.reload(_ui_mod)
        importlib.reload(_sb_mod)
        with st.spinner("Loading local classroom memory..."):
            st.session_state["sandbox_engine"] = _sb_mod.SessionSandboxEngine()
    if "selected_student_id" not in st.session_state:
        st.session_state["selected_student_id"] = "Student_01"
    if "inspect_episode_id" not in st.session_state:
        st.session_state["inspect_episode_id"] = "EP_S01_W03_D1_MATH"
    if "live_m1_snapshots" not in st.session_state:
        st.session_state["live_m1_snapshots"] = {}
    if "last_live_bundle" not in st.session_state:
        st.session_state["last_live_bundle"] = None
    if "last_push_report" not in st.session_state:
        st.session_state["last_push_report"] = None
    if "rag_history" not in st.session_state:
        st.session_state["rag_history"] = []
    if "ollama_status" not in st.session_state:
        st.session_state["ollama_status"] = _check_ollama_status()


def _render_html(raw_html: str) -> None:
    """Render HTML cleanly without leading line indentation so Markdown never turns tags into code blocks."""
    compact = " ".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _format_student_selector_label(sid: str, ws: dict) -> str:
    pats = ws.get("consolidated_recurring_patterns", [])
    s_lbl = humanize_student(sid)
    if pats:
        p0 = pats[0]
        return f"{s_lbl} — {humanize_subject(p0['subject'])} ({humanize_state(p0['dominant_affect_state'])})"
    return f"{s_lbl} — Consistent Positive Engagement"


def _render_top_bar(sandbox: SessionSandboxEngine) -> None:
    n_live = len(sandbox.live_episodes)
    live_pill = (
        f'<span class="pill-badge" style="background:#fef3c7;color:#92400e;">+{n_live} Live Session(s) in Memory</span>'
        if n_live > 0
        else ""
    )
    _render_html(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;
                    padding:12px 18px;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;margin-bottom:14px;">
          <div>
            <div style="font-size:1.3rem;font-weight:700;color:#0f172a;">
              Classroom Affective &amp; Pedagogical Monitor
            </div>
            <div style="font-size:0.85rem;color:#64748b;">
              Longitudinal Emotional Engagement &bull; Hidden Emotion-Masking Detection &bull; Teacher AI Assistant
            </div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            {live_pill}
            <span class="pill-badge" style="background:#dcfce7;color:#166534;">100% Local &amp; Private</span>
            <span class="pill-badge" style="background:#e0f2fe;color:#075985;">Regular Classroom Support</span>
          </div>
        </div>
        """
    )


def _render_sidebar(sandbox: SessionSandboxEngine, triage_df: pd.DataFrame) -> bool:
    with st.sidebar:
        st.markdown("### Select Student")
        filter_mode = st.radio(
            "Filter Group",
            options=["All Students (24)", "Needs Support", "Hidden Emotion Masking"],
            index=0,
            label_visibility="collapsed",
        )

        if filter_mode == "Needs Support":
            cand_ids = triage_df[triage_df["has_recurring_pattern"]]["student_id"].tolist()
        elif filter_mode == "Hidden Emotion Masking":
            cand_ids = triage_df[triage_df["total_masking_episodes"] > 0]["student_id"].tolist()
        else:
            cand_ids = sorted(sandbox.active_workspaces.keys())

        if not cand_ids:
            cand_ids = sorted(sandbox.active_workspaces.keys())

        curr_sid = st.session_state.get("selected_student_id", "Student_01")
        if curr_sid not in cand_ids:
            curr_sid = cand_ids[0]
            st.session_state["selected_student_id"] = curr_sid

        st.selectbox(
            "Student",
            options=cand_ids,
            key="selected_student_id",
            format_func=lambda s: _format_student_selector_label(s, sandbox.active_workspaces[s]),
            label_visibility="collapsed",
        )

        # Selected Student Snapshot Card
        sid = st.session_state["selected_student_id"]
        ws = sandbox.active_workspaces[sid]
        pats = ws.get("consolidated_recurring_patterns", [])
        c_pct = float(ws.get("constructive_episode_ratio", 1.0)) * 100.0
        m_cnt = int(ws.get("total_emotion_masking_episodes", 0))
        tot_eps = int(ws.get("total_episodes_logged", 32))
        gender_lbl = "Male" if ws.get("gender") == "M" else "Female"

        if pats:
            p0 = pats[0]
            status_bg, status_fg = "#fee2e2", "#991b1b"
            status_lbl = f"Needs Support • {humanize_subject(p0['subject'])}"
            sub_lbl = humanize_state(p0["dominant_affect_state"])
        else:
            status_bg, status_fg = "#dcfce7", "#166534"
            status_lbl = "On Track • All Subjects"
            sub_lbl = "Consistent Positive Engagement"

        _render_html(
            f"""
            <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;margin-top:6px;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-weight:700;color:#0f172a;font-size:1.0rem;">{humanize_student(sid)}</span>
                <span style="color:#64748b;font-size:0.80rem;">{gender_lbl}</span>
              </div>
              <div style="margin:8px 0;">
                <span style="background:{status_bg};color:{status_fg};padding:3px 9px;border-radius:999px;font-size:0.76rem;font-weight:600;">
                  {status_lbl}
                </span>
              </div>
              <div style="font-size:0.82rem;color:#334155;margin-bottom:8px;">Pattern: <b>{sub_lbl}</b></div>
              <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#475569;border-top:1px solid #e2e8f0;padding-top:8px;">
                <span>Positive: <b>{c_pct:.0f}%</b></span>
                <span>Masking: <b>{m_cnt}x</b></span>
                <span>Classes: <b>{tot_eps}</b></span>
              </div>
            </div>
            """
        )

        st.divider()
        st.markdown("### Local AI Status")
        ollama_ok, _ = st.session_state["ollama_status"]
        ai_dot = "🟢 Connected (Qwen 2.5 3B)" if ollama_ok else "🟡 Preview Mode (Ollama Offline)"
        st.caption(
            f"**Face & Voice Model:** 🟢 Ready (CPU)\n\n"
            f"**Student Memory:** 🟢 {len(sandbox.active_workspaces)} Students ({len(sandbox.active_episodes)} Sessions)\n\n"
            f"**Teacher AI Chat:** {ai_dot}"
        )

        if len(sandbox.live_episodes) > 0:
            if st.button("Reset Simulated Live Sessions", use_container_width=True):
                sandbox.reset_sandbox()
                st.session_state["live_m1_snapshots"] = {}
                st.session_state["last_live_bundle"] = None
                st.session_state["last_push_report"] = None
                st.session_state["rag_history"] = []
                st.rerun()

        with st.expander("Advanced / Thesis Options"):
            show_gt = st.checkbox(
                "Show Ground-Truth Reference",
                value=False,
                help="Display held-out scenario reference for thesis verification.",
            )
            if st.button("Recheck Ollama Connection", use_container_width=True):
                st.session_state["ollama_status"] = _check_ollama_status()
                st.rerun()

        st.caption(
            "Pedagogical decision support for regular classrooms. "
            "Not intended as a medical or clinical diagnosis."
        )
        return show_gt


def _render_tab1_overview(
    sandbox: SessionSandboxEngine,
    triage_df: pd.DataFrame,
) -> None:
    n_students = len(sandbox.active_workspaces)
    n_support = int(triage_df["has_recurring_pattern"].sum())
    n_mask_stu = int((triage_df["total_masking_episodes"] > 0).sum())
    tot_mask_eps = int(triage_df["total_masking_episodes"].sum())
    mean_red = float(triage_df["token_reduction_vs_top8_pct"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students Monitored", f"{n_students} Students", f"{len(sandbox.active_episodes)} recorded sessions")
    c2.metric("Need Teaching Support", f"{n_support} Students", f"{n_students - n_support} consistently positive")
    c3.metric("Hidden Emotion Masking", f"{tot_mask_eps} Sessions", f"Observed in {n_mask_stu} students")
    c4.metric("Memory Efficiency", f"{mean_red:.0f}% Smaller", "vs. raw daily logs")

    st.write("")
    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.markdown("#### Weekly Classroom Engagement & Support Map")
    with h_col2:
        subj_options = ["All_Subjects", "Mathematics", "Science", "English_Language", "History"]
        subj_filter = st.selectbox(
            "Subject View",
            options=subj_options,
            format_func=humanize_subject,
            label_visibility="collapsed",
        )

    sev_df, hover_df, mask_df = build_class_weekly_heatmap_matrices(
        sandbox.active_episodes, subject_filter=subj_filter
    )
    st.plotly_chart(
        build_class_heatmap_figure(
            sev_df,
            hover_df,
            mask_df,
            title=f"Classroom Overview — {humanize_subject(subj_filter)} (♦ Diamond = Calm Face, Stressed Voice)",
        ),
        use_container_width=True,
    )

    st.markdown("#### Student Support Priority List")
    clean_rows = []
    for _, row in triage_df.iterrows():
        has_pat = bool(row["has_recurring_pattern"])
        if has_pat:
            rec_note = " (Recovered W8)" if bool(row["week_8_recovery"]) else ""
            weeks_str = f"Weeks {int(row['onset_week'])}–{int(row['last_active_week'])}{rec_note}"
            status_str = "Recovered" if bool(row["week_8_recovery"]) else "Needs Support"
        else:
            weeks_str = "Weeks 1–8 (Stable)"
            status_str = "On Track"

        m_cnt = int(row["total_masking_episodes"])
        clean_rows.append(
            {
                "Priority": f"#{int(row['triage_priority_rank'])}",
                "Student": humanize_student(row["student_id"]),
                "Status": status_str,
                "Focus Subject": humanize_subject(row["primary_subject"]),
                "Recurring Pattern": humanize_state(row["dominant_affect_state"]),
                "Active Period": weeks_str,
                "Hidden Masking": f"{m_cnt} sessions" if m_cnt > 0 else "None",
                "Positive Engagement": float(row["constructive_ratio_pct"]),
            }
        )

    clean_df = pd.DataFrame(clean_rows)
    st.dataframe(
        clean_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Positive Engagement": st.column_config.ProgressColumn(
                "Positive Engagement",
                format="%.0f%%",
                min_value=0,
                max_value=100,
            ),
        },
    )


def _render_tab2_student_profile(
    sandbox: SessionSandboxEngine,
    ep_by_student: Dict[str, List[dict]],
    scenarios_gt: Dict[str, dict],
    show_gt: bool,
) -> None:
    sid = st.session_state["selected_student_id"]
    ws = sandbox.active_workspaces[sid]
    stu_eps = ep_by_student.get(sid, [])
    pats = ws.get("consolidated_recurring_patterns", [])

    narrative_html = build_natural_student_narrative(ws)
    focus_label = humanize_focus_tag(ws.get("pedagogical_focus_tag", ""))

    if pats:
        p0 = pats[0]
        pb_card = select_playbook_for_workspace(
            has_recurring_pattern=True,
            dominant_state=p0.get("dominant_affect_state"),
            subject=p0.get("subject"),
            activities=p0.get("trigger_activities", []),
            has_masking=int(p0.get("emotion_masking_episodes_count", 0)) > 0,
        )
    else:
        pb_card = select_playbook_for_workspace(has_recurring_pattern=False)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        _render_html(
            f"""
            <div class="clean-card">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
                <span style="font-size:1.15rem;font-weight:700;color:#0f172a;">
                  {humanize_student(sid)} — Longitudinal Summary
                </span>
                <span class="pill-badge" style="background:#f1f5f9;color:#334155;">{focus_label}</span>
              </div>
              <div style="font-size:0.95rem;color:#1e293b;line-height:1.6;">
                {narrative_html}
              </div>
            </div>
            """
        )
        _render_html(format_playbook_card_html(pb_card.to_dict()))

        neighbors = sandbox.retriever.get_affective_cohort_neighbors(sid, top_n=2)
        if neighbors:
            peer_items = []
            for nb in neighbors:
                p_raw = str(nb["primary_pattern"])
                if ":" in p_raw:
                    sp, st_code = p_raw.split(":", 1)
                    p_clean = f"{humanize_subject(sp)} ({humanize_state(st_code)})"
                else:
                    p_clean = humanize_state(p_raw)
                peer_items.append(
                    f"<b>{humanize_student(nb['student_id'])}</b> ({nb['centroid_cosine_sim']*100:.0f}% match — {p_clean})"
                )
            _render_html(
                f'<div style="font-size:0.84rem;color:#475569;padding:6px 4px;">'
                f'Students with Similar Trajectory: {" &bull; ".join(peer_items)}</div>'
            )

    with col_right:
        st.markdown("#### Subject Breakdown")
        subj_list = ["Mathematics", "Science", "English_Language", "History"]
        g_row1 = st.columns(2)
        g_row2 = st.columns(2)
        grid_cols = [g_row1[0], g_row1[1], g_row2[0], g_row2[1]]
        for idx, subj_code in enumerate(subj_list):
            card = build_natural_subject_card(ws, subj_code)
            with grid_cols[idx]:
                _render_html(
                    f"""
                    <div style="background:#ffffff;border:1px solid #e2e8f0;border-top:4px solid {card['border_color']};
                                border-radius:10px;padding:12px 14px;margin-bottom:10px;min-height:132px;">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
                        <span style="font-weight:700;color:#0f172a;font-size:0.92rem;">{card['subject_label']}</span>
                        <span style="background:{card['badge_bg']};color:{card['badge_fg']};padding:2px 8px;
                                     border-radius:999px;font-size:0.70rem;font-weight:600;">{card['status_text']}</span>
                      </div>
                      <div style="font-size:0.78rem;color:#64748b;margin-top:4px;">
                        Usual State: <b>{card['predominant_label']}</b>
                      </div>
                      <div style="font-size:0.82rem;color:#334155;margin-top:6px;line-height:1.4;">
                        {html.escape(card['description'])}
                      </div>
                    </div>
                    """
                )

    st.plotly_chart(build_student_longitudinal_figure(stu_eps, sid), use_container_width=True)

    st.markdown("#### Recorded Classroom Sessions")
    raw_ep_df = summarize_student_episodes_df(stu_eps)
    readable_eps = pd.DataFrame(
        [
            {
                "Week": f"Week {int(r['week'])}",
                "Day": str(r["day_of_week"]),
                "Subject": humanize_subject(r["subject"]),
                "Activity": humanize_activity(r["activity_type"]),
                "Lesson Topic": str(r["topic"]),
                "Observed State": humanize_state(r["pred_academic_state"]),
                "Confidence": f"{float(r['confidence']) * 100:.0f}%",
                "Vocal Focus": f"{float(r['audio_att_weight']) * 100:.0f}%",
                "Hidden Masking": "Yes (Calm Face, Stressed Voice)" if bool(r["emotion_masking_flag"]) else "No",
            }
            for _, r in raw_ep_df.iterrows()
        ]
    )
    st.dataframe(readable_eps, use_container_width=True, hide_index=True)

    with st.expander("Technical Memory & Evaluation Details"):
        t1, t2 = st.columns([3, 2])
        with t1:
            st.markdown("**Indexed Memory Summary (Used by Local Vector Search):**")
            st.code(ws["entity_specific_summary"], language="text")
            filtered_cnt = len(ws.get("filtered_transient_episode_ids", []))
            st.caption(
                f"Isolated one-off fluctuations filtered out to prevent false alarms: **{filtered_cnt} session(s)**"
            )
            if show_gt and sid in scenarios_gt:
                gt = scenarios_gt[sid]
                st.markdown(
                    f"**Ground-Truth Reference:** `{gt['archetype_name']}` | "
                    f"Onset: `Week {gt['onset_week']}` | Expected: {gt['expected_pedagogical_recommendation']}"
                )
        with t2:
            st.plotly_chart(
                build_token_trajectory_figure(ws.get("weekly_token_trajectory", []), sid),
                use_container_width=True,
            )


def _render_m1_visual_result_card(res: Dict[str, Any], title_text: str) -> None:
    clean_state = humanize_state(res["academic_affect_state"])
    clean_emo = humanize_emotion(res["emotion_raw"])
    conf_pct = float(res["confidence"]) * 100.0
    w_aud_pct = float(res["audio_attention_weight"]) * 100.0
    w_face_pct = float(res["face_attention_weight"]) * 100.0
    is_mask = bool(res["emotion_masking_flag"])

    st.markdown(f"#### {title_text}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Classroom State", clean_state, f"Tone: {clean_emo}")
    m2.metric("Model Confidence", f"{conf_pct:.0f}%", "5-Frame Multi-Stream Fusion")
    m3.metric(
        "Voice vs. Face Balance",
        f"{w_aud_pct:.0f}% Voice / {w_face_pct:.0f}% Face",
        "Hidden Masking Detected" if is_mask else "Aligned Expression",
    )

    if is_mask:
        _render_html(
            f"""
            <div style="background:#f5f3ff;border-left:5px solid #7c3aed;padding:12px 16px;border-radius:8px;margin:10px 0;">
              <b style="color:#5b21b6;">Hidden Emotion Masking Detected:</b>
              <span style="color:#1e293b;font-size:0.92rem;">
                The student's face appears composed, but vocal prosody shows elevated tension
                (voice attention weight shifted to <b>{w_aud_pct:.0f}%</b>, above the 60% threshold).
              </span>
            </div>
            """
        )
    else:
        _render_html(
            f"""
            <div style="background:#f0fdf4;border-left:5px solid #10b981;padding:10px 16px;border-radius:8px;margin:10px 0;">
              <b style="color:#065f46;">Aligned Facial &amp; Vocal Expression:</b>
              <span style="color:#1e293b;font-size:0.92rem;">
                Facial expression and voice tone are balanced (<b>{w_face_pct:.0f}% Face / {w_aud_pct:.0f}% Voice</b>).
              </span>
            </div>
            """
        )

    st.image(res["panel_png_bytes"], use_container_width=True)
    st.plotly_chart(build_m1_probabilities_figure(res["probabilities"]), use_container_width=True)


def _render_tab3_multimodal_and_live(
    sandbox: SessionSandboxEngine,
    ep_by_id: Dict[str, dict],
    ep_by_student: Dict[str, List[dict]],
    meta_df: pd.DataFrame,
) -> None:
    sid = st.session_state["selected_student_id"]

    mode_choice = st.radio(
        "Analysis Mode",
        options=[
            "Inspect Recorded Classroom Session",
            "Simulate New Student Session (Live Input -> Memory -> AI Chat)",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode_choice == "Inspect Recorded Classroom Session":
        stu_eps = ep_by_student.get(sid, [])
        if not stu_eps:
            st.warning("No recorded sessions found for this student.")
            return

        ep_ids = [e["episode_id"] for e in stu_eps]
        ep_label_map = {e["episode_id"]: format_episode_option_label(e) for e in stu_eps}

        default_ep = st.session_state.get("inspect_episode_id")
        if default_ep not in ep_ids:
            mask_eps = [e["episode_id"] for e in stu_eps if e["m1_affective_telemetry"]["emotion_masking_flag"]]
            default_ep = mask_eps[0] if mask_eps else ep_ids[0]

        c_sel, c_fr, c_ch = st.columns([3, 1, 1])
        with c_sel:
            chosen_ep_id = st.selectbox(
                f"Select Recorded Session for {humanize_student(sid)}",
                options=ep_ids,
                index=ep_ids.index(default_ep),
                format_func=lambda eid: ep_label_map.get(eid, eid),
            )
            st.session_state["inspect_episode_id"] = chosen_ep_id
        with c_fr:
            frame_idx = st.slider("Video Frame (1–5)", min_value=1, max_value=5, value=3) - 1
        with c_ch:
            acou_ch = st.selectbox(
                "Audio View",
                options=[0, 1, 2],
                format_func=lambda x: {0: "Log-Mel Frequency", 1: "MFCC Tone", 2: "Delta-MFCC"}[x],
            )

        ep = ep_by_id[chosen_ep_id]
        lms = ep["lms_schedule_context"]
        src_id = str(ep["m1_affective_telemetry"]["source_sample_id"])

        st.caption(
            f"**Session Details:** Week {lms['week']} ({lms['day_of_week']}, {lms['date']}) &bull; "
            f"**{humanize_subject(lms['subject'])}** ({humanize_activity(lms['activity_type'])}) &bull; "
            f"Topic: *{lms['topic']}*"
        )

        if chosen_ep_id in st.session_state["live_m1_snapshots"]:
            _render_m1_visual_result_card(
                st.session_state["live_m1_snapshots"][chosen_ep_id],
                title_text=f"Visual & Vocal Attention Analysis — {ep_label_map[chosen_ep_id]}",
            )
            return

        if src_id.startswith("mixer_"):
            parts = src_id[len("mixer_") :].split("__")
            bundle = build_custom_mixer_tensors(parts[0], parts[1])
        else:
            bundle = resolve_sample_tensors(src_id)

        with st.spinner("Analyzing face and voice attention maps..."):
            model = _get_cached_m1_model()
            res = run_m1_inference_and_explainability(
                face_5d=bundle["face_5d"],
                acoustic_4d=bundle["acoustic_4d"],
                faces_uint8=bundle["faces_uint8"],
                acoustic_raw=bundle["acoustic_raw"],
                frame_idx=frame_idx,
                acoustic_channel=acou_ch,
                model=model,
            )
        _render_m1_visual_result_card(
            res,
            title_text=f"Visual & Vocal Attention Analysis — {ep_label_map[chosen_ep_id]}",
        )
        return

    # Mode B: Simulate New Student Session (Clean 3-Step Flow)
    _render_html(
        """
        <div class="clean-card">
          <div style="font-weight:700;color:#0f172a;font-size:1.02rem;margin-bottom:4px;">
            End-to-End Live Session Simulator (Student Input &rarr; Memory &rarr; Teacher AI Chat)
          </div>
          <div style="font-size:0.88rem;color:#475569;">
            Test how a new 3-second student interaction is analyzed by the Face &amp; Voice model (M1),
            consolidated into the student's longitudinal memory (M2), and indexed for the Teacher AI Assistant (M3).
          </div>
        </div>
        """
    )

    st.markdown("##### Step 1 — Classroom Session Details")
    s1, s2, s3, s4 = st.columns([1.3, 0.9, 1.3, 1.5])
    all_sids = sorted(sandbox.active_workspaces.keys())
    with s1:
        live_sid = st.selectbox(
            "Student",
            options=all_sids,
            index=all_sids.index(sid),
            format_func=humanize_student,
            key="sim_student_id",
        )
    with s2:
        live_week = st.number_input("Week", min_value=1, max_value=16, value=9, step=1)
    with s3:
        live_subj = st.selectbox(
            "Subject",
            options=list(SUBJECT_SCHEDULE_DEFAULTS.keys()),
            format_func=humanize_subject,
        )
    with s4:
        live_act = st.selectbox(
            "Classroom Activity",
            options=list(ACTIVITY_LABELS.keys()),
            format_func=humanize_activity,
        )

    live_topic = st.text_input("Lesson Topic", value="Quadratic Equations Formative Check-in")

    st.markdown("##### Step 2 — Choose Student Face & Voice Input")
    input_mode = st.radio(
        "Signal Source",
        options=[
            "Quick Demo Presets (Built-in Face & Voice Clips)",
            "Upload Custom Files (Face Image/Video + Speech .wav)",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    target_actor = int(live_sid.split("_")[1])
    actor_rows = meta_df[meta_df["actor_id"] == target_actor].reset_index(drop=True)

    def _find_clip_by_emotion(emotions: tuple[str, ...], prefer_strong: bool = True) -> str:
        sub = actor_rows[actor_rows["emotion_raw"].isin(emotions)]
        if sub.empty:
            return str(actor_rows.iloc[0]["sample_id"])
        if prefer_strong:
            strong = sub[sub["intensity"] == "strong"]
            if not strong.empty:
                return str(strong.iloc[0]["sample_id"])
        return str(sub.iloc[0]["sample_id"])

    live_bundle: Optional[Dict[str, Any]] = None
    prep_error: Optional[str] = None

    if input_mode.startswith("Quick Demo"):
        preset_type = st.selectbox(
            "Select Demo Scenario",
            options=[
                "Hidden Emotion Masking Demo (Calm Face + Stressed Voice)",
                "Lab Frustration Masking Demo (Composed Face + Agitated Voice)",
                "Aligned Positive Engagement Demo (Calm Face + Calm Voice)",
                "Custom Face & Voice Clip Combination",
            ],
        )

        if preset_type == "Custom Face & Voice Clip Combination":
            clip_labels = [
                f"Clip #{idx + 1:02d} — {humanize_emotion(r['emotion_raw'])} ({humanize_state(r['academic_affect_state'])}, {r['intensity'].title()})"
                for idx, (_, r) in enumerate(actor_rows.iterrows())
            ]
            clip_ids = actor_rows["sample_id"].tolist()
            fc1, fc2 = st.columns(2)
            with fc1:
                f_idx = st.selectbox("Facial Expression Clip", options=range(len(clip_ids)), format_func=lambda i: clip_labels[i])
            with fc2:
                a_idx = st.selectbox("Voice Recording Clip", options=range(len(clip_ids)), index=min(10, len(clip_ids) - 1), format_func=lambda i: clip_labels[i])
            chosen_f_id, chosen_a_id = clip_ids[f_idx], clip_ids[a_idx]
        elif preset_type.startswith("Hidden Emotion Masking"):
            chosen_f_id = _find_clip_by_emotion(("neutral", "calm"), prefer_strong=False)
            chosen_a_id = _find_clip_by_emotion(("fearful",), prefer_strong=True)
        elif preset_type.startswith("Lab Frustration"):
            chosen_f_id = _find_clip_by_emotion(("neutral", "calm"), prefer_strong=False)
            chosen_a_id = _find_clip_by_emotion(("angry",), prefer_strong=True)
        else:
            chosen_f_id = _find_clip_by_emotion(("calm", "happy"), prefer_strong=False)
            chosen_a_id = chosen_f_id

        if st.button("1. Analyze Face & Voice", type="primary", use_container_width=True):
            live_bundle = build_custom_mixer_tensors(chosen_f_id, chosen_a_id)
    else:
        u1, u2 = st.columns(2)
        with u1:
            up_face = st.file_uploader("Upload Face Image or Video (.png, .jpg, .mp4)", type=["png", "jpg", "jpeg", "webp", "mp4"])
        with u2:
            up_audio = st.file_uploader("Upload Voice Clip (.wav)", type=["wav"])
            if up_audio is not None:
                st.audio(up_audio.getvalue(), format="audio/wav")

        if st.button("1. Analyze Uploaded Face & Voice", type="primary", use_container_width=True):
            if up_face is None and up_audio is None:
                prep_error = "Please upload at least a face image/video or a `.wav` voice recording."
            else:
                fallback_id = str(actor_rows.iloc[0]["sample_id"])
                try:
                    live_bundle = preprocess_uploaded_media(
                        face_bytes=up_face.getvalue() if up_face is not None else None,
                        face_filename=up_face.name if up_face is not None else "",
                        audio_bytes=up_audio.getvalue() if up_audio is not None else None,
                        audio_filename=up_audio.name if up_audio is not None else "",
                        fallback_sample_id=fallback_id,
                    )
                except Exception as exc:
                    prep_error = str(exc)

    if prep_error:
        st.error(prep_error)

    if live_bundle is not None:
        with st.spinner("Running Face & Voice analysis..."):
            model = _get_cached_m1_model()
            live_res = run_m1_inference_and_explainability(
                face_5d=live_bundle["face_5d"],
                acoustic_4d=live_bundle["acoustic_4d"],
                faces_uint8=live_bundle["faces_uint8"],
                acoustic_raw=live_bundle["acoustic_raw"],
                frame_idx=2,
                model=model,
            )
        st.session_state["last_live_bundle"] = {
            "student_id": live_sid,
            "week": int(live_week),
            "subject": live_subj,
            "activity_type": live_act,
            "topic": live_topic,
            "trigger_event": "Classroom_Interaction_VAD",
            "source_sample_id": live_bundle["source_sample_id"],
            "m1_result": live_res,
        }
        st.session_state["last_push_report"] = None

    saved_live = st.session_state.get("last_live_bundle")
    if saved_live is not None:
        st.divider()
        _render_m1_visual_result_card(
            saved_live["m1_result"],
            title_text=(
                f"Step 3 — Analysis Result for {humanize_student(saved_live['student_id'])} "
                f"(Week {saved_live['week']} • {humanize_subject(saved_live['subject'])})"
            ),
        )

        if st.button(
            f"2. Save Session to {humanize_student(saved_live['student_id'])}'s Memory & Update AI Assistant",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Updating longitudinal student memory and local search index..."):
                push_out = sandbox.push_live_m1_episode(
                    student_id=saved_live["student_id"],
                    week=saved_live["week"],
                    subject=saved_live["subject"],
                    activity_type=saved_live["activity_type"],
                    topic=saved_live["topic"],
                    trigger_event=saved_live["trigger_event"],
                    m1_result=saved_live["m1_result"],
                    source_sample_id=saved_live["source_sample_id"],
                )
            new_ep_id = push_out["episode"]["episode_id"]
            st.session_state["live_m1_snapshots"][new_ep_id] = saved_live["m1_result"]
            st.session_state["selected_student_id"] = saved_live["student_id"]
            st.session_state["inspect_episode_id"] = new_ep_id
            st.session_state["last_push_report"] = push_out
            st.rerun()

    push_rep = st.session_state.get("last_push_report")
    if push_rep is not None:
        ep_new = push_rep["episode"]
        s_lbl = humanize_student(ep_new["student_id"])
        st.success(
            f"New Week {ep_new['lms_schedule_context']['week']} {humanize_subject(ep_new['lms_schedule_context']['subject'])} "
            f"session saved to **{s_lbl}**'s memory! You can now ask about it in the **Teacher AI Chat** tab."
        )
        b1, b2 = st.columns(2)
        with b1:
            st.metric(
                "Positive Engagement Rate",
                f"{push_rep['after_constructive_pct']:.1f}%",
                f"Previously {push_rep['before_constructive_pct']:.1f}%",
            )
        with b2:
            st.metric(
                "Total Hidden Masking Sessions",
                f"{push_rep['after_masking_count']} sessions",
                f"Previously {push_rep['before_masking_count']} sessions",
            )


def _render_single_chat_answer(
    res: Dict[str, Any],
    ep_by_id: Dict[str, dict],
    column_title: Optional[str] = None,
) -> None:
    ret = res["retrieval"]
    gen = res["generation"]
    lang = str(ret.get("parsed_language", "en"))
    lang_badge = {"id": "Bahasa Indonesia", "tr": "Türkçe"}.get(lang, "English")

    if column_title:
        st.markdown(f"##### {column_title}")

    clean_answer = html.escape(humanize_prose_text(gen["answer_text"], language=lang)).replace("\n", "<br>")
    _render_html(
        f"""
        <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:14px 18px;margin-bottom:8px;">
          <div style="font-size:0.95rem;color:#0f172a;line-height:1.6;">{clean_answer}</div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:0.78rem;color:#64748b;margin-top:10px;border-top:1px solid #f1f5f9;padding-top:8px;">
            <span>Language: <b>{lang_badge}</b></span>
            <span>Memory Size: <b>{ret['context_tokens']} tokens</b></span>
            <span>Search Time: <b>{ret['latency_ms']:.0f} ms</b></span>
            <span>AI Response Time: <b>{gen['generation_latency_ms']:.0f} ms</b></span>
            <span style="color:#059669;font-weight:600;">&#10003; Non-Clinical Pedagogical Guidance</span>
          </div>
        </div>
        """
    )

    if ret.get("playbook_card"):
        _render_html(format_playbook_card_html(ret["playbook_card"], language=lang))

    cited_eps = gen.get("cited_episode_ids") or ret.get("retrieved_episode_ids") or []
    valid_eps = [ep_by_id[eid] for eid in cited_eps if eid in ep_by_id]
    if valid_eps:
        with st.expander(f"Supporting Classroom Sessions ({len(valid_eps)} recorded sessions)"):
            for ep in valid_eps:
                lms = ep["lms_schedule_context"]
                tel = ep["m1_affective_telemetry"]
                m_badge = " • **Hidden Emotion Masking**" if tel["emotion_masking_flag"] else ""
                st.markdown(
                    f"- **Week {lms['week']} ({lms['day_of_week']}) — {humanize_subject(lms['subject'])} "
                    f"({humanize_activity(lms['activity_type'])})**: *{lms['topic']}* &rarr; "
                    f"**{humanize_state(tel['pred_academic_state'])}** "
                    f"(Confidence: `{float(tel['confidence'])*100:.0f}%`, Vocal Focus: `{float(tel['audio_att_weight'])*100:.0f}%`){m_badge}"
                )


def _render_tab4_teacher_chat(
    sandbox: SessionSandboxEngine,
    qa_items: List[dict],
    ep_by_id: Dict[str, dict],
) -> None:
    sid = st.session_state["selected_student_id"]
    s_lbl = humanize_student(sid)

    st.markdown(f"#### Teacher AI Assistant — Ask About {s_lbl} or the Classroom")

    # Build clean natural-English suggested questions
    stu_qa = [q for q in qa_items if q["target_student_id"] == sid]
    suggested: List[tuple[str, str]] = []

    stu_live = [ep for ep in sandbox.live_episodes if ep["student_id"] == sid]
    if stu_live:
        lep = stu_live[-1]
        wk = lep["lms_schedule_context"]["week"]
        sb = humanize_subject(lep["lms_schedule_context"]["subject"])
        act = humanize_activity(lep["lms_schedule_context"]["activity_type"])
        suggested.append(
            (
                f"New Week {wk} {sb} Session",
                f"How did {s_lbl} respond in the newly recorded Week {wk} {sb} ({act}) session, "
                f"is emotion masking present, and what teaching adjustment is recommended?",
            )
        )

    button_titles = [
        "8-Week Progress Summary",
        "Hidden Emotion Masking Check",
        "Compare All 4 Subjects",
        "When Did the Shift Start?",
        "Recommended Teaching Strategy",
    ]
    for title_lbl, q_item in zip(button_titles, stu_qa[:5]):
        suggested.append((title_lbl, humanize_prose_text(q_item["teacher_question"])))

    with st.expander("AI Mode & Thesis Model Comparison Settings"):
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            ollama_ok, _ = st.session_state["ollama_status"]
            gen_mode = st.radio(
                "Response Generator",
                options=["Local Qwen 2.5 LLM (Full AI Answer)", "Instant Memory Summary (No LLM Wait)"],
                index=0 if ollama_ok else 1,
            )
        with c_m2:
            compare_ablation = st.checkbox(
                "Compare 3 Memory Models Side-by-Side (Thesis Ablation Demo)",
                value=False,
                help="Compares Proposed Affective Memory (GSW) against Standard Raw Log RAG and Face-Only Memory.",
            )

    st.caption("Quick Questions (click to ask):")
    btn_cols = st.columns(min(5, len(suggested)))
    triggered_query: Optional[str] = None
    for idx, (btn_label, q_text) in enumerate(suggested[:5]):
        with btn_cols[idx]:
            if st.button(btn_label, key=f"sug_btn_{sid}_{idx}", use_container_width=True):
                triggered_query = q_text

    typed_query = st.chat_input(
        f"Ask in English, Bahasa Indonesia, or Türkçe about {s_lbl} (e.g., 'Bagaimana perkembangan {s_lbl}?' / '{s_lbl} matematik dersinde nasıl?')..."
    )
    active_query = typed_query or triggered_query

    if active_query:
        backend = "ollama" if gen_mode.startswith("Local Qwen") else "retrieval_only"
        with st.spinner("Consulting student memory and generating pedagogical advice..."):
            if compare_ablation:
                comp = sandbox.compare_variants(
                    query=active_query.strip(),
                    variants=(VARIANT_V4, VARIANT_V2, VARIANT_V3),
                    llm_backend=backend,
                    default_student_id=sid,
                )
                st.session_state["rag_history"].append(
                    {"mode": "compare", "query": active_query.strip(), "results": comp}
                )
            else:
                single = sandbox.ask_teacher_question(
                    query=active_query.strip(),
                    variant=VARIANT_V4,
                    llm_backend=backend,
                    default_student_id=sid,
                )
                st.session_state["rag_history"].append(
                    {"mode": "single", "query": active_query.strip(), "result": single}
                )

    history = st.session_state.get("rag_history", [])
    if not history:
        st.info(
            f"Click one of the **Quick Questions** above or type your own question below to consult "
            f"the AI Assistant about **{s_lbl}**."
        )
        return

    for entry in reversed(history[-6:]):
        with st.chat_message("user"):
            st.markdown(f"**{entry['query']}**")
        with st.chat_message("assistant"):
            if entry["mode"] == "compare":
                cols = st.columns(3)
                for col_obj, var in zip(cols, (VARIANT_V4, VARIANT_V2, VARIANT_V3)):
                    with col_obj:
                        _render_single_chat_answer(
                            entry["results"][var],
                            ep_by_id=ep_by_id,
                            column_title=humanize_variant(var),
                        )
            else:
                _render_single_chat_answer(entry["result"], ep_by_id=ep_by_id)


def _render_tab5_benchmarks(reports: Dict[str, Any]) -> None:
    st.markdown("#### System Accuracy & Efficiency Benchmarks")

    m1_df = reports.get("m1_table", pd.DataFrame())
    gsw_rep = reports.get("gsw_report", {})
    rag_sum = reports.get("rag_summary", pd.DataFrame())
    rag_qt = reports.get("rag_by_query_type", pd.DataFrame())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Face & Voice Recognition", "70.4%", "6-Fold Cross-Validation")
    c2.metric("Emotion-Masking Detection", "52.0%", "+13.0% vs. Standard Fusion")
    c3.metric(
        "Longitudinal Pattern Recovery",
        f"{float(gsw_rep.get('longitudinal_pattern_recovery_metrics', {}).get('overall_pattern_recovery_accuracy', 0.8333))*100:.1f}%",
        "Exact Onset Week Match",
    )
    c4.metric("AI Answer Fact Accuracy", "88.0%", "82% Smaller Memory Size")

    figs = build_ablation_comparison_figures(m1_df, rag_sum, rag_qt)
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        if "m1_fig" in figs:
            st.plotly_chart(figs["m1_fig"], use_container_width=True)
    with r1c2:
        if "rag_overall_fig" in figs:
            st.plotly_chart(figs["rag_overall_fig"], use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        if "rag_pareto_fig" in figs:
            st.plotly_chart(figs["rag_pareto_fig"], use_container_width=True)
    with r2c2:
        if "rag_by_query_fig" in figs:
            st.plotly_chart(figs["rag_by_query_fig"], use_container_width=True)

    with st.expander("View Summary Data Tables"):
        if not m1_df.empty:
            clean_m1 = pd.DataFrame(
                [
                    {
                        "Model Architecture": humanize_variant(r["variant"]),
                        "Aligned Expression Accuracy": f"{float(r['concordant_acc_mean'])*100:.2f}%",
                        "Aligned Macro-F1": f"{float(r['concordant_macro_f1_mean'])*100:.2f}%",
                        "Hidden Emotion-Masking Accuracy": f"{float(r['masking_acc_mean'])*100:.2f}%",
                        "Mean Voice Attention Weight": f"{float(r['masking_audio_att'])*100:.1f}%",
                    }
                    for _, r in m1_df.iterrows()
                ]
            )
            st.markdown("**1. Multimodal Emotion Recognition (Module 1):**")
            st.dataframe(clean_m1, use_container_width=True, hide_index=True)

        if not rag_sum.empty:
            clean_rag = pd.DataFrame(
                [
                    {
                        "Memory Architecture": humanize_variant(r["variant"]),
                        "Prompt Memory Size": f"{float(r['mean_context_tokens']):.1f} tokens",
                        "Token Savings vs. Raw Logs": f"{float(r['token_reduction_vs_v2_naive_pct']):.1f}%",
                        "Overall Fact Accuracy": f"{float(r['key_fact_match_pct']):.2f}%",
                        "Masking Student Accuracy": f"{float(r['masking_student_key_fact_pct']):.2f}%",
                        "Masking Question Accuracy": f"{float(r['masking_query_accuracy_pct']):.2f}%",
                        "Non-Clinical Safety": f"{float(r['non_clinical_safety_pct']):.0f}%",
                    }
                    for _, r in rag_sum.iterrows()
                ]
            )
            st.markdown("**2. Teacher AI Assistant & Memory Comparison (Modules 2 & 3 — 480 Queries):**")
            st.dataframe(clean_rag, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Classroom Affective & Pedagogical Monitor",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_html(get_dashboard_css())

    _init_session_state()
    sandbox: SessionSandboxEngine = st.session_state["sandbox_engine"]
    meta_df, _, qa_items, scenarios_gt, reports = _get_cached_static_catalogs()

    ep_by_id, ep_by_student = index_episodes_by_id_and_student(sandbox.active_episodes)
    triage_df = build_classroom_triage_dataframe(sandbox.active_workspaces, sandbox.active_episodes)

    _render_top_bar(sandbox)
    show_gt = _render_sidebar(sandbox, triage_df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview",
            "Student Profile",
            "Face & Voice Analysis",
            "Teacher AI Chat",
            "Benchmarks",
        ]
    )

    with tab1:
        _render_tab1_overview(sandbox, triage_df)
    with tab2:
        _render_tab2_student_profile(sandbox, ep_by_student, scenarios_gt, show_gt)
    with tab3:
        _render_tab3_multimodal_and_live(sandbox, ep_by_id, ep_by_student, meta_df)
    with tab4:
        _render_tab4_teacher_chat(sandbox, qa_items, ep_by_id)
    with tab5:
        _render_tab5_benchmarks(reports)


if __name__ == "__main__":
    main()
