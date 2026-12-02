"""Headless Integrity, M1 Grad-CAM, Sandbox Isolation & Non-Clinical Verification for Phase 6 (M4).

Executes cleanly without launching Streamlit or downloading remote weights, testing:
  1. Syntax compilation (`py_compile`) across all `src/dashboard/*.py` modules.
  2. Canonical local data loaders (`768` episodes, `24` GSW workspaces, `120` QA items, Dataset v2).
  3. M1 Fold-0 CPU inference, Dual Grad-CAM `(224, 224)` heatmaps, Cross-Modal Mixer,
     and raw image upload preprocessing.
  4. In-memory `SessionSandboxEngine` lifecycle: Push live Week-9 episode -> M2 Reconciler
     -> M3 RAM vector index update -> V4/V2/V3 mock/retrieval Q&A -> Sandbox reset,
     proving zero mutation to canonical disk files under `data/local_memory/`.
  5. 100% Non-Clinical Safety validation across playbook cards and generated outputs.

Usage:
    python -m src.dashboard.verify_phase6 --smoke-test
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import hashlib
import io
import json
import py_compile
import time
import wave
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR, PROCESSED_V2_DIR
from src.dashboard.data_loader import (
    build_class_weekly_heatmap_matrices,
    build_classroom_triage_dataframe,
    index_episodes_by_id_and_student,
    load_canonical_episodes,
    load_canonical_gsw_workspaces,
    load_episode_vectors_256d,
    load_operator_nodes,
    load_processed_v2_catalog,
    load_qa_benchmark,
    load_thesis_benchmark_reports,
)
from src.dashboard.m1_live import (
    build_custom_mixer_tensors,
    load_m1_fold0_model,
    preprocess_uploaded_media,
    resolve_sample_tensors,
    run_m1_inference_and_explainability,
)
from src.dashboard.sandbox_engine import SessionSandboxEngine
from src.dashboard.ui_components import (
    build_ablation_comparison_figures,
    build_class_heatmap_figure,
    build_m1_probabilities_figure,
    build_natural_student_narrative,
    build_natural_subject_card,
    build_student_longitudinal_figure,
    build_token_trajectory_figure,
    format_episode_option_label,
    format_playbook_card_html,
    humanize_prose_text,
)
from src.m3_rag.pedagogical_kb import PLAYBOOK_CARDS, check_non_clinical_safety
from src.m3_rag.retriever import VARIANT_V2, VARIANT_V3, VARIANT_V4, parse_teacher_query


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_phase6_smoke_test() -> dict:
    """Run complete headless verification of Module 4 dashboard pipeline."""
    t0 = time.perf_counter()

    # 1. Syntax check across all src/dashboard/*.py files
    dash_dir = Path(__file__).resolve().parent
    compiled_files = []
    for py_path in sorted(dash_dir.glob("*.py")):
        py_compile.compile(str(py_path), doraise=True)
        compiled_files.append(py_path.name)

    # 2. Canonical data loaders & triage/heatmap builders
    episodes = load_canonical_episodes()
    vecs_256 = load_episode_vectors_256d()
    workspaces = load_canonical_gsw_workspaces()
    nodes = load_operator_nodes()
    qa_items = load_qa_benchmark()
    meta_df, mask_df, norm_stats = load_processed_v2_catalog(PROCESSED_V2_DIR)
    reports = load_thesis_benchmark_reports(EXPERIMENTS_DIR)

    assert len(episodes) == 768, f"Expected 768 canonical episodes, got {len(episodes)}"
    assert vecs_256.shape == (768, 256), f"Expected (768, 256), got {vecs_256.shape}"
    assert len(workspaces) == 24, f"Expected 24 workspaces, got {len(workspaces)}"
    assert len(nodes) == 768, f"Expected 768 operator nodes, got {len(nodes)}"
    assert len(qa_items) == 120, f"Expected 120 QA items, got {len(qa_items)}"
    assert len(meta_df) == 1440, f"Expected 1440 Dataset v2 rows, got {len(meta_df)}"
    assert len(mask_df) == 768, f"Expected 768 masking pairs, got {len(mask_df)}"
    assert "0" in norm_stats["folds"], "Missing Fold-0 stats"
    assert not reports["m1_table"].empty and not reports["rag_summary"].empty

    ep_by_id, ep_by_student = index_episodes_by_id_and_student(episodes)
    assert "EP_S01_W03_D1_MATH" in ep_by_id
    assert len(ep_by_student["Student_01"]) == 32

    triage_df = build_classroom_triage_dataframe(workspaces, episodes)
    assert len(triage_df) == 24
    sev_df, hover_df, mask_mat = build_class_weekly_heatmap_matrices(episodes)
    assert sev_df.shape == (24, 8) and hover_df.shape == (24, 8) and mask_mat.shape == (24, 8)

    # 3. Load Fold-0 M1 model on CPU & run Dual Grad-CAM on real masking episode
    model = load_m1_fold0_model(device="cpu")
    target_ep = ep_by_id["EP_S01_W03_D1_MATH"]
    sample_bundle = resolve_sample_tensors(str(target_ep["m1_affective_telemetry"]["source_sample_id"]))
    assert sample_bundle["is_strict_fold0_unseen_test_actor"] is True

    ep_m1 = run_m1_inference_and_explainability(
        face_5d=sample_bundle["face_5d"],
        acoustic_4d=sample_bundle["acoustic_4d"],
        faces_uint8=sample_bundle["faces_uint8"],
        acoustic_raw=sample_bundle["acoustic_raw"],
        frame_idx=2,
        model=model,
    )
    assert ep_m1["cam_face"].shape == (224, 224) and not np.isnan(ep_m1["cam_face"]).any()
    assert ep_m1["cam_audio"].shape == (224, 224) and not np.isnan(ep_m1["cam_audio"]).any()
    assert ep_m1["gate_map"].shape == (224, 224) and not np.isnan(ep_m1["gate_map"]).any()
    assert abs(float(sum(ep_m1["probabilities"])) - 1.0) < 1e-2
    vec_norm = float(np.linalg.norm(np.asarray(ep_m1["affective_state_vector"], dtype=np.float32)))
    assert abs(vec_norm - 1.0) < 1e-2, f"Expected unit L2 norm 256-d vector, got {vec_norm}"
    assert ep_m1["panel_png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"

    # 4. Verify Cross-Modal Mixer & raw image upload fallback pipeline
    a1_neutral = str(meta_df[(meta_df["actor_id"] == 1) & (meta_df["emotion_raw"] == "neutral")].iloc[0]["sample_id"])
    a1_fearful = str(meta_df[(meta_df["actor_id"] == 1) & (meta_df["emotion_raw"] == "fearful")].iloc[0]["sample_id"])
    mixer_bundle = build_custom_mixer_tensors(a1_neutral, a1_fearful)
    mixer_m1 = run_m1_inference_and_explainability(
        face_5d=mixer_bundle["face_5d"],
        acoustic_4d=mixer_bundle["acoustic_4d"],
        faces_uint8=mixer_bundle["faces_uint8"],
        acoustic_raw=mixer_bundle["acoustic_raw"],
        frame_idx=2,
        model=model,
    )
    assert mixer_m1["panel_png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"

    dummy_img_buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(120, 145, 170)).save(dummy_img_buf, format="PNG")

    # Also test raw .wav upload through librosa extraction + M1 + Grad-CAM
    wav_buf = io.BytesIO()
    sr = 16000
    t_axis = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_axis) * 32767.0).astype(np.int16)
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    upload_bundle = preprocess_uploaded_media(
        face_bytes=dummy_img_buf.getvalue(),
        face_filename="student_check.png",
        audio_bytes=wav_buf.getvalue(),
        audio_filename="student_check.wav",
        fallback_sample_id=a1_fearful,
    )
    assert upload_bundle["faces_uint8"].shape == (5, 224, 224, 3)
    assert tuple(upload_bundle["face_5d"].shape) == (1, 5, 3, 224, 224)
    assert upload_bundle["acoustic_raw"].shape == (3, 224, 224)
    assert tuple(upload_bundle["acoustic_4d"].shape) == (1, 3, 224, 224)
    assert upload_bundle["preprocessing_info"]["audio_method"] == "librosa_wav"

    upload_m1 = run_m1_inference_and_explainability(
        face_5d=upload_bundle["face_5d"],
        acoustic_4d=upload_bundle["acoustic_4d"],
        faces_uint8=upload_bundle["faces_uint8"],
        acoustic_raw=upload_bundle["acoustic_raw"],
        frame_idx=2,
        model=model,
    )
    assert upload_m1["panel_png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"

    # 4b. Verify all interactive Plotly figure builders cleanly
    fig_hm = build_class_heatmap_figure(sev_df, hover_df, mask_mat)
    fig_long = build_student_longitudinal_figure(ep_by_student["Student_01"], "Student_01")
    fig_prob = build_m1_probabilities_figure(ep_m1["probabilities"])
    fig_tok = build_token_trajectory_figure(
        workspaces["Student_01"].get("weekly_token_trajectory", []), "Student_01"
    )
    ab_figs = build_ablation_comparison_figures(
        reports["m1_table"], reports["rag_summary"], reports["rag_by_query_type"]
    )
    assert len(fig_hm.data) > 0 and len(fig_long.data) > 0
    assert len(fig_prob.data) > 0 and len(fig_tok.data) > 0
    assert set(ab_figs.keys()) == {"m1_fig", "rag_overall_fig", "rag_pareto_fig", "rag_by_query_fig"}

    # 5. Snapshot canonical disk checksums & verify SessionSandboxEngine RAM isolation
    protected_files = [
        LOCAL_MEMORY_DIR / "1_raw_episodes" / "daily_classroom_episodes.jsonl",
        LOCAL_MEMORY_DIR / "2_gsw_workspaces" / "student_gsw_workspaces.json",
        LOCAL_MEMORY_DIR / "3_local_rag_index" / "gsw_affective_meta.jsonl",
    ]
    hashes_before = {str(p): _sha256_file(p) for p in protected_files}

    sandbox = SessionSandboxEngine()
    assert len(sandbox.active_episodes) == 768

    push_res = sandbox.push_live_m1_episode(
        student_id="Student_01",
        week=9,
        subject="Mathematics",
        activity_type="Pop_Quiz",
        topic="Quadratic Systems Formative Check-in",
        trigger_event="Oral_Quiz_Answer_VAD",
        m1_result=mixer_m1,
        source_sample_id=mixer_bundle["source_sample_id"],
    )
    new_ep_id = push_res["episode"]["episode_id"]
    assert len(sandbox.active_episodes) == 769
    assert sandbox.active_workspaces["Student_01"]["last_reconciled_week"] == 9
    assert new_ep_id in sandbox.active_workspaces["Student_01"]["entity_specific_summary"]

    # Query sandbox across V4, V2, and V3 offline
    comp_res = sandbox.compare_variants(
        query="How has Student_01 responded in Mathematics through Week 9, and is emotion masking present?",
        variants=(VARIANT_V4, VARIANT_V2, VARIANT_V3),
        llm_backend="mock_smoke",
    )
    for var_name, out in comp_res.items():
        ok_ans, fl_ans = check_non_clinical_safety(out["generation"]["answer_text"])
        ok_ctx, fl_ctx = check_non_clinical_safety(out["retrieval"]["context_text"])
        assert ok_ans and ok_ctx, f"Non-clinical check failed on {var_name}: {fl_ans + fl_ctx}"

    assert new_ep_id in comp_res[VARIANT_V4]["retrieval"]["retrieved_episode_ids"], (
        f"Expected newly pushed {new_ep_id} to be indexed & retrieved by V4!"
    )

    prev_res = sandbox.ask_teacher_question(
        query="What pedagogical support should the teacher apply for Student_01?",
        variant=VARIANT_V4,
        llm_backend="retrieval_only",
    )
    ok_prev, fl_prev = check_non_clinical_safety(prev_res["generation"]["answer_text"])
    assert ok_prev, f"Non-clinical check failed on retrieval_only preview: {fl_prev}"
    assert prev_res["retrieval"]["parsed_language"] == "en"

    # Verify Indonesian ('id') and Turkish ('tr') query parsing & language-matched answers
    id_res = sandbox.ask_teacher_question(
        query="Bagaimana perkembangan Siswa 01 di pelajaran Matematika dan apa saran strategi pengajarannya?",
        variant=VARIANT_V4,
        llm_backend="retrieval_only",
    )
    assert id_res["retrieval"]["parsed_language"] == "id"
    assert id_res["retrieval"]["parsed_student_id"] == "Student_01"
    assert id_res["retrieval"]["parsed_subject"] == "Mathematics"
    assert "Siswa 01" in id_res["generation"]["answer_text"]
    assert check_non_clinical_safety(id_res["generation"]["answer_text"])[0]

    tr_res = sandbox.ask_teacher_question(
        query="Öğrenci 03 fen dersinde duygu maskeleme gösteriyor mu ve hangi pedagojik strateji önerilir?",
        variant=VARIANT_V4,
        llm_backend="retrieval_only",
    )
    assert tr_res["retrieval"]["parsed_language"] == "tr"
    assert tr_res["retrieval"]["parsed_student_id"] == "Student_03"
    assert tr_res["retrieval"]["parsed_subject"] == "Science"
    assert "Öğrenci 03" in tr_res["generation"]["answer_text"]
    assert check_non_clinical_safety(tr_res["generation"]["answer_text"])[0]

    # Verify default_student_id fallback when student number is omitted in follow-up chat
    followup_id = parse_teacher_query(
        "Apakah dia menyembunyikan emosi saat kuis matematika?",
        default_student_id="Student_05",
    )
    assert followup_id.student_id == "Student_05" and followup_id.language == "id"
    followup_tr = parse_teacher_query(
        "Bu öğrenci matematik dersinde duygu maskeleme yapıyor mu?",
        default_student_id="Student_02",
    )
    assert followup_tr.student_id == "Student_02" and followup_tr.language == "tr"

    # Verify reset restores exact 768 canonical state
    sandbox.reset_sandbox()
    assert len(sandbox.active_episodes) == 768
    assert sandbox.active_workspaces["Student_01"]["last_reconciled_week"] == 8

    # Verify 100% immutability of canonical local memory files on disk
    hashes_after = {str(p): _sha256_file(p) for p in protected_files}
    assert hashes_before == hashes_after, "Canonical disk files under data/local_memory/ changed!"

    # Verify non-clinical safety of formatted UI Playbook HTML & natural student narratives
    for card in PLAYBOOK_CARDS.values():
        for lang_code in ("en", "id", "tr"):
            card_html = format_playbook_card_html(card.to_dict(), language=lang_code)
            ok_pb, fl_pb = check_non_clinical_safety(card_html)
            assert ok_pb, f"Playbook HTML safety check flagged {card.card_id} ({lang_code}): {fl_pb}"
            assert "_" not in card_html, f"Found raw underscore token in Playbook HTML ({lang_code}): {card_html}"

    for sid, ws_item in workspaces.items():
        narrative = build_natural_student_narrative(ws_item)
        ok_nar, fl_nar = check_non_clinical_safety(narrative)
        assert ok_nar, f"Narrative safety check flagged {sid}: {fl_nar}"
        assert "_" not in narrative, f"Raw snake_case token leaked into {sid} narrative: {narrative}"
        for subj in ("Mathematics", "Science", "English_Language", "History"):
            sc = build_natural_subject_card(ws_item, subj)
            assert "_" not in sc["description"] and "_" not in sc["subject_label"]

    sample_ep_label = format_episode_option_label(target_ep)
    assert "_" not in sample_ep_label, f"Raw underscore leaked into episode dropdown label: {sample_ep_label}"
    assert "_" not in humanize_prose_text("Student_01 had Anxious_Stressed during Pop_Quiz in English_Language.")

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "status": "PASSED_ALL_PHASE6_DASHBOARD_CHECKS",
        "elapsed_sec": elapsed,
        "compiled_modules": compiled_files,
        "canonical_episodes": len(episodes),
        "canonical_gsw_workspaces": len(workspaces),
        "m1_fold0_episode_pred": ep_m1["academic_affect_state"],
        "m1_fold0_episode_w_audio": ep_m1["audio_attention_weight"],
        "mixer_masking_pred": mixer_m1["academic_affect_state"],
        "mixer_masking_w_audio": mixer_m1["audio_attention_weight"],
        "sandbox_live_ep_id": new_ep_id,
        "sandbox_v4_tokens_after_push": comp_res[VARIANT_V4]["retrieval"]["context_tokens"],
        "sandbox_v2_tokens_after_push": comp_res[VARIANT_V2]["retrieval"]["context_tokens"],
        "canonical_disk_untouched": True,
        "non_clinical_safety_pct": 100.0,
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Module 4 Teacher Dashboard headless pipeline.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run lightweight headless end-to-end verification of M4 dashboard components.",
    )
    args = parser.parse_args()
    if args.smoke_test or True:
        run_phase6_smoke_test()


if __name__ == "__main__":
    main()
