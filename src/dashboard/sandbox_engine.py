"""In-Memory Session Sandbox Engine for Module 4 (Live M1 -> M2 GSW -> M3 Local RAG).

Connects live M1 predictions (`cvt_mscam_fusion_fold0.pt`) into incremental M2
Neocortical Operator & Hippocampal Reconciler memory updates, and overlays updated
GSW summaries and naive raw chunks onto `LocalAffectiveRAGRetriever` strictly in RAM.

Canonical thesis artifacts under `data/local_memory/` are NEVER overwritten by live
dashboard interactions; teachers can reset to the clean canonical state at any time.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.dashboard.data_loader import (
    load_canonical_episodes,
    load_canonical_gsw_workspaces,
    load_episode_vectors_256d,
    load_operator_nodes,
)
from src.m2_gsw.operator import (
    NeocorticalOperator,
    SemanticEventNode,
    SemanticRoles,
    SpatioTemporalCoords,
    count_tokens_deterministic,
)
from src.m2_gsw.reconciler import HippocampalReconciler
from src.m3_rag.generator import (
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_URL,
    GenerationResult,
    PedagogicalRAGGenerator,
)
from src.m3_rag.index_builder import LocalVectorIndex
from src.m3_rag.pedagogical_kb import check_non_clinical_safety
from src.m3_rag.retriever import (
    EPISODE_ID_RE,
    VARIANT_V2,
    VARIANT_V3,
    VARIANT_V4,
    LocalAffectiveRAGRetriever,
    RetrievalResult,
)

SUBJECT_SCHEDULE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "Mathematics": {
        "day_index": 1,
        "day_of_week": "Monday",
        "session_window": "08:30-09:30",
        "trigger_timestamp": "08:54:12",
        "location": "Classroom_2A",
        "short_code": "MATH",
    },
    "Science": {
        "day_index": 2,
        "day_of_week": "Tuesday",
        "session_window": "10:00-11:00",
        "trigger_timestamp": "10:28:40",
        "location": "Science_Lab_1B",
        "short_code": "SCI",
    },
    "English_Language": {
        "day_index": 3,
        "day_of_week": "Wednesday",
        "session_window": "11:15-12:15",
        "trigger_timestamp": "11:39:05",
        "location": "Language_Studio_2B",
        "short_code": "ENG",
    },
    "History": {
        "day_index": 4,
        "day_of_week": "Thursday",
        "session_window": "13:30-14:30",
        "trigger_timestamp": "14:06:30",
        "location": "Classroom_2A",
        "short_code": "HIST",
    },
}

TERM_START_MONDAY: date = date(2026, 9, 7)


def node_from_dict(record: dict) -> SemanticEventNode:
    """Reconstruct an immutable `SemanticEventNode` dataclass from JSONL dict."""
    return SemanticEventNode(
        node_id=str(record["node_id"]),
        episode_id=str(record["episode_id"]),
        actor_entity=str(record["actor_entity"]),
        actor_id=int(record["actor_id"]),
        gender=str(record["gender"]),
        semantic_roles=SemanticRoles(**record["semantic_roles"]),
        spatio_temporal_coords=SpatioTemporalCoords(**record["spatio_temporal_coords"]),
        vector_row_index=int(record["vector_row_index"]),
        raw_chunk_text=str(record["raw_chunk_text"]),
        raw_chunk_tokens=int(record["raw_chunk_tokens"]),
    )


def _rebuild_faiss_in_memory(idx_obj: LocalVectorIndex) -> None:
    """Rebuild an in-memory `faiss.IndexFlatIP` cleanly when vectors are overlaid."""
    if idx_obj.vectors is None or idx_obj.faiss_index is None:
        return
    try:
        import faiss

        vecs = np.ascontiguousarray(idx_obj.vectors, dtype=np.float32)
        new_index = faiss.IndexFlatIP(vecs.shape[1])
        new_index.add(vecs)
        idx_obj.faiss_index = new_index
    except ImportError:
        idx_obj.faiss_index = None


def _synthesize_retrieval_only_answer(
    ret: RetrievalResult,
    note_prefix: str,
    workspaces: Optional[Dict[str, dict]] = None,
) -> str:
    """Build an auditable non-clinical summary in the teacher's query language (EN / ID / TR)."""
    from src.dashboard.ui_components import PLAYBOOK_LOCALIZATIONS, humanize_prose_text

    lang = getattr(ret, "parsed_language", "en")
    sid = ret.parsed_student_id
    ws = (workspaces or {}).get(sid, {}) if sid else {}
    pats = ws.get("consolidated_recurring_patterns", [])
    c_pct = float(ws.get("constructive_episode_ratio", 0.85)) * 100.0
    m_cnt = int(ws.get("total_emotion_masking_episodes", 0))
    ev_str = f" [Evidence: {', '.join(ret.retrieved_episode_ids[:3])}]" if ret.retrieved_episode_ids else ""

    if lang == "id":
        if sid and pats:
            p0 = pats[0]
            ans = (
                f"Berdasarkan memori longitudinal Minggu 1–{ws.get('last_reconciled_week', 8)}, {sid} menunjukkan "
                f"keterlibatan positif sebesar {c_pct:.0f}% secara keseluruhan, namun mengalami pola berulang "
                f"{p0['dominant_affect_state']} pada mata pelajaran {p0['subject']} ({', '.join(p0['trigger_activities'])}) "
                f"mulai Minggu {p0['onset_week']} hingga Minggu {p0['last_active_week']} dengan {m_cnt} sesi emotion masking "
                f"(wajah tampak tenang namun suara menunjukkan ketegangan){ev_str}."
            )
        elif sid:
            ans = (
                f"Selama Minggu 1–{ws.get('last_reconciled_week', 8)}, {sid} mempertahankan keterlibatan positif "
                f"yang stabil ({c_pct:.0f}% sesi konstruktif) di seluruh mata pelajaran tanpa pola stres berulang{ev_str}."
            )
        else:
            first_lines = " ".join(line.strip() for line in ret.context_text.splitlines() if line.strip())[:320]
            ans = f"Ringkasan memori kelas: {first_lines}{ev_str}"

        if ret.playbook_card:
            cid = str(ret.playbook_card.get("card_id", ""))
            loc = PLAYBOOK_LOCALIZATIONS.get(cid, {}).get("id")
            if loc:
                ans += f" Saran strategi pengajaran ({loc[0]}): {loc[1]}"
        return humanize_prose_text(ans, language="id")

    if lang == "tr":
        if sid and pats:
            p0 = pats[0]
            ans = (
                f"1–{ws.get('last_reconciled_week', 8)}. hafta boylamsal bellek kayıtlarına göre {sid}, "
                f"genel olarak %{c_pct:.0f} olumlu katılım göstermiş; ancak {p0['onset_week']}. haftadan "
                f"{p0['last_active_week']}. haftaya kadar {p0['subject']} dersinde ({', '.join(p0['trigger_activities'])}) "
                f"{m_cnt} duygu maskeleme oturumuyla (sakin yüz ifadesine rağmen gergin ses tonu) tekrarlayan "
                f"{p0['dominant_affect_state']} durumu yaşamıştır{ev_str}."
            )
        elif sid:
            ans = (
                f"1–{ws.get('last_reconciled_week', 8)}. haftalar boyunca {sid}, tüm derslerde tekrarlayan "
                f"bir stres örüntüsü olmaksızın tutarlı ve olumlu bir katılım (%{c_pct:.0f}) sürdürmüştür{ev_str}."
            )
        else:
            first_lines = " ".join(line.strip() for line in ret.context_text.splitlines() if line.strip())[:320]
            ans = f"Sınıf bellek özeti: {first_lines}{ev_str}"

        if ret.playbook_card:
            cid = str(ret.playbook_card.get("card_id", ""))
            loc = PLAYBOOK_LOCALIZATIONS.get(cid, {}).get("tr")
            if loc:
                ans += f" Önerilen öğretim stratejisi ({loc[0]}): {loc[1]}"
        return humanize_prose_text(ans, language="tr")

    first_lines_en = [line.strip() for line in ret.context_text.splitlines() if line.strip()][:3]
    summary_body = " ".join(first_lines_en)
    if ret.playbook_card:
        summary_body += (
            f" Recommended non-clinical pedagogical adjustment ({ret.playbook_card['title']}): "
            f"{ret.playbook_card['strategy_summary']}"
        )
    return (
        f"[{note_prefix}] {summary_body} "
        "(Note: Regular-classroom pedagogical decision-support preview only; "
        "non-clinical and not a clinical diagnosis.)"
    )


class SessionSandboxEngine:
    """Stateful in-memory M2+M3 sandbox allowing live episode ingestion & reset."""

    _schema_version: int = 2

    def __init__(self, retriever: Optional[LocalAffectiveRAGRetriever] = None) -> None:
        self._canon_episodes: List[dict] = load_canonical_episodes()
        self._canon_vectors_256d: np.ndarray = load_episode_vectors_256d()
        self._canon_workspaces: Dict[str, dict] = load_canonical_gsw_workspaces()
        raw_nodes = load_operator_nodes()
        self._canon_nodes_by_student: Dict[str, List[SemanticEventNode]] = defaultdict(list)
        for rec in raw_nodes:
            node = node_from_dict(rec)
            self._canon_nodes_by_student[node.actor_entity].append(node)

        self.retriever: LocalAffectiveRAGRetriever = (
            retriever if retriever is not None else LocalAffectiveRAGRetriever(device="cpu")
        )
        self.operator = NeocorticalOperator()

        # Snapshot canonical retriever structures so `reset_sandbox()` never hits disk again
        self._canon_ret_full_ws = copy.deepcopy(self.retriever.full_workspaces)
        self._canon_ret_centroids = (
            self.retriever.centroids_256d.copy()
            if self.retriever.centroids_256d is not None
            else None
        )
        self._canon_ret_gsw_meta = copy.deepcopy(self.retriever.indexes["gsw_affective"].metadata)
        self._canon_ret_gsw_vecs = (
            self.retriever.indexes["gsw_affective"].vectors.copy()
            if self.retriever.indexes["gsw_affective"].vectors is not None
            else None
        )
        self._canon_ret_naive_meta = copy.deepcopy(self.retriever.indexes["naive_chunks"].metadata)
        self._canon_ret_naive_vecs = (
            self.retriever.indexes["naive_chunks"].vectors.copy()
            if self.retriever.indexes["naive_chunks"].vectors is not None
            else None
        )

        # Initialize mutable active sandbox state
        self.live_episodes: List[dict] = []
        self.live_nodes: List[SemanticEventNode] = []
        self.active_episodes: List[dict] = copy.deepcopy(self._canon_episodes)
        self.active_vectors_256d: np.ndarray = self._canon_vectors_256d.copy()
        self.active_workspaces: Dict[str, dict] = copy.deepcopy(self._canon_workspaces)
        self.active_centroids_256d: Optional[np.ndarray] = (
            self._canon_ret_centroids.copy() if self._canon_ret_centroids is not None else None
        )
        self._active_nodes_by_student: Dict[str, List[SemanticEventNode]] = {
            sid: list(nodes) for sid, nodes in self._canon_nodes_by_student.items()
        }

    def reset_sandbox(self) -> None:
        """Restore canonical 768 episodes, 24 GSW workspaces, and 120/768 FAISS indexes."""
        self.live_episodes = []
        self.live_nodes = []
        self.active_episodes = copy.deepcopy(self._canon_episodes)
        self.active_vectors_256d = self._canon_vectors_256d.copy()
        self.active_workspaces = copy.deepcopy(self._canon_workspaces)
        self.active_centroids_256d = (
            self._canon_ret_centroids.copy() if self._canon_ret_centroids is not None else None
        )
        self._active_nodes_by_student = {
            sid: list(nodes) for sid, nodes in self._canon_nodes_by_student.items()
        }

        self.retriever.full_workspaces = copy.deepcopy(self._canon_ret_full_ws)
        if self._canon_ret_centroids is not None:
            self.retriever.centroids_256d = self._canon_ret_centroids.copy()

        gsw_idx = self.retriever.indexes["gsw_affective"]
        gsw_idx.metadata = copy.deepcopy(self._canon_ret_gsw_meta)
        if self._canon_ret_gsw_vecs is not None:
            gsw_idx.vectors = self._canon_ret_gsw_vecs.copy()
        _rebuild_faiss_in_memory(gsw_idx)

        naive_idx = self.retriever.indexes["naive_chunks"]
        naive_idx.metadata = copy.deepcopy(self._canon_ret_naive_meta)
        if self._canon_ret_naive_vecs is not None:
            naive_idx.vectors = self._canon_ret_naive_vecs.copy()
        _rebuild_faiss_in_memory(naive_idx)

        self._refresh_student_doc_lookup("gsw_affective")
        self._refresh_student_doc_lookup("naive_chunks")

    def _refresh_student_doc_lookup(self, index_name: str) -> None:
        idx_obj = self.retriever.indexes[index_name]
        smap: Dict[str, List[int]] = {}
        for pos, doc in enumerate(idx_obj.metadata):
            sid = str(doc.get("student_id", ""))
            smap.setdefault(sid, []).append(pos)
        self.retriever._doc_indices_by_student[index_name] = smap

    def _allocate_live_episode_id(self, actor_id: int, week: int, day_idx: int, short_code: str) -> str:
        """Allocate unique ID matching `EP_S\\d{2}_W\\d{2}_D\\d+_[A-Z]+` regex cleanly."""
        existing = {str(ep["episode_id"]) for ep in self.active_episodes}
        base = f"EP_S{actor_id:02d}_W{week:02d}_D{day_idx}_{short_code}LIVE"
        if base not in existing:
            return base
        for offset in range(26):
            cand = f"{base}{chr(ord('A') + offset)}"
            if cand not in existing:
                return cand
        return f"{base}EXTRA"

    def push_live_m1_episode(
        self,
        student_id: str,
        week: int,
        subject: str,
        activity_type: str,
        topic: str,
        trigger_event: str,
        m1_result: Dict[str, Any],
        source_sample_id: str = "live_upload",
    ) -> Dict[str, Any]:
        """Push one live M1 result through M2 Operator/Reconciler and update M3 RAM indexes."""
        if student_id not in self.active_workspaces:
            raise KeyError(f"Unknown student_id '{student_id}'. Expected Student_01..Student_24.")
        if subject not in SUBJECT_SCHEDULE_DEFAULTS:
            raise ValueError(f"Unsupported subject '{subject}'.")

        before_ws = copy.deepcopy(self.active_workspaces[student_id])
        actor_id = int(before_ws["actor_id"])
        gender = str(before_ws["gender"])
        fold = (actor_id - 1) // 4

        sched = SUBJECT_SCHEDULE_DEFAULTS[subject]
        day_idx = int(sched["day_index"])
        short_code = str(sched["short_code"])
        ep_id = self._allocate_live_episode_id(actor_id, int(week), day_idx, short_code)
        session_date = (TERM_START_MONDAY + timedelta(weeks=int(week) - 1, days=day_idx - 1)).isoformat()

        pred_state = str(m1_result["academic_affect_state"])
        pred_valence = str(m1_result["valence_group"])
        conf = round(float(m1_result["confidence"]), 4)
        w_audio = round(float(m1_result["audio_attention_weight"]), 4)
        masking_flag = bool(m1_result["emotion_masking_flag"])

        if masking_flag:
            auto_note = (
                f"[Auto-Log Live] Triggered during {trigger_event} in {subject} ({activity_type}: "
                f"'{topic}'). M1 classified state as {pred_state} (conf={conf:.2f}, valence={pred_valence}) "
                f"with Emotion-Masking flag ACTIVE (composed facial appearance vs. stressed vocal prosody, "
                f"MS-CAM audio_gate={w_audio:.2f})."
            )
        else:
            auto_note = (
                f"[Auto-Log Live] Triggered during {trigger_event} in {subject} ({activity_type}: "
                f"'{topic}'). M1 classified state as {pred_state} (conf={conf:.2f}, valence={pred_valence}, "
                f"MS-CAM audio_gate={w_audio:.2f}, Emotion-Masking=Inactive)."
            )

        vec_256 = np.asarray(m1_result["affective_state_vector"], dtype=np.float32).reshape(1, 256)
        new_row_idx = int(self.active_vectors_256d.shape[0])
        self.active_vectors_256d = np.vstack([self.active_vectors_256d, vec_256]).astype(np.float32)

        new_episode = {
            "episode_id": ep_id,
            "vector_row_index": new_row_idx,
            "student_id": student_id,
            "actor_id": actor_id,
            "gender": gender,
            "fold": fold,
            "is_live_sandbox": True,
            "lms_schedule_context": {
                "week": int(week),
                "day_index": day_idx,
                "day_of_week": str(sched["day_of_week"]),
                "date": session_date,
                "session_window": str(sched["session_window"]),
                "trigger_timestamp": str(sched["trigger_timestamp"]),
                "trigger_event": str(trigger_event),
                "location": str(sched["location"]),
                "subject": str(subject),
                "topic": str(topic),
                "activity_type": str(activity_type),
            },
            "m1_affective_telemetry": {
                "source_sample_id": str(source_sample_id),
                "is_masking_clip_source": bool(masking_flag),
                "pred_label_id": int(m1_result["label_id"]),
                "pred_emotion": str(m1_result["emotion_raw"]),
                "pred_academic_state": pred_state,
                "pred_valence_group": pred_valence,
                "confidence": conf,
                "audio_att_weight": w_audio,
                "emotion_masking_flag": masking_flag,
                "probs": [float(x) for x in m1_result["probabilities"]],
                "auto_telemetry_note": auto_note,
            },
        }

        new_node = self.operator.extract_node(new_episode)
        self.live_episodes.append(new_episode)
        self.live_nodes.append(new_node)
        self.active_episodes.append(new_episode)
        self._active_nodes_by_student[student_id].append(new_node)

        # Reconcile all weeks for this student through HippocampalReconciler
        reconciler = HippocampalReconciler()
        stu_nodes = self._active_nodes_by_student[student_id]
        for wk in sorted({n.spatio_temporal_coords.week for n in stu_nodes}):
            wk_nodes = [n for n in stu_nodes if n.spatio_temporal_coords.week == wk]
            reconciler.reconcile_week(
                week=wk,
                week_nodes=wk_nodes,
                episode_vectors=self.active_vectors_256d,
            )

        after_ws = reconciler.workspaces[student_id].to_dict()
        student_live_nodes = [n for n in self.live_nodes if n.actor_entity == student_id]
        live_clauses = []
        for ln in student_live_nodes:
            r = ln.semantic_roles
            c = ln.spatio_temporal_coords
            mask_txt = "Masking ACTIVE" if r.emotion_masking_detected else "Masking Inactive"
            live_clauses.append(
                f"Week {c.week} {c.subject_domain} ({r.activity_type}: '{r.topic_object}'): "
                f"{r.affective_state} (conf={r.confidence:.2f}, audio_gate={r.mscam_audio_gate:.2f}, "
                f"{mask_txt}) [Evidence: {ln.episode_id}]"
            )

        if live_clauses:
            live_note = " Latest Live Sandbox Session(s): " + "; ".join(live_clauses) + "."
            after_ws["entity_specific_summary"] = str(after_ws["entity_specific_summary"]) + live_note
            sum_tok = count_tokens_deterministic(after_ws["entity_specific_summary"])
            after_ws["token_efficiency_stats"]["gsw_entity_summary_tokens"] = float(sum_tok)
            raw_tot = max(1.0, float(after_ws["token_efficiency_stats"]["raw_all_episodes_tokens"]))
            top8_tok = max(1.0, float(after_ws["token_efficiency_stats"]["raw_top8_chunks_tokens"]))
            after_ws["token_efficiency_stats"]["reduction_vs_full_history_pct"] = round(
                100.0 * (1.0 - sum_tok / raw_tot), 2
            )
            after_ws["token_efficiency_stats"]["reduction_vs_top8_raw_rag_pct"] = round(
                100.0 * (1.0 - sum_tok / top8_tok), 2
            )
            for s_key in {n.spatio_temporal_coords.subject_domain for n in student_live_nodes}:
                subj_live = [
                    cl
                    for n, cl in zip(student_live_nodes, live_clauses)
                    if n.spatio_temporal_coords.subject_domain == s_key
                ]
                after_ws["subject_summaries"][s_key] = (
                    str(after_ws["subject_summaries"].get(s_key, ""))
                    + " Live Update: "
                    + "; ".join(subj_live)
                    + "."
                )

        # Build updated GSW docs directly from patched workspace text so summary & cards stay synced
        reconciler.workspaces[student_id].entity_specific_summary = after_ws["entity_specific_summary"]
        reconciler.workspaces[student_id].subject_summaries = after_ws["subject_summaries"]
        reconciler.workspaces[student_id].token_efficiency_stats = after_ws["token_efficiency_stats"]
        updated_docs = reconciler.build_rag_memory_documents()

        self.active_workspaces[student_id] = after_ws
        self.retriever.full_workspaces[student_id] = after_ws
        if (
            self.retriever.centroids_256d is not None
            and student_id in self.retriever.ordered_student_ids
            and student_id in reconciler.student_centroids
        ):
            s_idx = self.retriever.ordered_student_ids.index(student_id)
            self.retriever.centroids_256d[s_idx] = reconciler.student_centroids[student_id]
            if self.active_centroids_256d is not None:
                self.active_centroids_256d[s_idx] = reconciler.student_centroids[student_id]

        # Overlay updated 5 GSW documents in RAM vector index
        gsw_idx = self.retriever.indexes["gsw_affective"]
        doc_by_id = {d["doc_id"]: d for d in updated_docs}
        replace_positions: List[int] = []
        replace_texts: List[str] = []
        for pos, existing_doc in enumerate(gsw_idx.metadata):
            did = str(existing_doc.get("doc_id", ""))
            if did in doc_by_id:
                gsw_idx.metadata[pos] = doc_by_id[did]
                replace_positions.append(pos)
                replace_texts.append(str(doc_by_id[did]["text"]))
        if replace_positions and gsw_idx.vectors is not None:
            new_vecs = self.retriever.embedder.encode_passages(replace_texts)
            for p_idx, vec in zip(replace_positions, new_vecs):
                gsw_idx.vectors[p_idx] = vec
            _rebuild_faiss_in_memory(gsw_idx)

        # Overlay new verbatim raw chunk in RAM naive index
        raw_doc = {
            "chunk_id": f"RAW_{ep_id}",
            "episode_id": ep_id,
            "student_id": student_id,
            "week": int(week),
            "subject": str(subject),
            "activity_type": str(activity_type),
            "affective_state": pred_state,
            "emotion_masking_detected": masking_flag,
            "token_count": int(new_node.raw_chunk_tokens),
            "text": new_node.raw_chunk_text,
        }
        naive_idx = self.retriever.indexes["naive_chunks"]
        naive_idx.metadata.append(raw_doc)
        if naive_idx.vectors is not None:
            raw_vec = self.retriever.embedder.encode_passages([raw_doc["text"]])
            naive_idx.vectors = np.vstack([naive_idx.vectors, raw_vec]).astype(np.float32)
            _rebuild_faiss_in_memory(naive_idx)
        self._refresh_student_doc_lookup("naive_chunks")

        return {
            "episode": new_episode,
            "node": new_node.to_dict(),
            "before_summary": before_ws["entity_specific_summary"],
            "after_summary": after_ws["entity_specific_summary"],
            "after_workspace": after_ws,
            "before_constructive_pct": round(float(before_ws["constructive_episode_ratio"]) * 100.0, 1),
            "after_constructive_pct": round(float(after_ws["constructive_episode_ratio"]) * 100.0, 1),
            "before_masking_count": int(before_ws["total_emotion_masking_episodes"]),
            "after_masking_count": int(after_ws["total_emotion_masking_episodes"]),
        }

    def ask_teacher_question(
        self,
        query: str,
        variant: str = VARIANT_V4,
        llm_backend: str = "ollama",
        model_name: str = DEFAULT_LLM_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        default_student_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute grounded RAG retrieval and pedagogical response generation cleanly."""
        retrieval = self.retriever.retrieve(
            query=query,
            variant=variant,
            default_student_id=default_student_id,
        )
        fallback_used = False
        fallback_reason = ""

        if llm_backend == "retrieval_only":
            ans = _synthesize_retrieval_only_answer(
                retrieval,
                "Retrieval-Only Preview",
                workspaces=self.active_workspaces,
            )
            cited = list(dict.fromkeys(EPISODE_ID_RE.findall(ans)))
            valid_set = set(retrieval.retrieved_episode_ids)
            prec = round(sum(1 for e in cited if e in valid_set) / len(cited), 4) if cited else None
            is_safe, flagged = check_non_clinical_safety(ans)
            gen = GenerationResult(
                variant=variant,
                question=query,
                answer_text=ans,
                model_name="retrieval_only_preview",
                llm_backend="retrieval_only",
                prompt_tokens_est=retrieval.context_tokens,
                prompt_eval_count_ollama=None,
                eval_count_ollama=None,
                generation_latency_ms=0.0,
                total_latency_ms=retrieval.latency_ms,
                cited_episode_ids=cited,
                citation_grounding_precision=prec,
                is_non_clinical_safe=is_safe,
                safety_flagged_terms=flagged,
            )
        else:
            try:
                generator = PedagogicalRAGGenerator(
                    llm_backend=llm_backend,
                    model_name=model_name,
                    ollama_url=ollama_url,
                    check_connection=(llm_backend == "ollama"),
                )
                gen = generator.generate(retrieval)
            except (ConnectionError, RuntimeError, ValueError) as exc:
                fallback_used = True
                fallback_reason = str(exc)
                ans = _synthesize_retrieval_only_answer(
                    retrieval,
                    "Ollama Offline — Retrieval-Grounded Fallback",
                    workspaces=self.active_workspaces,
                )
                cited = list(dict.fromkeys(EPISODE_ID_RE.findall(ans)))
                valid_set = set(retrieval.retrieved_episode_ids)
                prec = round(sum(1 for e in cited if e in valid_set) / len(cited), 4) if cited else None
                is_safe, flagged = check_non_clinical_safety(ans)
                gen = GenerationResult(
                    variant=variant,
                    question=query,
                    answer_text=ans,
                    model_name="offline_fallback",
                    llm_backend="retrieval_only",
                    prompt_tokens_est=retrieval.context_tokens,
                    prompt_eval_count_ollama=None,
                    eval_count_ollama=None,
                    generation_latency_ms=0.0,
                    total_latency_ms=retrieval.latency_ms,
                    cited_episode_ids=cited,
                    citation_grounding_precision=prec,
                    is_non_clinical_safe=is_safe,
                    safety_flagged_terms=flagged,
                )

        return {
            "retrieval": retrieval.to_dict(),
            "generation": gen.to_dict(),
            "ollama_fallback_used": fallback_used,
            "ollama_error": fallback_reason,
        }

    def compare_variants(
        self,
        query: str,
        variants: Sequence[str] = (VARIANT_V4, VARIANT_V2, VARIANT_V3),
        llm_backend: str = "ollama",
        model_name: str = DEFAULT_LLM_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        default_student_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Run a single teacher question across V4 vs V2 Naive vs V3 Visual-Only for Thesis Demo."""
        results: Dict[str, Dict[str, Any]] = {}
        for var in variants:
            results[var] = self.ask_teacher_question(
                query=query,
                variant=var,
                llm_backend=llm_backend,
                model_name=model_name,
                ollama_url=ollama_url,
                default_student_id=default_student_id,
            )
        return results
