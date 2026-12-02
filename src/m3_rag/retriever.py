"""Entity-Aware Hybrid Retriever for Module 3 (Local Affective-Episodic RAG).

Supports all 4 Chapter 4 Ablation Variants over local FAISS vector indexes:
  - V1 (`V1_Pure_Dense_Naive`)     : Global dense FAISS search (k=8) over raw daily chunks.
  - V2 (`V2_Filtered_Naive_Top8`)  : Student-filtered dense FAISS search (k=8) over raw chunks.
  - V3 (`V3_Visual_Only_GSW`)      : Entity-aware GSW retrieval from `cvt_face_only` (no MS-CAM).
  - V4 (`V4_Full_Affective_GSW`)   : Proposed Entity-Aware Affective GSW + 256-d Centroid
                                     + Non-Clinical Pedagogical Playbook retrieval.

Also supports open-ended class-wide semantic search (without explicit `Student_XX`)
for Phase 6 Teacher Dashboard interactive Q&A.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.common.config import LOCAL_MEMORY_DIR
from src.m2_gsw.operator import count_tokens_deterministic
from src.m3_rag.index_builder import (
    DEFAULT_INDEX_DIR,
    DenseEmbedder,
    LocalVectorIndex,
    load_local_index,
)
from src.m3_rag.pedagogical_kb import select_playbook_for_workspace

DEFAULT_GSW_DIR: Path = LOCAL_MEMORY_DIR / "2_gsw_workspaces"

VARIANT_V1 = "V1_Pure_Dense_Naive"
VARIANT_V2 = "V2_Filtered_Naive_Top8"
VARIANT_V3 = "V3_Visual_Only_GSW"
VARIANT_V4 = "V4_Full_Affective_GSW"
ALL_VARIANTS: Tuple[str, ...] = (VARIANT_V1, VARIANT_V2, VARIANT_V3, VARIANT_V4)

EPISODE_ID_RE = re.compile(r"EP_S\d{2}_W\d{2}_D\d+_[A-Z]+")
STUDENT_RE = re.compile(
    r"\b(?:Student|Siswa|Murid|Öğrenci|Ogrenci|Öğr|Ogr)[_\s#-]*(\d{1,2})\b"
    r"|\b(\d{1,2})\.\s*(?:Öğrenci|Ogrenci)\b"
    r"|\bS(\d{2})\b",
    re.IGNORECASE,
)

_TR_CHARS_RE = re.compile(r"[ğüşöçıİĞÜŞÖÇ]")
_TR_WORDS_RE = re.compile(
    r"\b(?:öğrenci|ogrenci|nasıl|nasil|hangi|hafta|haftada|ders|dersi|dersinde|matematik|fen|"
    r"bilim|ingilizce|tarih|duygu|duygusal|maskeleme|gizleme|karşılaştır|karsilastir|öneri|oneri|"
    r"strateji|destek|başladı|basladi|arasında|arasinda|için|icin|nedir|var\s+mı|yoksa|veya|"
    r"öğretmen|ogretmen|sınıf|sinif|sakin|gergin|yorgun)\b",
    re.IGNORECASE,
)
_ID_WORDS_RE = re.compile(
    r"\b(?:siswa|murid|bagaimana|apakah|kapan|minggu|pelajaran|matematika|sains|ipa|inggris|"
    r"sejarah|emosi|afektif|menyembunyikan|memendam|wajah|suara|bandingkan|perbandingan|"
    r"rekomendasi|saran|strategi|bantuan|dukungan|pengajaran|mengajar|guru|perkembangan|"
    r"kondisi|mulai|berapa|yang|dan|di|ke|dari|untuk|dengan|pada|atau|tidak|ada|ini|itu|dia)\b",
    re.IGNORECASE,
)
_EN_WORDS_RE = re.compile(
    r"\b(?:how|what|when|which|does|student|week|weeks|subject|subjects|compare|across|"
    r"affective|state|evolved|masking|composed|vocal|prosody|recommend|pedagogical|adjustments|"
    r"teacher|should|implement|during|between)\b",
    re.IGNORECASE,
)
_CLASS_WIDE_PLURAL_RE = re.compile(
    r"\b(?:which\s+students|all\s+students|across\s+the\s+class(?:room)?|who\s+in\s+the\s+class|"
    r"siapa\s+saja|siswa\s+mana|semua\s+siswa|seluruh\s+siswa|di\s+kelas|"
    r"hangi\s+öğrenciler|hangi\s+ogrenciler|tüm\s+öğrenciler|tum\s+ogrenciler|sınıftaki|siniftaki)\b",
    re.IGNORECASE,
)


def detect_query_language(query: str) -> str:
    """Detect whether the teacher query is in English ('en'), Indonesian ('id'), or Turkish ('tr')."""
    if not query:
        return "en"
    tr_hits = len(_TR_WORDS_RE.findall(query)) + (2 if _TR_CHARS_RE.search(query) else 0)
    id_hits = len(_ID_WORDS_RE.findall(query))
    en_hits = len(_EN_WORDS_RE.findall(query))

    if tr_hits > 0 and tr_hits >= id_hits and tr_hits >= en_hits:
        return "tr"
    if id_hits > 0 and id_hits > en_hits and id_hits > tr_hits:
        return "id"
    return "en"


@dataclass(frozen=True)
class QueryAnalysis:
    """Structured parse of a teacher's natural-language question."""

    student_id: Optional[str]
    target_subject: Optional[str]
    query_type: str
    language: str = "en"


@dataclass
class RetrievalResult:
    """Structured output returned by `LocalAffectiveRAGRetriever.retrieve`."""

    variant: str
    query: str
    parsed_student_id: Optional[str]
    parsed_subject: Optional[str]
    parsed_query_type: str
    retrieved_docs: List[dict]
    context_text: str
    context_tokens: int
    student_entity_precision: Optional[float]
    retrieved_episode_ids: List[str]
    latency_ms: float
    playbook_card: Optional[dict] = None
    affective_cohort_neighbors: List[dict] = field(default_factory=list)
    parsed_language: str = "en"

    def to_dict(self) -> dict:
        return asdict(self)


def parse_teacher_query(query: str, default_student_id: Optional[str] = None) -> QueryAnalysis:
    """Extract target student entity, curriculum domain, query intent, and language (EN/ID/TR)."""
    lower = query.lower()
    lang = detect_query_language(query)

    # 1. Target Student ID (supports English, Indonesian, and Turkish student references)
    student_id: Optional[str] = None
    m_stu = STUDENT_RE.search(query)
    if m_stu:
        raw_num = m_stu.group(1) or m_stu.group(2) or m_stu.group(3)
        idx = int(raw_num)
        if 1 <= idx <= 24:
            student_id = f"Student_{idx:02d}"
    elif default_student_id and not _CLASS_WIDE_PLURAL_RE.search(query):
        student_id = default_student_id

    # 2. Target Subject Domain (EN / ID / TR; avoid matching "history" inside "affective history")
    subj_hits: List[str] = []
    if re.search(
        r"\b(?:mathematics|math|algebra|pop_quiz|pop quiz|matematika|aljabar|kuis|matematik|cebir|sınav|sinav)\b",
        lower,
    ):
        subj_hits.append("Mathematics")
    if re.search(
        r"\b(?:science|lab_experiment|laboratory|lab|sains|ipa|laboratorium|praktikum|eksperimen|fen|bilim|laboratuvar|deney)\b",
        lower,
    ):
        subj_hits.append("Science")
    if re.search(
        r"\b(?:english_language|english|oral_presentation|seminar|bahasa\s+inggris|inggris|presentasi|ingilizce|sözlü\s+sunum|sozlu\s+sunum|sunum)\b",
        lower,
    ):
        subj_hits.append("English_Language")
    if (
        re.search(r"\bHistory\b", query)
        or re.search(
            r"\b(?:afternoon_lecture|afternoon lecture|in history|during history|for history|across history|"
            r"history class|history lecture|history session|history block|"
            r"sejarah|kelas\s+siang|kuliah\s+siang|tarih|öğleden\s+sonra|ogleden\s+sonra)\b",
            lower,
        )
    ):
        subj_hits.append("History")

    is_compare_kw = any(
        k in lower
        for k in (
            "compare",
            "across subjects",
            "bandingkan",
            "perbandingan",
            "antar mata pelajaran",
            "semua mata pelajaran",
            "keempat mata pelajaran",
            "karşılaştır",
            "karsilastir",
            "dersler arasında",
            "dersler arasinda",
            "tüm dersler",
            "tum dersler",
        )
    )

    if is_compare_kw or len(subj_hits) >= 2:
        target_subject: Optional[str] = "Multi_Subject"
    elif len(subj_hits) == 1:
        target_subject = subj_hits[0]
    else:
        target_subject = None

    # 3. Query Intent (EN / ID / TR)
    if is_compare_kw or "across mathematics" in lower:
        query_type = "Cross_Subject_Comparison"
    elif any(
        k in lower
        for k in (
            "masking",
            "composed face",
            "vocal prosody",
            "hidden",
            "menyembunyikan",
            "sembunyikan",
            "memendam",
            "wajah tenang",
            "suara tegang",
            "maskeleme",
            "gizleme",
            "sakin yüz",
            "sakin yuz",
            "gergin ses",
        )
    ):
        query_type = "Emotion_Masking_Detection"
    elif any(
        k in lower
        for k in (
            "when",
            "which week",
            "onset",
            "begin",
            "weeks 1 and 2",
            "kapan",
            "minggu ke berapa",
            "minggu berapa",
            "mulai",
            "minggu 1 dan 2",
            "ne zaman",
            "hangi hafta",
            "kaçıncı hafta",
            "kacinci hafta",
            "başladı",
            "basladi",
        )
    ):
        query_type = "Temporal_Onset_Analysis"
    elif any(
        k in lower
        for k in (
            "adjust",
            "recommend",
            "strategy",
            "pedagogical",
            "support",
            "intervention",
            "help",
            "rekomendasi",
            "saran",
            "strategi",
            "pedagogis",
            "dukungan",
            "bantuan",
            "penyesuaian",
            "mengajar",
            "pengajaran",
            "solusi",
            "öneri",
            "oneri",
            "strateji",
            "pedagojik",
            "destek",
            "müdahale",
            "mudahale",
            "yardım",
            "yardim",
            "öğretim",
            "ogretim",
            "ne yapmalı",
            "ne yapmali",
        )
    ):
        query_type = "Pedagogical_Support_Recommendation"
    elif student_id is not None:
        query_type = "Longitudinal_Student_Trajectory"
    else:
        query_type = "Class_Wide_Search"

    return QueryAnalysis(
        student_id=student_id,
        target_subject=target_subject,
        query_type=query_type,
        language=lang,
    )


class LocalAffectiveRAGRetriever:
    """Unified local retriever executing all 4 RAG ablation configurations."""

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        gsw_dir: Path = DEFAULT_GSW_DIR,
        device: str = "cpu",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.gsw_dir = Path(gsw_dir)

        manifest_path = self.index_dir / "index_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing local RAG index manifest: {manifest_path}. Run `python -m src.m3_rag.index_builder` first."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Load Embedder matching index manifest
        backend = self.manifest["embedder_backend"]
        model_name = self.manifest["embed_model_name"]
        self.embedder = DenseEmbedder(backend=backend, model_name=model_name, device=device)
        if backend == "tfidf_smoke":
            self.embedder.load_smoke_state(self.index_dir / "smoke_tfidf_state.pkl")

        # Load the 3 FAISS / local vector indexes
        self.indexes: Dict[str, LocalVectorIndex] = {
            "gsw_affective": load_local_index("gsw_affective", self.index_dir),
            "gsw_visual_only": load_local_index("gsw_visual_only", self.index_dir),
            "naive_chunks": load_local_index("naive_chunks", self.index_dir),
        }

        # Precompute lookup maps by student_id for ultra-fast metadata filtering
        self._doc_indices_by_student: Dict[str, Dict[str, List[int]]] = {}
        for idx_name, idx_obj in self.indexes.items():
            smap: Dict[str, List[int]] = {}
            for pos, doc in enumerate(idx_obj.metadata):
                sid = str(doc.get("student_id", ""))
                smap.setdefault(sid, []).append(pos)
            self._doc_indices_by_student[idx_name] = smap

        # Load persisted full & visual-only GSW workspaces
        full_ws_path = self.gsw_dir / "student_gsw_workspaces.json"
        visual_ws_path = self.index_dir / "gsw_visual_only_workspaces.json"
        self.full_workspaces: Dict[str, dict] = (
            json.loads(full_ws_path.read_text(encoding="utf-8")) if full_ws_path.exists() else {}
        )
        self.visual_workspaces: Dict[str, dict] = (
            json.loads(visual_ws_path.read_text(encoding="utf-8")) if visual_ws_path.exists() else {}
        )

        # Load 256-d affective centroids for peer cohort lookup
        centroids_path = self.gsw_dir / "gsw_student_centroids_256d.npy"
        if centroids_path.exists() and self.full_workspaces:
            self.centroids_256d: Optional[np.ndarray] = np.load(centroids_path)
            self.ordered_student_ids: List[str] = sorted(self.full_workspaces.keys())
        else:
            self.centroids_256d = None
            self.ordered_student_ids = []

    def get_affective_cohort_neighbors(self, student_id: str, top_n: int = 2) -> List[dict]:
        """Find nearest students in 256-d M1 affective centroid space."""
        if self.centroids_256d is None or student_id not in self.ordered_student_ids:
            return []
        idx = self.ordered_student_ids.index(student_id)
        if idx >= self.centroids_256d.shape[0]:
            return []
        q_vec = self.centroids_256d[idx]
        sims = self.centroids_256d @ q_vec
        neighbors: List[dict] = []
        for pos in np.argsort(sims)[::-1]:
            if int(pos) == idx:
                continue
            peer_id = self.ordered_student_ids[int(pos)]
            peer_ws = self.full_workspaces.get(peer_id, {})
            peer_pat = peer_ws.get("consolidated_recurring_patterns", [])
            neighbors.append(
                {
                    "student_id": peer_id,
                    "centroid_cosine_sim": round(float(sims[int(pos)]), 4),
                    "primary_pattern": (
                        f"{peer_pat[0]['subject']}:{peer_pat[0]['dominant_affect_state']}"
                        if peer_pat
                        else "Constructive_Baseline"
                    ),
                }
            )
            if len(neighbors) >= top_n:
                break
        return neighbors

    def _retrieve_naive(
        self,
        variant: str,
        query: str,
        query_vec: np.ndarray,
        parsed: QueryAnalysis,
        top_k: int = 8,
    ) -> Tuple[List[dict], str]:
        """Run V1 (Pure Dense Naive) or V2 (Student-Filtered Naive Top-8)."""
        idx_obj = self.indexes["naive_chunks"]
        if variant == VARIANT_V2 and parsed.student_id:
            cand_indices = self._doc_indices_by_student["naive_chunks"].get(parsed.student_id, [])
            if cand_indices:
                ranked = idx_obj.score_subset(query_vec, cand_indices)[:top_k]
            else:
                ranked = idx_obj.search(query_vec, top_k=top_k)
        else:
            ranked = idx_obj.search(query_vec, top_k=top_k)

        retrieved_docs: List[dict] = []
        lines: List[str] = []
        for rank, (pos, score) in enumerate(ranked, start=1):
            doc = dict(idx_obj.metadata[pos])
            doc["rank"] = rank
            doc["retrieval_score"] = round(score, 4)
            retrieved_docs.append(doc)
            lines.append(f"{rank}. {doc['text']}")

        context_text = "\n".join(lines)
        return retrieved_docs, context_text

    def _retrieve_gsw(
        self,
        variant: str,
        query: str,
        query_vec: np.ndarray,
        parsed: QueryAnalysis,
        top_k_open: int = 5,
    ) -> Tuple[List[dict], Optional[dict], List[dict], str]:
        """Run V3 (Visual-Only GSW) or V4 (Full Affective GSW)."""
        use_visual = variant == VARIANT_V3
        index_name = "gsw_visual_only" if use_visual else "gsw_affective"
        ws_store = self.visual_workspaces if use_visual else self.full_workspaces
        idx_obj = self.indexes[index_name]

        retrieved_docs: List[dict] = []
        playbook_dict: Optional[dict] = None
        neighbors: List[dict] = []

        if parsed.student_id and parsed.student_id in self._doc_indices_by_student[index_name]:
            sid = parsed.student_id
            cand_indices = self._doc_indices_by_student[index_name][sid]
            scored = idx_obj.score_subset(query_vec, cand_indices)

            # Separate entity summary from subject cards
            entity_doc = None
            subj_cards: List[Tuple[dict, float]] = []
            for pos, score in scored:
                doc = dict(idx_obj.metadata[pos])
                if doc.get("doc_type") == "Student_Longitudinal_Summary":
                    entity_doc = (doc, score)
                else:
                    subj_cards.append((doc, score))

            # Prioritize entity longitudinal summary (contains full 8-week timeline & cross-subject states)
            selected: List[Tuple[dict, float]] = []
            if entity_doc is not None:
                selected.append(entity_doc)

            # Pick top-1 relevant subject card (matching queried subject if explicit, else highest dense score)
            matched_card = None
            if parsed.target_subject and parsed.target_subject != "Multi_Subject":
                for c_doc, c_score in subj_cards:
                    if c_doc.get("subject") == parsed.target_subject:
                        matched_card = (c_doc, c_score)
                        break
            if matched_card is None and subj_cards:
                # Prefer a card belonging to a consolidated pattern if present, else highest dense match
                pat_cards = [(d, s) for d, s in subj_cards if d.get("has_recurring_pattern")]
                matched_card = pat_cards[0] if pat_cards else subj_cards[0]

            if matched_card is not None:
                selected.append(matched_card)

            for rank, (doc, score) in enumerate(selected, start=1):
                d_copy = dict(doc)
                d_copy["rank"] = rank
                d_copy["retrieval_score"] = round(score, 4)
                retrieved_docs.append(d_copy)

            lines = [d["text"] for d in retrieved_docs]

            # Attach observable Pedagogical Playbook card when recommendation is requested
            if parsed.query_type in ("Pedagogical_Support_Recommendation", "Class_Wide_Search"):
                ws = ws_store.get(sid, {})
                pats = ws.get("consolidated_recurring_patterns", [])
                if pats:
                    p0 = pats[0]
                    card = select_playbook_for_workspace(
                        has_recurring_pattern=True,
                        dominant_state=p0.get("dominant_affect_state"),
                        subject=p0.get("subject"),
                        activities=p0.get("trigger_activities", []),
                        has_masking=(int(p0.get("emotion_masking_episodes_count", 0)) > 0),
                    )
                else:
                    card = select_playbook_for_workspace(has_recurring_pattern=False)
                playbook_dict = card.to_dict()
                lines.append(card.to_context_string())

            if not use_visual:
                neighbors = self.get_affective_cohort_neighbors(sid, top_n=2)

            context_text = "\n".join(lines)
            return retrieved_docs, playbook_dict, neighbors, context_text

        # Open-ended / class-wide query (e.g., interactive dashboard search without explicit student ID)
        ranked = idx_obj.search(query_vec, top_k=top_k_open)
        for rank, (pos, score) in enumerate(ranked, start=1):
            doc = dict(idx_obj.metadata[pos])
            doc["rank"] = rank
            doc["retrieval_score"] = round(score, 4)
            retrieved_docs.append(doc)
        lines = [f"{d['rank']}. {d['text']}" for d in retrieved_docs]

        if retrieved_docs and parsed.query_type == "Pedagogical_Support_Recommendation":
            top_sid = retrieved_docs[0].get("student_id", "")
            ws = ws_store.get(top_sid, {})
            pats = ws.get("consolidated_recurring_patterns", [])
            card = (
                select_playbook_for_workspace(
                    has_recurring_pattern=True,
                    dominant_state=pats[0].get("dominant_affect_state"),
                    subject=pats[0].get("subject"),
                    activities=pats[0].get("trigger_activities", []),
                    has_masking=(int(pats[0].get("emotion_masking_episodes_count", 0)) > 0),
                )
                if pats
                else select_playbook_for_workspace(has_recurring_pattern=False)
            )
            playbook_dict = card.to_dict()
            lines.append(card.to_context_string())

        context_text = "\n".join(lines)
        return retrieved_docs, playbook_dict, neighbors, context_text

    @staticmethod
    def _build_search_text_for_embedder(query: str, parsed: QueryAnalysis) -> str:
        """Augment non-English (ID/TR) queries with English semantic anchors for BGE-small."""
        if parsed.language == "en":
            return query
        anchors: List[str] = [query]
        if parsed.student_id:
            anchors.append(parsed.student_id)
        if parsed.target_subject and parsed.target_subject != "Multi_Subject":
            anchors.append(parsed.target_subject)
        intent_anchors = {
            "Emotion_Masking_Detection": "emotion masking composed facial expression stressed vocal prosody audio gate",
            "Cross_Subject_Comparison": "compare affective engagement across Mathematics Science English_Language History",
            "Temporal_Onset_Analysis": "onset week shift Weeks 1-2 baseline constructive engagement",
            "Pedagogical_Support_Recommendation": "pedagogical support strategy classroom teaching adjustment",
            "Longitudinal_Student_Trajectory": "longitudinal affective trajectory 8-week evolution recurring pattern",
            "Class_Wide_Search": "recurring affective shift emotion masking support need across students",
        }
        anchors.append(intent_anchors.get(parsed.query_type, "classroom affective state"))
        return " ".join(anchors)

    def retrieve(
        self,
        query: str,
        variant: str = VARIANT_V4,
        top_k_naive: int = 8,
        default_student_id: Optional[str] = None,
    ) -> RetrievalResult:
        """Retrieve grounded classroom memory context for a given query & ablation variant."""
        if variant not in ALL_VARIANTS:
            raise ValueError(f"Unknown RAG variant '{variant}'. Valid: {ALL_VARIANTS}")

        t0 = time.perf_counter()
        parsed = parse_teacher_query(query, default_student_id=default_student_id)
        embed_query = self._build_search_text_for_embedder(query, parsed)
        q_vec = self.embedder.encode_query(embed_query, apply_bge_prefix=True)

        playbook_dict: Optional[dict] = None
        neighbors: List[dict] = []

        if variant in (VARIANT_V1, VARIANT_V2):
            docs, context_text = self._retrieve_naive(variant, query, q_vec, parsed, top_k=top_k_naive)
        else:
            docs, playbook_dict, neighbors, context_text = self._retrieve_gsw(variant, query, q_vec, parsed)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ctx_tokens = count_tokens_deterministic(context_text)

        # Entity precision: fraction of retrieved docs matching parsed target student
        entity_prec: Optional[float] = None
        if parsed.student_id and docs:
            matches = sum(1 for d in docs if d.get("student_id") == parsed.student_id)
            entity_prec = round(matches / len(docs), 4)

        ep_ids = list(dict.fromkeys(EPISODE_ID_RE.findall(context_text)))

        return RetrievalResult(
            variant=variant,
            query=query,
            parsed_student_id=parsed.student_id,
            parsed_subject=parsed.target_subject,
            parsed_query_type=parsed.query_type,
            retrieved_docs=docs,
            context_text=context_text,
            context_tokens=ctx_tokens,
            student_entity_precision=entity_prec,
            retrieved_episode_ids=ep_ids,
            latency_ms=latency_ms,
            playbook_card=playbook_dict,
            affective_cohort_neighbors=neighbors,
            parsed_language=parsed.language,
        )
