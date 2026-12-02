"""Local Vector Index Builder for Module 3 (Local Affective-Episodic RAG).

Builds 100% local vector search indexes stored under `data/local_memory/3_local_rag_index/`
for the Proposed Affective GSW-RAG system and all experimental baselines:
  1. `gsw_affective`    (120 consolidated GSW docs from Full M1 CvT + MS-CAM)
  2. `gsw_visual_only`  (120 consolidated GSW docs rebuilt strictly from genuine
                         `cvt_face_only` OOF predictions without MS-CAM audio gating)
  3. `naive_chunks`     (768 verbatim daily chunks for Naive Chunk RAG baselines)

Default production backend uses `BAAI/bge-small-en-v1.5` (384-d) on CPU +
`faiss.IndexFlatIP` (cosine similarity on L2-normalized vectors), preserving 100% of
local RTX 4050 GPU VRAM for multimodal M1 CvT-13 and the local Ollama LLM.

Usage:
    # Full local FAISS + BGE index build:
    python -m src.m3_rag.index_builder

    # Lightweight offline unit smoke test in a temporary scratch directory:
    python -m src.m3_rag.index_builder --smoke-test
"""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import EXPERIMENTS_DIR, LOCAL_MEMORY_DIR
from src.m2_gsw.operator import NeocorticalOperator
from src.m2_gsw.reconciler import HippocampalReconciler

DEFAULT_RAW_DIR: Path = LOCAL_MEMORY_DIR / "1_raw_episodes"
DEFAULT_GSW_DIR: Path = LOCAL_MEMORY_DIR / "2_gsw_workspaces"
DEFAULT_INDEX_DIR: Path = LOCAL_MEMORY_DIR / "3_local_rag_index"
DEFAULT_M1_RESULTS_DIR: Path = EXPERIMENTS_DIR / "m1_results"

DEFAULT_EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "


class DenseEmbedder:
    """Unified CPU-friendly dense text embedder (`bge` for production, `tfidf_smoke` for unit tests)."""

    def __init__(
        self,
        backend: str = "bge",
        model_name: str = DEFAULT_EMBED_MODEL,
        device: str = "cpu",
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.device = device
        self._st_model = None
        self._tfidf = None
        self._svd = None

        if backend == "bge":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Missing `sentence-transformers` in current environment. Inside Conda env "
                    "`affective-prag-student-system`, run:\n"
                    "  pip install faiss-cpu sentence-transformers requests"
                ) from exc
            self._st_model = SentenceTransformer(model_name, device=device)
            self.dim = int(self._st_model.get_sentence_embedding_dimension())
        elif backend == "tfidf_smoke":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2048)
            self._svd = TruncatedSVD(n_components=64, random_state=42)
            self.dim = 64
        else:
            raise ValueError(f"Unsupported embedder backend: {backend}")

    def fit_if_needed(self, corpus_texts: List[str]) -> None:
        """Fit lightweight TF-IDF projection (only used under `tfidf_smoke` backend)."""
        if self.backend != "tfidf_smoke":
            return
        mat = self._tfidf.fit_transform(corpus_texts)
        n_comp = min(64, max(2, min(mat.shape) - 1))
        if n_comp != self._svd.n_components:
            from sklearn.decomposition import TruncatedSVD

            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self.dim = n_comp
        self._svd.fit(mat)

    def encode_passages(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode documents into L2-normalized `float32` vectors."""
        if self.backend == "bge":
            vecs = self._st_model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        mat = self._tfidf.transform(texts)
        vecs = self._svd.transform(mat).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return (vecs / norms).astype(np.float32)

    def encode_query(self, query: str, apply_bge_prefix: bool = True) -> np.ndarray:
        """Encode a single query into a `(dim,)` L2-normalized `float32` vector."""
        if self.backend == "bge":
            q_text = f"{BGE_QUERY_PREFIX}{query}" if apply_bge_prefix else query
            vec = self._st_model.encode(
                [q_text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            return np.asarray(vec, dtype=np.float32)

        mat = self._tfidf.transform([query])
        vec = self._svd.transform(mat)[0].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        return vec.astype(np.float32)

    def save_smoke_state(self, path: Path) -> None:
        """Persist TF-IDF + SVD state when running with `tfidf_smoke`."""
        if self.backend != "tfidf_smoke":
            return
        with open(path, "wb") as f:
            pickle.dump({"tfidf": self._tfidf, "svd": self._svd, "dim": self.dim}, f)

    def load_smoke_state(self, path: Path) -> None:
        if self.backend != "tfidf_smoke":
            return
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._tfidf = state["tfidf"]
        self._svd = state["svd"]
        self.dim = int(state["dim"])


class LocalVectorIndex:
    """Wrapper over either a `faiss.IndexFlatIP` index or a NumPy flat-IP matrix (for smoke tests)."""

    def __init__(
        self,
        metadata: List[dict],
        faiss_index=None,
        vectors: Optional[np.ndarray] = None,
    ) -> None:
        self.metadata = metadata
        self.faiss_index = faiss_index
        self.vectors = vectors

    def search(self, query_vec: np.ndarray, top_k: int = 8) -> List[Tuple[int, float]]:
        """Return `(doc_idx, cosine_score)` sorted descending."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        k = min(top_k, len(self.metadata))
        if k <= 0:
            return []
        if self.faiss_index is not None:
            scores, idxs = self.faiss_index.search(q, k)
            return [
                (int(idx), float(sc))
                for idx, sc in zip(idxs[0], scores[0])
                if int(idx) >= 0
            ]
        sims = (self.vectors @ q.T).ravel()
        top_idxs = np.argsort(sims)[::-1][:k]
        return [(int(idx), float(sims[idx])) for idx in top_idxs]

    def score_subset(self, query_vec: np.ndarray, candidate_indices: List[int]) -> List[Tuple[int, float]]:
        """Score exact filtered subset indices by cosine similarity descending."""
        if not candidate_indices:
            return []
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        if self.vectors is not None:
            sub = self.vectors[candidate_indices]
        elif self.faiss_index is not None:
            sub = np.vstack([self.faiss_index.reconstruct(int(i)) for i in candidate_indices])
        else:
            raise RuntimeError("Index has neither FAISS index nor NumPy vectors.")
        sims = sub @ q
        order = np.argsort(sims)[::-1]
        return [(int(candidate_indices[i]), float(sims[i])) for i in order]


def build_visual_only_gsw_corpus(
    raw_dir: Path = DEFAULT_RAW_DIR,
    m1_results_dir: Path = DEFAULT_M1_RESULTS_DIR,
    limit_students: Optional[int] = None,
) -> Tuple[List[dict], Dict[str, dict], float]:
    """Rebuild GSW workspaces strictly from genuine `cvt_face_only` OOF predictions (no MS-CAM audio gating).

    Maps every episode's `source_sample_id` to its authentic Out-of-Fold visual-only prediction
    without accessing held-out scenario ground truth (`student_scenarios_ground_truth.json`).
    """
    episodes_path = raw_dir / "daily_classroom_episodes.jsonl"
    face_conc_path = m1_results_dir / "oof_concordant_cvt_face_only.csv"
    face_mask_path = m1_results_dir / "oof_masking_cvt_face_only.csv"
    scenarios_path = raw_dir / "student_scenarios_ground_truth.json"

    for p in (episodes_path, face_conc_path, face_mask_path, scenarios_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing input required for Visual-Only GSW ablation: {p}")

    episodes = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit_students is not None:
        keep_sids = sorted({e["student_id"] for e in episodes})[:limit_students]
        keep_set = set(keep_sids)
        episodes = [e for e in episodes if e["student_id"] in keep_set]

    df_conc = pd.read_csv(face_conc_path)
    df_mask = pd.read_csv(face_mask_path)
    face_lookup: Dict[str, dict] = {}
    for _, row in pd.concat([df_conc, df_mask], ignore_index=True).iterrows():
        face_lookup[str(row["sample_id"])] = {
            "pred_label_id": int(row["pred_label_id"]),
            "pred_emotion": str(row["pred_emotion"]),
            "pred_academic_state": str(row["pred_academic_state"]),
            "pred_valence_group": str(row["pred_valence_group"]),
            "confidence": round(float(row["confidence"]), 4),
        }

    visual_episodes: List[dict] = []
    for ep in episodes:
        lms = ep["lms_schedule_context"]
        tel = ep["m1_affective_telemetry"]
        src_id = str(tel["source_sample_id"])
        if src_id not in face_lookup:
            raise KeyError(f"Sample ID '{src_id}' missing from cvt_face_only OOF CSVs.")
        f_pred = face_lookup[src_id]
        note = (
            f"[Auto-Log Visual-Only] Triggered during {lms['trigger_event']} in {lms['subject']} "
            f"({lms['activity_type']}: '{lms['topic']}'). Visual-only M1 classified facial state as "
            f"{f_pred['pred_academic_state']} (conf={f_pred['confidence']:.2f}, valence={f_pred['pred_valence_group']}, "
            f"audio_gate=0.00, MS-CAM Audio Gating Disabled)."
        )
        visual_episodes.append(
            {
                **ep,
                "m1_affective_telemetry": {
                    **tel,
                    **f_pred,
                    "audio_att_weight": 0.0,
                    "emotion_masking_flag": False,
                    "auto_telemetry_note": note,
                },
            }
        )

    operator = NeocorticalOperator()
    reconciler = HippocampalReconciler()
    nodes = operator.process_episode_stream(visual_episodes)
    max_week = max(n.spatio_temporal_coords.week for n in nodes)
    for wk in range(1, max_week + 1):
        wk_nodes = [n for n in nodes if n.spatio_temporal_coords.week == wk]
        reconciler.reconcile_week(week=wk, week_nodes=wk_nodes, episode_vectors=None)

    docs = reconciler.build_rag_memory_documents()
    ws_dict = {sid: ws.to_dict() for sid, ws in sorted(reconciler.workspaces.items())}

    # Measure visual-only longitudinal pattern recovery for comparison vs. Full MS-CAM GSW
    scenarios_gt = json.loads(scenarios_path.read_text(encoding="utf-8"))
    matched = 0
    for sid, ws in reconciler.workspaces.items():
        gt_triggers = scenarios_gt[sid].get("trigger_subjects", [])
        if not gt_triggers:
            if not ws.consolidated_recurring_patterns:
                matched += 1
        elif any(p.subject in gt_triggers for p in ws.consolidated_recurring_patterns):
            matched += 1
    visual_recovery_acc = round(matched / max(1, len(reconciler.workspaces)), 4)

    return docs, ws_dict, visual_recovery_acc


def _save_single_index(
    name: str,
    docs: List[dict],
    vectors: np.ndarray,
    out_dir: Path,
    use_faiss: bool,
) -> dict:
    """Persist metadata JSONL, NumPy vectors (for fast filtered subsets), and optional FAISS index."""
    assert vectors.ndim == 2 and vectors.shape[0] == len(docs)
    assert vectors.dtype == np.float32
    assert not np.isnan(vectors).any() and not np.isinf(vectors).any()

    meta_path = out_dir / f"{name}_meta.jsonl"
    with open(meta_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    vecs_path = out_dir / f"{name}_embeddings.npy"
    np.save(vecs_path, vectors)

    faiss_file = None
    if use_faiss:
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss_path = out_dir / f"{name}.faiss"
        faiss.write_index(index, str(faiss_path))
        faiss_file = faiss_path.name

    return {
        "index_name": name,
        "num_documents": len(docs),
        "embedding_dim": int(vectors.shape[1]),
        "faiss_file": faiss_file,
        "embeddings_file": vecs_path.name,
        "metadata_file": meta_path.name,
    }


def load_local_index(
    name: str,
    index_dir: Path = DEFAULT_INDEX_DIR,
) -> LocalVectorIndex:
    """Load metadata + FAISS index (if present) + embeddings matrix from disk."""
    meta_path = index_dir / f"{name}_meta.jsonl"
    vecs_path = index_dir / f"{name}_embeddings.npy"
    faiss_path = index_dir / f"{name}.faiss"

    if not meta_path.exists() or not vecs_path.exists():
        raise FileNotFoundError(f"Missing index artifacts for '{name}' under {index_dir}")

    metadata = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    vectors = np.load(vecs_path)

    faiss_index = None
    if faiss_path.exists():
        try:
            import faiss

            faiss_index = faiss.read_index(str(faiss_path))
        except ImportError:
            faiss_index = None

    return LocalVectorIndex(metadata=metadata, faiss_index=faiss_index, vectors=vectors)


def build_all_local_indexes(
    raw_dir: Path = DEFAULT_RAW_DIR,
    gsw_dir: Path = DEFAULT_GSW_DIR,
    m1_results_dir: Path = DEFAULT_M1_RESULTS_DIR,
    out_dir: Path = DEFAULT_INDEX_DIR,
    embedder_backend: str = "bge",
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    device: str = "cpu",
    limit_students: Optional[int] = None,
) -> dict:
    """Build all 3 local FAISS vector indexes and persist index manifest."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    gsw_path = gsw_dir / "gsw_entity_summaries.jsonl"
    naive_path = gsw_dir / "naive_raw_episode_chunks.jsonl"
    for p in (gsw_path, naive_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 4 GSW file: {p}")

    gsw_docs = [json.loads(l) for l in gsw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    naive_docs = [json.loads(l) for l in naive_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if limit_students is not None:
        keep_sids = set(sorted({d["student_id"] for d in gsw_docs})[:limit_students])
        gsw_docs = [d for d in gsw_docs if d["student_id"] in keep_sids]
        naive_docs = [d for d in naive_docs if d["student_id"] in keep_sids]

    # Build Visual-Only GSW ablation docs strictly from genuine `cvt_face_only` OOF predictions
    visual_docs, visual_ws, visual_recovery_acc = build_visual_only_gsw_corpus(
        raw_dir=raw_dir,
        m1_results_dir=m1_results_dir,
        limit_students=limit_students,
    )
    visual_ws_path = out_dir / "gsw_visual_only_workspaces.json"
    with open(visual_ws_path, "w", encoding="utf-8") as f:
        json.dump(visual_ws, f, indent=2, ensure_ascii=False)

    use_faiss = False
    if embedder_backend == "bge":
        try:
            import faiss  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Missing `faiss-cpu` in current environment. Inside Conda env "
                "`affective-prag-student-system`, run:\n"
                "  pip install faiss-cpu sentence-transformers requests"
            ) from exc
        use_faiss = True

    embedder = DenseEmbedder(backend=embedder_backend, model_name=embed_model_name, device=device)
    if embedder_backend == "tfidf_smoke":
        all_texts = [d["text"] for d in gsw_docs] + [d["text"] for d in visual_docs] + [d["text"] for d in naive_docs]
        embedder.fit_if_needed(all_texts)
        embedder.save_smoke_state(out_dir / "smoke_tfidf_state.pkl")

    gsw_vecs = embedder.encode_passages([d["text"] for d in gsw_docs])
    visual_vecs = embedder.encode_passages([d["text"] for d in visual_docs])
    naive_vecs = embedder.encode_passages([d["text"] for d in naive_docs])

    idx_info = {
        "gsw_affective": _save_single_index("gsw_affective", gsw_docs, gsw_vecs, out_dir, use_faiss),
        "gsw_visual_only": _save_single_index("gsw_visual_only", visual_docs, visual_vecs, out_dir, use_faiss),
        "naive_chunks": _save_single_index("naive_chunks", naive_docs, naive_vecs, out_dir, use_faiss),
    }

    elapsed = round(time.time() - t0, 3)
    manifest = {
        "embedder_backend": embedder_backend,
        "embed_model_name": embed_model_name if embedder_backend == "bge" else "tfidf_svd_smoke",
        "embedding_dim": int(embedder.dim),
        "faiss_enabled": use_faiss,
        "device": device,
        "build_elapsed_sec": elapsed,
        "visual_only_gsw_pattern_recovery_accuracy": visual_recovery_acc,
        "indexes": idx_info,
    }
    manifest_path = out_dir / "index_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("=" * 76)
    print("PHASE 5 - LOCAL VECTOR INDEX BUILD COMPLETED SUCCESSFULLY")
    print("=" * 76)
    print(f"Embedder Model       : {manifest['embed_model_name']} ({manifest['embedding_dim']}-d, {device})")
    print(f"FAISS Enabled        : {use_faiss}")
    print(f"Indexed Corpora      : gsw_affective={len(gsw_docs)}, gsw_visual_only={len(visual_docs)}, naive_chunks={len(naive_docs)}")
    print(f"Visual-Only Recovery : {visual_recovery_acc * 100:.2f}% (vs. 83.33% with M1 MS-CAM)")
    print(f"Elapsed Time         : {elapsed:.2f}s")
    print(f"Saved Index Dir      : {out_dir}")
    print("=" * 76)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local FAISS vector indexes for Module 3 (M3).")
    parser.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL, help="HuggingFace BGE/SentenceTransformer model.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for embedding model (`cpu` recommended to save GPU VRAM).")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a lightweight unit smoke test in a temporary scratch directory using offline TF-IDF SVD.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        with tempfile.TemporaryDirectory(prefix="m3_idx_smoke_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            manifest = build_all_local_indexes(
                raw_dir=DEFAULT_RAW_DIR,
                gsw_dir=DEFAULT_GSW_DIR,
                m1_results_dir=DEFAULT_M1_RESULTS_DIR,
                out_dir=tmp_path / "3_local_rag_index",
                embedder_backend="tfidf_smoke",
                limit_students=4,
            )
            assert manifest["indexes"]["gsw_affective"]["num_documents"] == 20
            assert manifest["indexes"]["gsw_visual_only"]["num_documents"] == 20
            assert manifest["indexes"]["naive_chunks"]["num_documents"] == 128
            idx = load_local_index("gsw_affective", tmp_path / "3_local_rag_index")
            assert len(idx.metadata) == 20
            print("[SMOKE TEST PASSED] 4-student local index build & reload verified cleanly in temporary directory.")
        return

    build_all_local_indexes(
        embedder_backend="bge",
        embed_model_name=args.embed_model,
        device=args.device,
    )


if __name__ == "__main__":
    main()
