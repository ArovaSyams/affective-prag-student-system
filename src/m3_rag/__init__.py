"""Module 3 (M3): Local Affective-Episodic RAG (FAISS Vector Retrieval & Grounded Pedagogical LLM Generation)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "ALL_VARIANTS": ("src.m3_rag.retriever", "ALL_VARIANTS"),
    "VARIANT_V1": ("src.m3_rag.retriever", "VARIANT_V1"),
    "VARIANT_V2": ("src.m3_rag.retriever", "VARIANT_V2"),
    "VARIANT_V3": ("src.m3_rag.retriever", "VARIANT_V3"),
    "VARIANT_V4": ("src.m3_rag.retriever", "VARIANT_V4"),
    "LocalAffectiveRAGRetriever": ("src.m3_rag.retriever", "LocalAffectiveRAGRetriever"),
    "RetrievalResult": ("src.m3_rag.retriever", "RetrievalResult"),
    "DEFAULT_EMBED_MODEL": ("src.m3_rag.index_builder", "DEFAULT_EMBED_MODEL"),
    "build_all_local_indexes": ("src.m3_rag.index_builder", "build_all_local_indexes"),
    "DEFAULT_LLM_MODEL": ("src.m3_rag.generator", "DEFAULT_LLM_MODEL"),
    "GenerationResult": ("src.m3_rag.generator", "GenerationResult"),
    "PedagogicalRAGGenerator": ("src.m3_rag.generator", "PedagogicalRAGGenerator"),
    "PLAYBOOK_CARDS": ("src.m3_rag.pedagogical_kb", "PLAYBOOK_CARDS"),
    "check_non_clinical_safety": ("src.m3_rag.pedagogical_kb", "check_non_clinical_safety"),
    "select_playbook_for_workspace": ("src.m3_rag.pedagogical_kb", "select_playbook_for_workspace"),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_EXPORTS.keys())
