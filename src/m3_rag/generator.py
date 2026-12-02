"""Grounded Pedagogical RAG Response Generator for Module 3.

Connects retrieved local memory contexts (`RetrievalResult`) to a local
open-weight LLM running via Ollama (default: `qwen2.5:3b` on RTX 4050 6 GB),
enforcing strict grounding in episode evidence and non-clinical regular-classroom
pedagogical framing.

Usage:
    # Single local query test (requires Ollama running with `qwen2.5:3b`):
    python -m src.m3_rag.generator --query "How has Student_05 evolved over the 8 weeks?"

    # Lightweight offline unit smoke test (uses `mock_smoke` deterministic response):
    python -m src.m3_rag.generator --smoke-test
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

from src.m2_gsw.operator import count_tokens_deterministic
from src.m3_rag.pedagogical_kb import check_non_clinical_safety
from src.m3_rag.retriever import RetrievalResult

DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL: str = "qwen2.5:3b"

SYSTEM_PROMPT: str = (
    "You are an objective classroom pedagogical assistant supporting regular-education teachers "
    "(human-in-the-loop instructional decision support). Frame all observations strictly around "
    "classroom engagement, learning activities, vocal-facial affective telemetry, and instructional "
    "adjustments without any medical or diagnostic framing. "
    "Ground every statement strictly in the Retrieved Classroom Memory Context provided by the user: "
    "preserve exact Student IDs, Week numbers, Subject names, Affective State labels, MS-CAM masking "
    "details, and Episode IDs [EP_...] visible in the context. Never invent Episode IDs or claim "
    "patterns not supported by the provided context. Clearly distinguish recurring multi-week shifts "
    "from isolated daily fluctuations when noted."
)

EPISODE_ID_RE = re.compile(r"EP_S\d{2}_W\d{2}_D\d+_[A-Z]+")


@dataclass
class GenerationResult:
    """Complete RAG output record pairing retrieval telemetry and LLM answer."""

    variant: str
    question: str
    answer_text: str
    model_name: str
    llm_backend: str
    prompt_tokens_est: int
    prompt_eval_count_ollama: Optional[int]
    eval_count_ollama: Optional[int]
    generation_latency_ms: float
    total_latency_ms: float
    cited_episode_ids: List[str]
    citation_grounding_precision: Optional[float]
    is_non_clinical_safe: bool
    safety_flagged_terms: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def build_user_prompt(question: str, context_text: str, language: str = "en") -> str:
    """Build grounded user prompt template matching the teacher's query language (EN / ID / TR)."""
    base_prompt = (
        f"Teacher Question:\n{question}\n\n"
        f"Retrieved Classroom Memory Context:\n{context_text}\n\n"
        "Instructions:\n"
        "Write a concise, well-grounded answer (3-5 clear sentences) strictly from the memory context above. "
        "Explicitly cite supporting Episode IDs [EP_...] only if they appear in the context. "
        "When asked to compare subjects, state each subject's predominant affective state shown in the context. "
        "When asked about onset week or emotion masking, state clearly whether a recurring pattern or only "
        "isolated fluctuations exist, along with the start week if present. When asked for adjustments, provide "
        "practical regular-classroom teaching steps."
    )
    if language == "id":
        return (
            base_prompt
            + "\n\nCRITICAL LANGUAGE REQUIREMENT (BAHASA INDONESIA):\n"
            "Pertanyaan di atas diajukan dalam BAHASA INDONESIA. Anda WAJIB menulis seluruh jawaban dalam "
            "BAHASA INDONESIA yang natural, sopan, dan mudah dipahami guru (terjemahkan istilah kondisi emosi "
            "dan mata pelajaran secara alami ke Bahasa Indonesia, tanpa istilah klinis/medis)."
        )
    if language == "tr":
        return (
            base_prompt
            + "\n\nCRITICAL LANGUAGE REQUIREMENT (TÜRKÇE):\n"
            "Yukarıdaki soru TÜRKÇE sorulmuştur. Yanıtınızın tamamını yalnızca yukarıdaki bellek bağlamına "
            "dayanarak doğal, akıcı ve anlaşılır bir TÜRKÇE ile yazmanız ZORUNLUDUR (duygu durumlarını ve "
            "ders adlarını doğal Türkçeye çevirin; klinik veya tıbbi tanı terimleri kesinlikle kullanmayın)."
        )
    return base_prompt


def verify_ollama_connection(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model_name: str = DEFAULT_LLM_MODEL,
) -> List[str]:
    """Check that the local Ollama daemon is reachable and has `model_name` pulled."""
    tags_url = f"{ollama_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise ConnectionError(
            f"Could not connect to local Ollama server at {ollama_url}. "
            "Please open the Ollama desktop app or run `ollama serve` in a terminal, "
            f"and ensure `{model_name}` is pulled via `ollama pull {model_name}`."
        ) from exc

    available = [m.get("name", "") for m in data.get("models", [])]
    model_base = model_name.split(":")[0]
    has_model = any(name == model_name or name.startswith(f"{model_name}:") or name.startswith(f"{model_base}:") and model_name in name for name in available)
    if model_name not in available and f"{model_name}:latest" not in available and not has_model:
        raise ValueError(
            f"Ollama is running at {ollama_url}, but model '{model_name}' was not found locally. "
            f"Available models: {available}. Run:\n  ollama pull {model_name}"
        )
    return available


class PedagogicalRAGGenerator:
    """Local open-weight LLM generator wrapping Ollama `/api/chat` (plus `mock_smoke` for offline unit tests)."""

    def __init__(
        self,
        llm_backend: str = "ollama",
        model_name: str = DEFAULT_LLM_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        temperature: float = 0.1,
        seed: int = 42,
        max_tokens: int = 260,
        num_ctx: int = 4096,
        check_connection: bool = True,
    ) -> None:
        self.llm_backend = llm_backend
        self.model_name = model_name
        self.ollama_url = ollama_url.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx

        if llm_backend == "ollama":
            if check_connection:
                verify_ollama_connection(self.ollama_url, self.model_name)
        elif llm_backend != "mock_smoke":
            raise ValueError(f"Unsupported llm_backend: {llm_backend}")

    def _call_ollama(self, user_prompt: str) -> Tuple[str, Optional[int], Optional[int]]:
        """Execute non-streaming `/api/chat` call against local Ollama server."""
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "keep_alive": "15m",
                "options": {
                    "temperature": self.temperature,
                    "top_p": 0.9,
                    "seed": self.seed,
                    "num_ctx": self.num_ctx,
                    "num_predict": self.max_tokens,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama generation failed at {self.ollama_url}: {exc}") from exc

        msg = body.get("message", {}).get("content", "").strip()
        p_eval = body.get("prompt_eval_count")
        c_eval = body.get("eval_count")
        return msg, p_eval, c_eval

    @staticmethod
    def _mock_smoke_response(retrieval: RetrievalResult) -> str:
        """Deterministic context-echo response strictly for offline `--smoke-test` runs."""
        ep_slice = retrieval.retrieved_episode_ids[:3]
        ep_str = f" Evidence: {', '.join(ep_slice)}." if ep_slice else ""
        first_line = retrieval.context_text.splitlines()[0] if retrieval.context_text else ""
        pb = retrieval.playbook_card["strategy_summary"] if retrieval.playbook_card else ""
        return f"[Smoke-Test Grounded Response] {first_line[:220]} {pb[:160]}{ep_str}".strip()

    def generate(self, retrieval: RetrievalResult) -> GenerationResult:
        """Generate grounded classroom pedagogical answer from `RetrievalResult`."""
        lang = getattr(retrieval, "parsed_language", "en")
        user_prompt = build_user_prompt(retrieval.query, retrieval.context_text, language=lang)
        prompt_tokens_est = count_tokens_deterministic(SYSTEM_PROMPT) + count_tokens_deterministic(user_prompt)

        t0 = time.perf_counter()
        if self.llm_backend == "ollama":
            answer_text, p_eval, c_eval = self._call_ollama(user_prompt)
        else:
            answer_text = self._mock_smoke_response(retrieval)
            p_eval, c_eval = None, None
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        cited_ids = list(dict.fromkeys(EPISODE_ID_RE.findall(answer_text)))
        if cited_ids:
            valid_set = set(retrieval.retrieved_episode_ids)
            grounded_cnt = sum(1 for eid in cited_ids if eid in valid_set)
            grounding_prec: Optional[float] = round(grounded_cnt / len(cited_ids), 4)
        else:
            grounding_prec = None

        is_safe, flagged = check_non_clinical_safety(answer_text)

        return GenerationResult(
            variant=retrieval.variant,
            question=retrieval.query,
            answer_text=answer_text,
            model_name=self.model_name if self.llm_backend == "ollama" else "mock_smoke",
            llm_backend=self.llm_backend,
            prompt_tokens_est=prompt_tokens_est,
            prompt_eval_count_ollama=p_eval,
            eval_count_ollama=c_eval,
            generation_latency_ms=gen_ms,
            total_latency_ms=round(retrieval.latency_ms + gen_ms, 2),
            cited_episode_ids=cited_ids,
            citation_grounding_precision=grounding_prec,
            is_non_clinical_safe=is_safe,
            safety_flagged_terms=flagged,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-query generation test for Module 3 RAG.")
    parser.add_argument("--query", type=str, default="How has Student_05 evolved across the 8 weeks, and is emotion masking present?")
    parser.add_argument("--model", type=str, default=DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--smoke-test", action="store_true", help="Run lightweight offline generation check.")
    args = parser.parse_args()

    if args.smoke_test:
        dummy_ret = RetrievalResult(
            variant="V4_Full_Affective_GSW",
            query=args.query,
            parsed_student_id="Student_05",
            parsed_subject="Mathematics",
            parsed_query_type="Emotion_Masking_Detection",
            retrieved_docs=[{"doc_id": "GSW_ENTITY_Student_05", "text": "Sample GSW summary [Evidence: EP_S05_W03_D1_MATH]."}],
            context_text="[GSW Entity Workspace: Student_05 | Weeks 1-8] Consolidated Pattern: in Mathematics, shifted to Anxious_Stressed starting Week 3 [Evidence: EP_S05_W03_D1_MATH].",
            context_tokens=28,
            student_entity_precision=1.0,
            retrieved_episode_ids=["EP_S05_W03_D1_MATH"],
            latency_ms=2.1,
        )
        gen = PedagogicalRAGGenerator(llm_backend="mock_smoke", check_connection=False)
        out = gen.generate(dummy_ret)
        assert out.is_non_clinical_safe
        assert out.citation_grounding_precision == 1.0
        print("[SMOKE TEST PASSED] PedagogicalRAGGenerator prompt & grounding verified cleanly.")
        return

    from src.m3_rag.retriever import LocalAffectiveRAGRetriever

    retriever = LocalAffectiveRAGRetriever()
    generator = PedagogicalRAGGenerator(llm_backend="ollama", model_name=args.model, ollama_url=args.ollama_url)
    ret = retriever.retrieve(args.query)
    res = generator.generate(ret)
    print(json.dumps({"retrieval_tokens": ret.context_tokens, "retrieval_ms": ret.latency_ms, **res.to_dict()}, indent=2))


if __name__ == "__main__":
    main()
