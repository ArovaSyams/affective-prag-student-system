"""Neocortical Operator for Module 2 (Generative Semantic Workspace - GSW).

Implements the Neocortical Operator component inspired by Rajesh et al. (2026,
arXiv:2511.07587, `roychowdhuryresearch/gsw-memory`), adapted for multimodal
classroom pedagogical monitoring.

Maps raw daily classroom telemetry episodes (`daily_classroom_episodes.jsonl`)
into structured, actor-centric `SemanticEventNode` representations capturing:
  - Actor entity & demographic metadata
  - Educational action predicate & curriculum topic object
  - Multimodal affective state role (academic affect, valence, confidence)
  - MS-CAM gating role (audio attention weight, emotion-masking flag, modality dominance)
  - Spatio-temporal coordinates (week, day, date, time window, subject, classroom)

Strictly operates on observable LMS + M1 sensor telemetry without accessing
held-out `scenario_ground_truth`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

CONSTRUCTIVE_STATES: Tuple[str, ...] = (
    "Calm_Receptive",
    "Focused_Attentive",
    "Engaged_Enthusiastic",
)

AFFECT_SEVERITY_WEIGHTS: Dict[str, float] = {
    "Engaged_Enthusiastic": 0.10,
    "Calm_Receptive": 0.10,
    "Focused_Attentive": 0.15,
    "Confused_Startled": 0.55,
    "Bored_Averse": 0.70,
    "Fatigued_Disengaged": 0.75,
    "Frustrated_Agitated": 0.90,
    "Anxious_Stressed": 0.95,
}


def count_tokens_deterministic(text: str) -> int:
    """Count word and punctuation tokens deterministically (BPE-comparable without network calls)."""
    if not text:
        return 0
    return len(re.findall(r"\w+|[^\w\s]", text))


@dataclass(frozen=True)
class SemanticRoles:
    """Structured semantic roles extracted from a single classroom interaction episode."""

    predicate_action: str
    activity_type: str
    trigger_event: str
    topic_object: str
    affective_state: str
    valence_group: str
    confidence: float
    mscam_audio_gate: float
    emotion_masking_detected: bool
    modality_dominance: str
    affective_salience: float


@dataclass(frozen=True)
class SpatioTemporalCoords:
    """Spatial, curriculum-domain, and temporal coordinates of a classroom episode."""

    week: int
    day_index: int
    day_of_week: str
    date: str
    session_window: str
    trigger_timestamp: str
    subject_domain: str
    classroom_location: str


@dataclass(frozen=True)
class SemanticEventNode:
    """Output unit of the Neocortical Operator representing one structured episodic observation."""

    node_id: str
    episode_id: str
    actor_entity: str
    actor_id: int
    gender: str
    semantic_roles: SemanticRoles
    spatio_temporal_coords: SpatioTemporalCoords
    vector_row_index: int
    raw_chunk_text: str
    raw_chunk_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


class NeocorticalOperator:
    """Extracts structured `SemanticEventNode` graphs from raw daily classroom episodes."""

    @staticmethod
    def determine_modality_dominance(audio_gate: float) -> str:
        """Classify cross-modal attention balance from MS-CAM audio gate weight."""
        if audio_gate >= 0.60:
            return "Acoustic_Prosody_Dominant"
        if audio_gate <= 0.40:
            return "Visual_Facial_Dominant"
        return "Balanced_Audiovisual"

    @staticmethod
    def compute_affective_salience(
        affect_state: str,
        confidence: float,
        audio_gate: float,
        masking_flag: bool,
    ) -> float:
        """Compute episodic salience score in [0, 1] for hippocampal consolidation weighting."""
        base_sev = AFFECT_SEVERITY_WEIGHTS.get(affect_state, 0.30)
        masking_boost = 0.15 if masking_flag else 0.0
        gate_boost = 0.10 * max(0.0, audio_gate - 0.50)
        salience = base_sev * (0.65 + 0.35 * confidence) + masking_boost + gate_boost
        return round(float(min(1.0, max(0.05, salience))), 4)

    @staticmethod
    def format_verbatim_raw_chunk(episode: dict) -> str:
        """Format a single raw daily episode into a standard text chunk (for Naive Chunk RAG baseline)."""
        lms = episode["lms_schedule_context"]
        tel = episode["m1_affective_telemetry"]
        return (
            f"[Episode {episode['episode_id']}] Student: {episode['student_id']} (Gender: {episode['gender']}) | "
            f"Time: Week {lms['week']}, {lms['day_of_week']} ({lms['date']} {lms['session_window']}, "
            f"trigger @ {lms['trigger_timestamp']}) | Location: {lms['location']} | "
            f"Subject: {lms['subject']} | Activity: {lms['activity_type']} | Topic: {lms['topic']} | "
            f"Affective Telemetry: {tel['auto_telemetry_note']}"
        )

    def extract_node(self, episode: dict) -> SemanticEventNode:
        """Map one raw classroom episode dictionary into a structured `SemanticEventNode`."""
        lms = episode["lms_schedule_context"]
        tel = episode["m1_affective_telemetry"]

        affect_state = str(tel["pred_academic_state"])
        valence_group = str(tel["pred_valence_group"])
        confidence = round(float(tel["confidence"]), 4)
        audio_gate = round(float(tel["audio_att_weight"]), 4)
        masking_flag = bool(tel["emotion_masking_flag"])

        modality_dom = self.determine_modality_dominance(audio_gate)
        salience = self.compute_affective_salience(
            affect_state=affect_state,
            confidence=confidence,
            audio_gate=audio_gate,
            masking_flag=masking_flag,
        )

        predicate_action = f"engaged_in_{lms['activity_type']}_via_{lms['trigger_event']}"
        raw_chunk_text = self.format_verbatim_raw_chunk(episode)
        raw_tokens = count_tokens_deterministic(raw_chunk_text)

        roles = SemanticRoles(
            predicate_action=predicate_action,
            activity_type=str(lms["activity_type"]),
            trigger_event=str(lms["trigger_event"]),
            topic_object=str(lms["topic"]),
            affective_state=affect_state,
            valence_group=valence_group,
            confidence=confidence,
            mscam_audio_gate=audio_gate,
            emotion_masking_detected=masking_flag,
            modality_dominance=modality_dom,
            affective_salience=salience,
        )

        coords = SpatioTemporalCoords(
            week=int(lms["week"]),
            day_index=int(lms["day_index"]),
            day_of_week=str(lms["day_of_week"]),
            date=str(lms["date"]),
            session_window=str(lms["session_window"]),
            trigger_timestamp=str(lms["trigger_timestamp"]),
            subject_domain=str(lms["subject"]),
            classroom_location=str(lms["location"]),
        )

        return SemanticEventNode(
            node_id=f"NODE_{episode['episode_id']}",
            episode_id=str(episode["episode_id"]),
            actor_entity=str(episode["student_id"]),
            actor_id=int(episode["actor_id"]),
            gender=str(episode["gender"]),
            semantic_roles=roles,
            spatio_temporal_coords=coords,
            vector_row_index=int(episode["vector_row_index"]),
            raw_chunk_text=raw_chunk_text,
            raw_chunk_tokens=raw_tokens,
        )

    def process_episode_stream(self, episodes: List[dict]) -> List[SemanticEventNode]:
        """Extract ordered `SemanticEventNode`s across all classroom episodes."""
        return [self.extract_node(ep) for ep in episodes]
