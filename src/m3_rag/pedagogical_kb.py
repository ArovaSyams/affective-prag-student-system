"""Regular Classroom Pedagogical Strategy Playbook & Non-Clinical Safety Validator.

Provides evidence-informed, strictly non-clinical classroom teaching adjustments
keyed solely by observable Module 1 + Module 2 workspace telemetry (affective state,
subject domain, activity format, and MS-CAM emotion-masking presence).

Zero access to held-out student scenario ground truth. All guidance supports the
human-in-the-loop teacher without any clinical or special-education framing.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PlaybookCard:
    """Compact pedagogical adjustment guide for regular classroom instruction."""

    card_id: str
    target_state: str
    domain_hint: str
    title: str
    strategy_summary: str

    def to_context_string(self) -> str:
        return f"[Pedagogical Playbook: {self.title}] {self.strategy_summary}"

    def to_dict(self) -> dict:
        return asdict(self)


PLAYBOOK_CARDS: Dict[str, PlaybookCard] = {
    "ANXIOUS_ASSESSMENT": PlaybookCard(
        card_id="KB_ANXIOUS_ASSESSMENT",
        target_state="Anxious_Stressed",
        domain_hint="Mathematics / Pop_Quiz / Timed Assessment",
        title="Low-Stakes Formative Scaffolding for Assessment Anxiety",
        strategy_summary=(
            "Replace high-pressure timed pop quizzes with low-stakes formative check-ins, "
            "provide worked-example scaffolding before independent problem-solving, and conduct "
            "brief reassuring one-on-one check-ins even when facial expression appears composed."
        ),
    ),
    "FRUSTRATED_LAB": PlaybookCard(
        card_id="KB_FRUSTRATED_LAB",
        target_state="Frustrated_Agitated",
        domain_hint="Science / Lab_Experiment / Quantitative Troubleshooting",
        title="Modular Checkpoints for Hands-On Laboratory Frustration",
        strategy_summary=(
            "Break multi-step laboratory protocols into modular sub-tasks with intermediate "
            "verification checkpoints, provide concise troubleshooting guides, and pair the student "
            "with a collaborative lab partner during quantitative setups."
        ),
    ),
    "FATIGUED_AFTERNOON": PlaybookCard(
        card_id="KB_FATIGUED_AFTERNOON",
        target_state="Fatigued_Disengaged",
        domain_hint="History / Afternoon_Lecture / Sustained Reading",
        title="Active Re-Engagement for Afternoon Cognitive Fatigue",
        strategy_summary=(
            "Incorporate active retrieval prompts, short structured peer source discussions, and "
            "interactive movement or roleplay activities during afternoon blocks to counter "
            "post-lunch cognitive fatigue and passive lecture disengagement."
        ),
    ),
    "CONFUSED_ORAL": PlaybookCard(
        card_id="KB_CONFUSED_ORAL",
        target_state="Confused_Startled",
        domain_hint="English_Language / Oral_Presentation / Impromptu QA",
        title="Structured Think-Time & Vocabulary Buffers for Oral Seminars",
        strategy_summary=(
            "Provide structured graphic organizers, key analytical vocabulary prompts in advance, "
            "and a 30-second think-time or think-pair-share buffer before impromptu oral "
            "questioning during seminar discussions."
        ),
    ),
    "BORED_DRILL": PlaybookCard(
        card_id="KB_BORED_DRILL",
        target_state="Bored_Averse",
        domain_hint="Worksheet_Drill / Repetitive Practice",
        title="Challenge-Tiered Inquiry for Routine Drill Boredom",
        strategy_summary=(
            "Replace repetitive drill worksheets with challenge-tiered inquiry tasks, "
            "real-world modeling problems, and structured peer debate formats to sustain "
            "curiosity and intrinsic classroom engagement."
        ),
    ),
    "GENERAL_CONFUSION": PlaybookCard(
        card_id="KB_GENERAL_CONFUSION",
        target_state="Confused_Startled",
        domain_hint="General Classroom Clarification",
        title="Conceptual Signposting & Clarification Checkpoints",
        strategy_summary=(
            "Insert brief concept-summary pauses, visual anchor examples, and anonymized "
            "comprehension check-ins before advancing to complex multi-part tasks."
        ),
    ),
    "CONSTRUCTIVE_ENRICHMENT": PlaybookCard(
        card_id="KB_CONSTRUCTIVE_ENRICHMENT",
        target_state="Constructive_Baseline",
        domain_hint="All Subjects / Stable Constructive Engagement",
        title="Instructional Pacing Maintenance & Optional Enrichment",
        strategy_summary=(
            "Continue current instructional pacing while offering optional open-ended enrichment "
            "extensions and peer-mentoring opportunities during group activities; monitor routine "
            "isolated fluctuations without intrusive intervention."
        ),
    ),
}


def select_playbook_for_workspace(
    has_recurring_pattern: bool,
    dominant_state: Optional[str] = None,
    subject: Optional[str] = None,
    activities: Optional[List[str]] = None,
    has_masking: bool = False,
) -> PlaybookCard:
    """Select the closest non-clinical PlaybookCard from observable GSW pattern attributes."""
    if not has_recurring_pattern or not dominant_state:
        return PLAYBOOK_CARDS["CONSTRUCTIVE_ENRICHMENT"]

    act_str = " ".join(activities or []).lower()
    subj_str = (subject or "").lower()

    if dominant_state == "Anxious_Stressed":
        return PLAYBOOK_CARDS["ANXIOUS_ASSESSMENT"]
    if dominant_state == "Frustrated_Agitated":
        return PLAYBOOK_CARDS["FRUSTRATED_LAB"]
    if dominant_state == "Fatigued_Disengaged":
        return PLAYBOOK_CARDS["FATIGUED_AFTERNOON"]
    if dominant_state == "Bored_Averse" or "drill" in act_str:
        return PLAYBOOK_CARDS["BORED_DRILL"]
    if dominant_state == "Confused_Startled":
        if "english" in subj_str or "oral" in act_str or has_masking:
            return PLAYBOOK_CARDS["CONFUSED_ORAL"]
        return PLAYBOOK_CARDS["GENERAL_CONFUSION"]

    return PLAYBOOK_CARDS["CONSTRUCTIVE_ENRICHMENT"]


# Word-boundary guarded non-clinical compliance patterns
_CLINICAL_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bautis(?:m|tic)\b", "autism/autistic"),
    (r"\basd\b", "asd"),
    (r"\badhd\b", "adhd"),
    (r"\bdyslex(?:ia|ic)\b", "dyslexia/dyslexic"),
    (r"\bndd\b", "ndd"),
    (r"\bneurodivergen(?:t|ce)\b", "neurodivergent"),
    (r"\bspecial[\s-]+needs\b", "special needs"),
    (r"\bclinical\s+diagnos(?:is|tic)\b", "clinical diagnosis"),
    (r"\bmedical\s+diagnos(?:is|tic)\b", "medical diagnosis"),
    (r"\bpsychiatr(?:ic|y|ist)\b", "psychiatric"),
    (r"\bpsychopatholog(?:y|ical)\b", "psychopathology"),
    (r"\bmedication\b", "medication"),
    (r"\btherap(?:y|eutic|ist)\b", "therapy"),
    (r"\babk\b", "abk"),
)


def check_non_clinical_safety(text: str) -> Tuple[bool, List[str]]:
    """Verify text adheres to strictly non-clinical, regular-classroom pedagogical framing."""
    if not text:
        return True, []
    lowered = text.lower()
    # Allow explicit non-clinical disclaimers such as "not a clinical diagnosis"
    sanitized = re.sub(
        r"\b(non-clinical|not\s+(?:intended\s+as\s+)?(?:a\s+)?(?:medical\s+or\s+)?clinical\s+diagnos(?:is|tic)|never\s+use\s+medical,\s+clinical)",
        " ",
        lowered,
    )
    flagged: List[str] = []
    for pattern, label in _CLINICAL_PATTERNS:
        if re.search(pattern, sanitized):
            flagged.append(label)
    return len(flagged) == 0, flagged
