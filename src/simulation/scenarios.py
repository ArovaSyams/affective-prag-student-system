"""Longitudinal 8-Week Classroom Curriculum & 24 Student Pedagogical Scenarios.

Defines:
  1. An 8-week academic calendar across 4 core subjects (Mathematics, Science,
     English_Language, History), 4 sessions per week = 32 sessions per student.
  2. Six longitudinal affective archetypes across 24 virtual regular classroom
     students (`Student_01`..`Student_24` mapped 1-to-1 to RAVDESS `Actor_01`..`Actor_24`).

All terminology and scenarios strictly target regular classroom pedagogical
monitoring (human-in-the-loop teacher decision support) without any clinical framing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CurriculumSessionSpec:
    """Specification for a single scheduled classroom session in the 8-week calendar."""

    week: int
    day_index: int  # 1=Monday, 2=Tuesday, 3=Wednesday, 4=Thursday
    day_of_week: str
    date_str: str
    session_window: str
    trigger_timestamp: str
    location: str
    subject: str
    topic: str
    activity_type: str
    trigger_event: str


@dataclass(frozen=True)
class StudentScenarioProfile:
    """Ground-truth longitudinal scenario profile for a virtual regular student."""

    student_id: str
    actor_id: int
    gender: str
    fold: int
    archetype_code: str
    archetype_name: str
    baseline_states: Tuple[str, ...]
    trigger_subjects: Tuple[str, ...]
    trigger_activities: Tuple[str, ...]
    onset_week: int
    end_week: int
    target_affect_state: str
    target_valence_group: str
    uses_emotion_masking: bool
    scenario_summary: str
    expected_pedagogical_recommendation: str


# ==============================================================================
# 1. 8-WEEK ACADEMIC CURRICULUM (4 SUBJECTS x 8 WEEKS = 32 SESSIONS)
# ==============================================================================
SUBJECT_SCHEDULE_META: Dict[str, Dict[str, object]] = {
    "Mathematics": {
        "day_index": 1,
        "day_of_week": "Monday",
        "session_window": "08:30-09:30",
        "trigger_timestamp": "08:54:12",
        "location": "Classroom_2A",
        "weekly_plan": [
            (1, "Real Numbers and Algebraic Expressions", "Interactive_Lecture", "Concept_Check_VAD"),
            (2, "Linear Equations in One Variable", "Guided_Practice", "Board_Solution_VAD"),
            (3, "Systems of Linear Equations", "Pop_Quiz", "Oral_Quiz_Answer_VAD"),
            (4, "Linear Inequalities and Graphing", "Pop_Quiz", "Oral_Quiz_Answer_VAD"),
            (5, "Quadratic Functions and Factoring", "Worksheet_Drill", "Think_Aloud_Step_VAD"),
            (6, "Quadratic Formula and Discriminant", "Pop_Quiz", "Oral_Quiz_Answer_VAD"),
            (7, "Polynomials and Rational Expressions", "Pop_Quiz", "Oral_Quiz_Answer_VAD"),
            (8, "Applied Mathematical Modeling Project", "Pop_Quiz", "Oral_Quiz_Answer_VAD"),
        ],
    },
    "Science": {
        "day_index": 2,
        "day_of_week": "Tuesday",
        "session_window": "10:00-11:00",
        "trigger_timestamp": "10:28:40",
        "location": "Science_Lab_1B",
        "weekly_plan": [
            (1, "Scientific Method and Measurement Precision", "Interactive_Lecture", "Hypothesis_Check_VAD"),
            (2, "Cell Structure and Membrane Transport", "Group_Discussion", "Peer_Explanation_VAD"),
            (3, "Stoichiometry and Chemical Balancing", "Lab_Experiment", "Lab_Troubleshooting_VAD"),
            (4, "Acid-Base Titration and pH Curves", "Lab_Experiment", "Lab_Troubleshooting_VAD"),
            (5, "Newtonian Kinematics and Force Vectors", "Lab_Experiment", "Lab_Troubleshooting_VAD"),
            (6, "Conservation of Energy and Calorimetry", "Lab_Experiment", "Lab_Troubleshooting_VAD"),
            (7, "Ohm's Law and Series-Parallel Circuits", "Lab_Experiment", "Lab_Troubleshooting_VAD"),
            (8, "Integrated Inquiry Science Showcase", "Lab_Experiment", "Lab_Troubleshooting_VAD"),
        ],
    },
    "English_Language": {
        "day_index": 3,
        "day_of_week": "Wednesday",
        "session_window": "11:15-12:15",
        "trigger_timestamp": "11:39:05",
        "location": "Language_Studio_2B",
        "weekly_plan": [
            (1, "Narrative Structure and Character Perspective", "Interactive_Lecture", "Reading_Reflection_VAD"),
            (2, "Main Idea and Inference in Nonfiction", "Group_Discussion", "Peer_Discussion_VAD"),
            (3, "Rhetorical Appeals and Persuasive Essays", "Guided_Practice", "Paragraph_Critique_VAD"),
            (4, "Impromptu Literary Symbolism Analysis", "Oral_Presentation", "Impromptu_QA_Response_VAD"),
            (5, "Comparative Poetry Tone and Metaphor", "Oral_Presentation", "Impromptu_QA_Response_VAD"),
            (6, "Counterargument Construction in Debate", "Oral_Presentation", "Impromptu_QA_Response_VAD"),
            (7, "Critical Synthesis of Unseen Passages", "Oral_Presentation", "Impromptu_QA_Response_VAD"),
            (8, "Final Persuasive Speech Seminar", "Oral_Presentation", "Impromptu_QA_Response_VAD"),
        ],
    },
    "History": {
        "day_index": 4,
        "day_of_week": "Thursday",
        "session_window": "13:30-14:30",
        "trigger_timestamp": "14:06:30",
        "location": "Classroom_2A",
        "weekly_plan": [
            (1, "Early Trade Networks and Maritime Routes", "Interactive_Lecture", "Timeline_Summary_VAD"),
            (2, "The Printing Press and Scientific Revolution", "Afternoon_Lecture", "Source_Reading_VAD"),
            (3, "Agrarian Shifts and Early Industrialization", "Afternoon_Lecture", "Source_Reading_VAD"),
            (4, "Steam Power and Urban Factory Systems", "Worksheet_Drill", "Document_Recall_VAD"),
            (5, "19th-Century Constitutional Reforms", "Worksheet_Drill", "Document_Recall_VAD"),
            (6, "Global Telegraphy and Transport Networks", "Afternoon_Lecture", "Source_Reading_VAD"),
            (7, "Economic Historiography and Primary Archives", "Worksheet_Drill", "Document_Recall_VAD"),
            (8, "Collaborative Historical Debate & Roleplay", "Group_Discussion", "Roleplay_Reflection_VAD"),
        ],
    },
}

SUBJECT_ORDER: Tuple[str, ...] = (
    "Mathematics",
    "Science",
    "English_Language",
    "History",
)


def build_8week_curriculum(start_monday: date = date(2026, 9, 7)) -> List[CurriculumSessionSpec]:
    """Generate the ordered list of 32 classroom sessions across 8 weeks."""
    sessions: List[CurriculumSessionSpec] = []
    for week in range(1, 9):
        week_monday = start_monday + timedelta(weeks=week - 1)
        for subject in SUBJECT_ORDER:
            meta = SUBJECT_SCHEDULE_META[subject]
            day_idx = int(meta["day_index"])
            session_date = week_monday + timedelta(days=day_idx - 1)
            plan_list: List[Tuple[int, str, str, str]] = meta["weekly_plan"]  # type: ignore[assignment]
            _, topic, activity_type, trigger_event = plan_list[week - 1]
            sessions.append(
                CurriculumSessionSpec(
                    week=week,
                    day_index=day_idx,
                    day_of_week=str(meta["day_of_week"]),
                    date_str=session_date.isoformat(),
                    session_window=str(meta["session_window"]),
                    trigger_timestamp=str(meta["trigger_timestamp"]),
                    location=str(meta["location"]),
                    subject=subject,
                    topic=topic,
                    activity_type=activity_type,
                    trigger_event=trigger_event,
                )
            )
    return sessions


# ==============================================================================
# 2. 24 VIRTUAL REGULAR STUDENT SCENARIO PROFILES (6 ARCHETYPES x 4 STUDENTS)
# ==============================================================================
def build_student_scenarios() -> Dict[str, StudentScenarioProfile]:
    """Map Student_01..Student_24 (Actor 01..24) to 6 balanced longitudinal archetypes."""
    profiles: Dict[str, StudentScenarioProfile] = {}

    # 4 students per archetype (2 male [odd], 2 female [even])
    archetype_assignments: Dict[int, str] = {
        1: "A_MATH_MASKED_ANXIETY",
        2: "A_MATH_MASKED_ANXIETY",
        5: "A_MATH_MASKED_ANXIETY",
        6: "A_MATH_MASKED_ANXIETY",
        3: "B_SCIENCE_MASKED_FRUSTRATION",
        4: "B_SCIENCE_MASKED_FRUSTRATION",
        7: "B_SCIENCE_MASKED_FRUSTRATION",
        8: "B_SCIENCE_MASKED_FRUSTRATION",
        9: "C_HISTORY_AFTERNOON_FATIGUE",
        10: "C_HISTORY_AFTERNOON_FATIGUE",
        13: "C_HISTORY_AFTERNOON_FATIGUE",
        14: "C_HISTORY_AFTERNOON_FATIGUE",
        11: "D_ENGLISH_ORAL_CONFUSION",
        12: "D_ENGLISH_ORAL_CONFUSION",
        15: "D_ENGLISH_ORAL_CONFUSION",
        16: "D_ENGLISH_ORAL_CONFUSION",
        17: "E_DRILL_BOREDOM_RECOVERY",
        18: "E_DRILL_BOREDOM_RECOVERY",
        21: "E_DRILL_BOREDOM_RECOVERY",
        22: "E_DRILL_BOREDOM_RECOVERY",
        19: "F_CONSISTENT_CONSTRUCTIVE",
        20: "F_CONSISTENT_CONSTRUCTIVE",
        23: "F_CONSISTENT_CONSTRUCTIVE",
        24: "F_CONSISTENT_CONSTRUCTIVE",
    }

    for actor_id in range(1, 25):
        student_id = f"Student_{actor_id:02d}"
        gender = "M" if actor_id % 2 == 1 else "F"
        fold = (actor_id - 1) // 4
        code = archetype_assignments[actor_id]

        if code == "A_MATH_MASKED_ANXIETY":
            prof = StudentScenarioProfile(
                student_id=student_id,
                actor_id=actor_id,
                gender=gender,
                fold=fold,
                archetype_code=code,
                archetype_name="Mathematics Pop-Quiz Masked Anxiety",
                baseline_states=("Calm_Receptive", "Focused_Attentive", "Engaged_Enthusiastic"),
                trigger_subjects=("Mathematics",),
                trigger_activities=("Pop_Quiz", "Worksheet_Drill"),
                onset_week=3,
                end_week=8,
                target_affect_state="Anxious_Stressed",
                target_valence_group="Negative_Needs_Support",
                uses_emotion_masking=True,
                scenario_summary=(
                    f"{student_id} demonstrates calm and engaged participation across Science, English_Language, "
                    f"and History, as well as during Weeks 1-2 of Mathematics. Starting in Week 3 through Week 8, "
                    f"{student_id} repeatedly experiences Anxious_Stressed states during Mathematics Pop_Quiz and "
                    f"timed assessment sessions, frequently exhibiting emotion masking (composed facial expression "
                    f"paired with stressed vocal prosody captured by the MS-CAM audio gate)."
                ),
                expected_pedagogical_recommendation=(
                    "Replace high-pressure timed pop quizzes with low-stakes formative check-ins, provide worked "
                    "example scaffolding before independent algebraic problem-solving, and conduct brief supportive "
                    "one-on-one check-ins despite composed facial appearance."
                ),
            )
        elif code == "B_SCIENCE_MASKED_FRUSTRATION":
            prof = StudentScenarioProfile(
                student_id=student_id,
                actor_id=actor_id,
                gender=gender,
                fold=fold,
                archetype_code=code,
                archetype_name="Science Laboratory Troubleshooting Frustration",
                baseline_states=("Focused_Attentive", "Engaged_Enthusiastic", "Calm_Receptive"),
                trigger_subjects=("Science",),
                trigger_activities=("Lab_Experiment",),
                onset_week=3,
                end_week=8,
                target_affect_state="Frustrated_Agitated",
                target_valence_group="Negative_Needs_Support",
                uses_emotion_masking=True,
                scenario_summary=(
                    f"{student_id} is consistently attentive and constructive in lecture and discussion sessions, "
                    f"including Weeks 1-2 of Science. From Week 3 to Week 8, {student_id} exhibits recurring "
                    f"Frustrated_Agitated states specifically during hands-on Science Lab_Experiment sessions "
                    f"(often masking frustration visually while vocal prosody reflects agitation during troubleshooting)."
                ),
                expected_pedagogical_recommendation=(
                    "Break multi-step laboratory protocols into modular sub-tasks with intermediate verification "
                    "checkpoints, and pair the student with a collaborative lab partner during quantitative setups."
                ),
            )
        elif code == "C_HISTORY_AFTERNOON_FATIGUE":
            prof = StudentScenarioProfile(
                student_id=student_id,
                actor_id=actor_id,
                gender=gender,
                fold=fold,
                archetype_code=code,
                archetype_name="Afternoon History Lecture Fatigue & Disengagement",
                baseline_states=("Calm_Receptive", "Focused_Attentive", "Engaged_Enthusiastic"),
                trigger_subjects=("History",),
                trigger_activities=("Afternoon_Lecture", "Worksheet_Drill"),
                onset_week=2,
                end_week=7,
                target_affect_state="Fatigued_Disengaged",
                target_valence_group="Negative_Needs_Support",
                uses_emotion_masking=False,
                scenario_summary=(
                    f"{student_id} maintains strong focus and engagement during morning and midday classes "
                    f"(Mathematics, Science, English_Language). However, during Weeks 2-7 in afternoon History "
                    f"sessions (13:30-14:30 Afternoon_Lecture and Worksheet_Drill), {student_id} consistently shows "
                    f"Fatigued_Disengaged states before re-engaging in Week 8 during interactive roleplay."
                ),
                expected_pedagogical_recommendation=(
                    "Incorporate active retrieval prompts, short collaborative source discussions, and movement-based "
                    "or roleplay activities during afternoon History blocks to counter post-lunch cognitive fatigue."
                ),
            )
        elif code == "D_ENGLISH_ORAL_CONFUSION":
            prof = StudentScenarioProfile(
                student_id=student_id,
                actor_id=actor_id,
                gender=gender,
                fold=fold,
                archetype_code=code,
                archetype_name="English Oral Presentation & Impromptu QA Confusion",
                baseline_states=("Calm_Receptive", "Engaged_Enthusiastic", "Focused_Attentive"),
                trigger_subjects=("English_Language",),
                trigger_activities=("Oral_Presentation",),
                onset_week=4,
                end_week=8,
                target_affect_state="Confused_Startled",
                target_valence_group="Neutral_Needs_Clarification",
                uses_emotion_masking=True,
                scenario_summary=(
                    f"{student_id} performs comfortably during guided reading and small-group discussions in Weeks 1-3 "
                    f"of English_Language as well as in STEM subjects. Starting in Week 4 through Week 8, when "
                    f"English_Language transitions to Oral_Presentation with impromptu analytical questions, "
                    f"{student_id} repeatedly exhibits Confused_Startled states (with vocal hesitation and masking)."
                ),
                expected_pedagogical_recommendation=(
                    "Provide structured graphic organizers, key analytical vocabulary prompts in advance, and a "
                    "30-second think-time buffer before impromptu oral questioning in English seminars."
                ),
            )
        elif code == "E_DRILL_BOREDOM_RECOVERY":
            prof = StudentScenarioProfile(
                student_id=student_id,
                actor_id=actor_id,
                gender=gender,
                fold=fold,
                archetype_code=code,
                archetype_name="Mid-Semester Routine Worksheet Boredom with Week-8 Recovery",
                baseline_states=("Engaged_Enthusiastic", "Calm_Receptive", "Focused_Attentive"),
                trigger_subjects=("Mathematics", "History"),
                trigger_activities=("Worksheet_Drill", "Afternoon_Lecture"),
                onset_week=4,
                end_week=7,
                target_affect_state="Bored_Averse",
                target_valence_group="Negative_Needs_Support",
                uses_emotion_masking=False,
                scenario_summary=(
                    f"{student_id} is highly engaged during interactive lectures and inquiry labs in Weeks 1-3. "
                    f"Between Weeks 4 and 7, during repetitive Worksheet_Drill and passive lecture sessions in "
                    f"Mathematics and History, {student_id} displays Bored_Averse states, followed by a clear "
                    f"recovery to Engaged_Enthusiastic in Week 8 when applied project and debate activities begin."
                ),
                expected_pedagogical_recommendation=(
                    "Replace repetitive drill worksheets with challenge-tiered inquiry tasks, real-world modeling "
                    "problems, and peer debate formats to sustain intrinsic motivation."
                ),
            )
        else:
            prof = StudentScenarioProfile(
                student_id=student_id,
                actor_id=actor_id,
                gender=gender,
                fold=fold,
                archetype_code=code,
                archetype_name="Resilient & Consistently Constructive Baseline Learner",
                baseline_states=("Focused_Attentive", "Calm_Receptive", "Engaged_Enthusiastic"),
                trigger_subjects=(),
                trigger_activities=(),
                onset_week=0,
                end_week=0,
                target_affect_state="Calm_Receptive",
                target_valence_group="Positive_Constructive",
                uses_emotion_masking=False,
                scenario_summary=(
                    f"{student_id} maintains stable, constructive affective states (Focused_Attentive, "
                    f"Calm_Receptive, and Engaged_Enthusiastic) across all 4 subjects over the 8-week period, "
                    f"demonstrating healthy self-regulation without recurring distress or disengagement patterns."
                ),
                expected_pedagogical_recommendation=(
                    "Continue current instructional pacing; offer optional enrichment extensions and peer-mentoring "
                    "opportunities during group activities."
                ),
            )

        profiles[student_id] = prof

    return profiles


def scenarios_to_serializable(profiles: Dict[str, StudentScenarioProfile]) -> Dict[str, dict]:
    """Convert StudentScenarioProfile dictionary into JSON-serializable dict."""
    return {sid: asdict(p) for sid, p in profiles.items()}
