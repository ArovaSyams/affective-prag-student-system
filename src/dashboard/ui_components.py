"""Natural-Language UI Formatters, CSS Styling & Interactive Plotly Charts for Module 4.

Eliminates raw code identifiers (`Anxious_Stressed`, `English_Language`, `Pop_Quiz`,
`EP_S01_...`, `[GSW Entity Workspace...]`) from the teacher interface, presenting
clean, human-readable educational insights and modern visualizations.
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import ID_TO_ACADEMIC_STATE, ID_TO_EMOTION
from src.m2_gsw.operator import AFFECT_SEVERITY_WEIGHTS, CONSTRUCTIVE_STATES

# ==============================================================================
# 1. NATURAL LANGUAGE TRANSLATION & HUMANIZATION HELPERS
# ==============================================================================
STATE_LABELS: Dict[str, str] = {
    "Engaged_Enthusiastic": "Engaged & Enthusiastic",
    "Calm_Receptive": "Calm & Receptive",
    "Focused_Attentive": "Focused & Attentive",
    "Confused_Startled": "Confused (Needs Clarification)",
    "Bored_Averse": "Bored & Disengaged",
    "Fatigued_Disengaged": "Fatigued & Disengaged",
    "Frustrated_Agitated": "Frustrated & Agitated",
    "Anxious_Stressed": "Anxious & Stressed",
    "Constructive_Baseline": "Consistent Positive Engagement",
}

EMOTION_LABELS: Dict[str, str] = {
    "neutral": "Composed / Neutral",
    "calm": "Calm",
    "happy": "Happy / Positive",
    "sad": "Low-Energy / Sad",
    "angry": "Tense / Frustrated",
    "fearful": "Stressed / Anxious",
    "disgust": "Averse / Bored",
    "surprised": "Hesitant / Surprised",
}

SUBJECT_LABELS: Dict[str, str] = {
    "Mathematics": "Mathematics",
    "Science": "Science",
    "English_Language": "English Language",
    "History": "History",
    "All_Subjects": "All Subjects",
    "Multi_Subject": "Multiple Subjects",
    "None_Constructive": "All Subjects (Stable)",
    "None_Control": "All Subjects (Stable)",
}

ACTIVITY_LABELS: Dict[str, str] = {
    "Pop_Quiz": "Pop Quiz",
    "Lab_Experiment": "Lab Experiment",
    "Oral_Presentation": "Oral Presentation",
    "Afternoon_Lecture": "Afternoon Lecture",
    "Worksheet_Drill": "Worksheet Drill",
    "Interactive_Lecture": "Interactive Lecture",
    "Guided_Practice": "Guided Practice",
    "Group_Discussion": "Group Discussion",
}

VARIANT_LABELS: Dict[str, str] = {
    "V4_Full_Affective_GSW": "Proposed Affective Memory (GSW)",
    "V3_Visual_Only_GSW": "Face-Only Memory (No Voice Gate)",
    "V2_Filtered_Naive_Top8": "Standard Raw Log RAG (Top-8)",
    "V1_Pure_Dense_Naive": "Unfiltered Raw Log RAG",
    "cvt_mscam_fusion": "Proposed Dual-Stream CvT + MS-CAM",
    "cvt_concat_fusion": "Static Concat Fusion",
    "cvt_face_only": "Visual Face-Only CvT",
    "cvt_audio_only": "Acoustic Voice-Only CvT",
}

STATE_COLORS: Dict[str, str] = {
    "Engaged_Enthusiastic": "#059669",
    "Calm_Receptive": "#10b981",
    "Focused_Attentive": "#0284c7",
    "Confused_Startled": "#d97706",
    "Bored_Averse": "#ea580c",
    "Fatigued_Disengaged": "#e11d48",
    "Frustrated_Agitated": "#dc2626",
    "Anxious_Stressed": "#b91c1c",
}

SUBJECT_LINE_COLORS: Dict[str, str] = {
    "Mathematics": "#dc2626",
    "Science": "#2563eb",
    "English_Language": "#7c3aed",
    "History": "#d97706",
}


def humanize_state(state: str) -> str:
    """Convert internal state code (`Anxious_Stressed`) into natural English."""
    if not state:
        return "Balanced Engagement"
    return STATE_LABELS.get(str(state), str(state).replace("_", " "))


def humanize_emotion(emotion: str) -> str:
    """Convert raw RAVDESS emotion (`fearful`) into natural classroom description."""
    return EMOTION_LABELS.get(str(emotion).lower(), str(emotion).title())


def humanize_subject(subject: str) -> str:
    """Convert internal subject code (`English_Language`) into natural English."""
    if not subject:
        return "All Subjects"
    return SUBJECT_LABELS.get(str(subject), str(subject).replace("_", " "))


def humanize_activity(activity: str) -> str:
    """Convert internal activity code (`Pop_Quiz`) into natural English."""
    if not activity:
        return "Classroom Activity"
    return ACTIVITY_LABELS.get(str(activity), str(activity).replace("_", " "))


def humanize_student(student_id: str) -> str:
    """Convert `Student_01` into `Student 01`."""
    m = re.match(r"Student_(\d+)", str(student_id))
    if m:
        return f"Student {int(m.group(1)):02d}"
    return str(student_id).replace("_", " ")


def humanize_variant(variant: str) -> str:
    """Convert internal ablation variant code into a clear presentation label."""
    return VARIANT_LABELS.get(str(variant), str(variant).replace("_", " "))


def humanize_focus_tag(tag: str) -> str:
    """Convert `Needs_Pedagogical_Scaffolding_Mathematics_Anxious_Stressed` to natural text."""
    if not tag or tag == "Consistent_Constructive_Monitoring":
        return "On Track — Consistent Positive Engagement"
    cleaned = tag.replace("Needs_Pedagogical_Scaffolding_", "")
    for subj_key, subj_val in SUBJECT_LABELS.items():
        if cleaned.startswith(subj_key + "_"):
            state_part = cleaned[len(subj_key) + 1 :]
            return f"Support Needed in {subj_val} ({humanize_state(state_part)})"
    return cleaned.replace("_", " ")


def humanize_prose_text(text: str, language: str = "en") -> str:
    """Replace internal snake_case tokens inside generated text with natural EN/ID/TR labels."""
    if not text:
        return ""
    out = str(text)
    if language == "id":
        out = re.sub(r"\bStudent_(\d{2})\b", r"Siswa \1", out)
        id_states = {
            "Engaged_Enthusiastic": "Antusias & Terlibat Aktif",
            "Calm_Receptive": "Tenang & Reseptif",
            "Focused_Attentive": "Fokus & Perhatian",
            "Confused_Startled": "Bingung (Butuh Penjelasan)",
            "Bored_Averse": "Bosan & Kurang Tertarik",
            "Fatigued_Disengaged": "Lelah & Kurang Fokus",
            "Frustrated_Agitated": "Frustrasi & Gelisah",
            "Anxious_Stressed": "Cemas & Tertekan",
            "Constructive_Baseline": "Keterlibatan Positif Stabil",
        }
        id_subjs = {
            "Mathematics": "Matematika",
            "Science": "Sains",
            "English_Language": "Bahasa Inggris",
            "History": "Sejarah",
            "All_Subjects": "Semua Mata Pelajaran",
        }
        id_acts = {
            "Pop_Quiz": "Kuis Mendadak",
            "Lab_Experiment": "Praktikum Laboratorium",
            "Oral_Presentation": "Presentasi Lisan",
            "Afternoon_Lecture": "Kelas Siang",
            "Worksheet_Drill": "Latihan Soal",
            "Interactive_Lecture": "Kuliah Interaktif",
            "Guided_Practice": "Latihan Terbimbing",
            "Group_Discussion": "Diskusi Kelompok",
        }
        for code, label in {**id_states, **id_subjs, **id_acts}.items():
            out = re.sub(rf"\b{re.escape(code)}\b", label, out)
    elif language == "tr":
        out = re.sub(r"\bStudent_(\d{2})\b", r"Öğrenci \1", out)
        tr_states = {
            "Engaged_Enthusiastic": "İlgili ve Hevesli",
            "Calm_Receptive": "Sakin ve Alıcı",
            "Focused_Attentive": "Odaklanmış ve Dikkatli",
            "Confused_Startled": "Kafası Karışık (Açıklama Gerekiyor)",
            "Bored_Averse": "Sıkılmış ve İlgisiz",
            "Fatigued_Disengaged": "Yorgun ve Kopuk",
            "Frustrated_Agitated": "Öfkeli ve Huzursuz",
            "Anxious_Stressed": "Kaygılı ve Stresli",
            "Constructive_Baseline": "Tutarlı Olumlu Katılım",
        }
        tr_subjs = {
            "Mathematics": "Matematik",
            "Science": "Fen Bilimleri",
            "English_Language": "İngilizce",
            "History": "Tarih",
            "All_Subjects": "Tüm Dersler",
        }
        tr_acts = {
            "Pop_Quiz": "Sürpriz Kısa Sınav",
            "Lab_Experiment": "Laboratuvar Deneyi",
            "Oral_Presentation": "Sözlü Sunum",
            "Afternoon_Lecture": "Öğleden Sonra Dersi",
            "Worksheet_Drill": "Çalışma Kağıdı Alıştırması",
            "Interactive_Lecture": "Etkileşimli Ders",
            "Guided_Practice": "Rehberli Uygulama",
            "Group_Discussion": "Grup Tartışması",
        }
        for code, label in {**tr_states, **tr_subjs, **tr_acts}.items():
            out = re.sub(rf"\b{re.escape(code)}\b", label, out)
    else:
        out = re.sub(r"\bStudent_(\d{2})\b", r"Student \1", out)
        for code, label in STATE_LABELS.items():
            out = re.sub(rf"\b{re.escape(code)}\b", label, out)
        for code, label in SUBJECT_LABELS.items():
            out = re.sub(rf"\b{re.escape(code)}\b", label, out)
        for code, label in ACTIVITY_LABELS.items():
            out = re.sub(rf"\b{re.escape(code)}\b", label, out)

    out = out.replace("Negative_Needs_Support", "Support Needed")
    out = out.replace("Neutral_Needs_Clarification", "Clarification Needed")
    out = out.replace("Positive_Constructive", "Positive Engagement")
    out = out.replace("Neutral_Constructive", "Focused Engagement")
    return out


def format_episode_option_label(ep: dict) -> str:
    """Format an episode dictionary as a natural, scannable option for dropdown menus."""
    lms = ep["lms_schedule_context"]
    tel = ep["m1_affective_telemetry"]
    wk = int(lms["week"])
    subj = humanize_subject(lms["subject"])
    act = humanize_activity(lms["activity_type"])
    state = humanize_state(tel["pred_academic_state"])
    mask_tag = " • Hidden Masking" if bool(tel["emotion_masking_flag"]) else ""
    live_tag = " [New Live Session]" if ep.get("is_live_sandbox") else ""
    return f"Week {wk} • {subj} ({act}) — {state}{mask_tag}{live_tag}"


def build_natural_student_narrative(ws: dict) -> str:
    """Synthesize a clean, natural-English executive paragraph for a student's profile."""
    sid_label = humanize_student(ws.get("student_id", ""))
    max_wk = int(ws.get("last_reconciled_week", 8))
    c_pct = float(ws.get("constructive_episode_ratio", 1.0)) * 100.0
    total_eps = int(ws.get("total_episodes_logged", 32))
    mask_cnt = int(ws.get("total_emotion_masking_episodes", 0))
    pats = ws.get("consolidated_recurring_patterns", [])
    baseline = [humanize_state(s) for s in ws.get("weeks_1_2_baseline_states", [])[:2]]
    base_str = " and ".join(baseline) if baseline else "Calm & Receptive"

    if not pats:
        mask_note = (
            f" ({mask_cnt} isolated vocal-stress moments were noted but did not form a recurring pattern)."
            if mask_cnt > 0
            else " with aligned facial and vocal expressions throughout."
        )
        return (
            f"Across Weeks 1–{max_wk} ({total_eps} recorded sessions), <b>{sid_label}</b> maintained stable, "
            f"positive classroom engagement in <b>{c_pct:.0f}%</b> of lessons, primarily demonstrating "
            f"<b>{base_str}</b> states across all subjects{mask_note}"
        )

    p0 = pats[0]
    subj = humanize_subject(p0.get("subject", ""))
    state = humanize_state(p0.get("dominant_affect_state", ""))
    acts = ", ".join(humanize_activity(a) for a in p0.get("trigger_activities", []))
    onset_w = int(p0.get("onset_week", 3))
    last_w = int(p0.get("last_active_week", max_wk))
    p_mask = int(p0.get("emotion_masking_episodes_count", 0))
    p_gate = float(p0.get("mean_mscam_audio_gate", 0.0)) * 100.0
    recovered = bool(p0.get("week_8_recovery_observed", False))

    mask_sentence = (
        f" Notably, <b>{p_mask}</b> of these sessions involved <b>hidden emotion masking</b> "
        f"(maintaining a composed facial appearance while vocal tension averaged <b>{p_gate:.0f}%</b>)."
        if p_mask > 0
        else " Facial and vocal cues remained directly aligned during these sessions."
    )
    rec_sentence = (
        " By Week 8, the student recovered to positive, constructive participation during collaborative activities."
        if recovered
        else " Targeted instructional scaffolding is recommended during upcoming sessions in this subject."
    )

    return (
        f"<b>{sid_label}</b> began Weeks 1–2 with positive engagement (<b>{base_str}</b>) and maintained "
        f"constructive participation in <b>{c_pct:.0f}%</b> of all {total_eps} recorded classes. "
        f"However, from <b>Week {onset_w} to Week {last_w}</b> during <b>{subj}</b> ({acts}), "
        f"the student experienced a recurring shift toward <b>{state}</b>.{mask_sentence}{rec_sentence}"
    )


def build_natural_subject_card(ws: dict, subject: str) -> Dict[str, Any]:
    """Return clean display fields for one subject card in Tab 2."""
    predom_raw = ws.get("predominant_state_by_subject", {}).get(subject, "Calm_Receptive")
    predom_label = humanize_state(predom_raw)
    pats = [p for p in ws.get("consolidated_recurring_patterns", []) if p.get("subject") == subject]

    if pats:
        p = pats[0]
        state_lbl = humanize_state(p["dominant_affect_state"])
        acts_lbl = ", ".join(humanize_activity(a) for a in p.get("trigger_activities", []))
        m_cnt = int(p.get("emotion_masking_episodes_count", 0))
        rec = bool(p.get("week_8_recovery_observed", False))
        status_text = "Recovered in Week 8" if rec else "Needs Teaching Support"
        badge_bg = "#fef3c7" if rec else "#fee2e2"
        badge_fg = "#92400e" if rec else "#991b1b"
        border_col = "#f59e0b" if rec else "#ef4444"
        mask_str = f" • {m_cnt} hidden masking sessions" if m_cnt > 0 else ""
        desc = f"Recurring {state_lbl} in Weeks {p['onset_week']}–{p['last_active_week']} ({acts_lbl}){mask_str}."
    else:
        status_text = "On Track"
        badge_bg = "#dcfce7"
        badge_fg = "#166534"
        border_col = "#10b981"
        desc = f"Consistently positive engagement; predominant state is {predom_label}."

    return {
        "subject_label": humanize_subject(subject),
        "predominant_label": predom_label,
        "status_text": status_text,
        "badge_bg": badge_bg,
        "badge_fg": badge_fg,
        "border_color": border_col,
        "description": desc,
    }


# ==============================================================================
# 2. CLEAN CSS DESIGN SYSTEM & HTML CARD RENDERERS
# ==============================================================================
def get_dashboard_css() -> str:
    """Return modern, minimalist CSS styling for the Streamlit dashboard."""
    return """
    <style>
      .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1380px !important;
      }
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      div[data-testid="stMetricLabel"] {
        font-size: 0.84rem !important;
        color: #475569 !important;
        font-weight: 600 !important;
      }
      div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
      }
      button[data-baseweb="tab"] {
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        padding: 10px 18px !important;
      }
      .clean-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
      }
      .pill-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
      }
    </style>
    """


PLAYBOOK_LOCALIZATIONS: Dict[str, Dict[str, Tuple[str, str]]] = {
    "KB_ANXIOUS_ASSESSMENT": {
        "id": (
            "Pendampingan Formatif Tanpa Tekanan untuk Kecemasan Kuis",
            "Ganti kuis mendadak berbatas waktu tinggi dengan evaluasi formatif bertahap, berikan contoh penyelesaian soal sebelum latihan mandiri, dan lakukan pendekatan singkat empat mata meskipun wajah siswa tampak tenang.",
        ),
        "tr": (
            "Sınav Kaygısı İçin Düşük Riskli Biçimlendirici Destek",
            "Yüksek baskılı zamanlı kısa sınavları düşük riskli biçimlendirici kontrollerle değiştirin, bağımsız problem çözmeden önce çözümlü örnekler sunun ve öğrencinin yüzü sakin görünse bile kısa bire bir destek görüşmeleri yapın.",
        ),
    },
    "KB_FRUSTRATED_LAB": {
        "id": (
            "Pos Pemeriksaan Modular untuk Kesulitan Praktikum Laboratorium",
            "Pecah prosedur praktikum multi-langkah menjadi sub-tugas kecil dengan pos pemeriksaan bertahap, sediakan panduan pemecahan masalah singkat, dan pasangkan siswa dengan rekan praktikum kolaboratif.",
        ),
        "tr": (
            "Laboratuvar Zorlukları İçin Modüler Kontrol Noktaları",
            "Çok adımlı laboratuvar protokollerini ara kontrol noktaları olan küçük alt görevlere bölün, kısa sorun giderme kılavuzları sağlayın ve nicel deneylerde öğrenciyi işbirlikçi bir laboratuvar arkadaşıyla eşleştirin.",
        ),
    },
    "KB_FATIGUED_AFTERNOON": {
        "id": (
            "Aktivasi Keterlibatan untuk Kelelahan Belajar Siang Hari",
            "Sisipkan pertanyaan pemantik aktif, diskusi sumber singkat bersama teman sebaya, serta aktivitas bermain peran atau gerak ringan pada sesi siang untuk mengatasi kelelahan pasca-istirahat.",
        ),
        "tr": (
            "Öğleden Sonra Yorgunluğu İçin Aktif Katılım Etkinlikleri",
            "Öğle sonrası derslerdeki bilişsel yorgunluğu ve pasif dinleme kopukluğunu önlemek için aktif hatırlama soruları, kısa akran tartışmaları ve canlandırma etkinlikleri ekleyin.",
        ),
    },
    "KB_CONFUSED_ORAL": {
        "id": (
            "Waktu Berpikir Terstruktur & Bantuan Kosakata untuk Presentasi Lisan",
            "Berikan kerangka berpikir visual dan daftar kosakata kunci sebelum sesi dimulai, serta sediakan jeda waktu berpikir 30 detik sebelum mengajukan pertanyaan lisan mendadak di kelas.",
        ),
        "tr": (
            "Sözlü Sunumlar İçin Yapılandırılmış Düşünme Süresi ve Kavram Desteği",
            "Seminer tartışmalarında hazırlıksız sözlü sorular sormadan önce grafik düzenleyiciler, anahtar kavram ipuçları ve 30 saniyelik düşünme veya eşli paylaşım süresi tanıyın.",
        ),
    },
    "KB_BORED_DRILL": {
        "id": (
            "Tantangan Bertingkat untuk Mengatasi Kebosanan Latihan Rutin",
            "Ganti lembar latihan soal yang berulang dengan tantangan eksplorasi bertingkat, pemodelan kasus nyata, dan format debat teman sebaya untuk menjaga rasa ingin tahu siswa.",
        ),
        "tr": (
            "Rutin Alıştırma Sıkıntısı İçin Kademeli Araştırma Görevleri",
            "Tekrarlayan çalışma kağıtlarını kademeli sorgulama görevleri, gerçek dünya modelleme problemleri ve yapılandırılmış akran münazaraları ile değiştirerek içsel motivasyonu koruyun.",
        ),
    },
    "KB_GENERAL_CONFUSION": {
        "id": (
            "Penjelasan Konsep Bertahap & Cek Pemahaman Singkat",
            "Sisipkan jeda rangkuman konsep singkat, contoh visual konkret, dan cek pemahaman cepat sebelum melanjutkan ke materi yang lebih kompleks.",
        ),
        "tr": (
            "Kavramsal Özet Durakları ve Anlama Kontrolleri",
            "Karmaşık çok parçalı görevlere geçmeden önce kısa kavram özeti molaları, görsel örnekler ve hızlı anlama kontrolleri ekleyin.",
        ),
    },
    "KB_CONSTRUCTIVE_ENRICHMENT": {
        "id": (
            "Pertahankan Ritme Pembelajaran & Pengayaan Opsional",
            "Lanjutkan ritme pengajaran saat ini sambil menawarkan tantangan pengayaan terbuka dan kesempatan menjadi tutor sebaya dalam diskusi kelompok.",
        ),
        "tr": (
            "Mevcut Öğretim Temposunu Koruma ve İsteğe Bağlı Zenginleştirme",
            "Grup etkinliklerinde isteğe bağlı açık uçlu zenginleştirme görevleri ve akran mentorluğu fırsatları sunarken mevcut öğretim temposunu sürdürün.",
        ),
    },
}


def format_playbook_card_html(playbook: Optional[dict], language: str = "en") -> str:
    """Format a `PlaybookCard` dictionary as a clean teaching strategy card in EN, ID, or TR."""
    if not playbook:
        return ""
    card_id = str(playbook.get("card_id", ""))
    loc = PLAYBOOK_LOCALIZATIONS.get(card_id, {}).get(language)
    if loc:
        title = html.escape(loc[0])
        summary = html.escape(loc[1])
    else:
        title = html.escape(str(playbook.get("title", "")))
        summary = html.escape(humanize_prose_text(str(playbook.get("strategy_summary", "")), language=language))

    header_prefix = {
        "id": "Strategi Pengajaran yang Direkomendasikan",
        "tr": "Önerilen Pedagojik Öğretim Stratejisi",
    }.get(language, "Recommended Teaching Strategy")

    domain = html.escape(humanize_prose_text(str(playbook.get("domain_hint", "")), language=language))
    state = html.escape(humanize_prose_text(str(playbook.get("target_state", "")), language=language))
    return (
        '<div style="border:1px solid #a7f3d0;border-left:5px solid #059669;background:#f0fdf4;'
        'padding:14px 18px;border-radius:10px;margin:10px 0;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">'
        f'<div style="font-weight:700;color:#065f46;font-size:0.98rem;">{header_prefix}: {title}</div>'
        f'<span style="background:#d1fae5;color:#065f46;padding:2px 10px;border-radius:999px;font-size:0.76rem;font-weight:600;">'
        f'{state} &bull; {domain}</span></div>'
        f'<div style="color:#1e293b;font-size:0.92rem;line-height:1.55;margin-top:8px;">{summary}</div>'
        "</div>"
    )


# ==============================================================================
# 3. INTERACTIVE PLOTLY CHARTS (NATURAL LABELS & CLEAN WHITE THEME)
# ==============================================================================
def _import_plotly():
    """Import Plotly graph_objects & make_subplots lazily."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        return go, make_subplots
    except ImportError as exc:
        raise ImportError(
            "Plotly is required for interactive dashboard charts. Install via:\n"
            "  pip install plotly>=5.24.0"
        ) from exc


def build_class_heatmap_figure(
    severity_df: pd.DataFrame,
    hover_df: pd.DataFrame,
    masking_df: pd.DataFrame,
    title: str = "Weekly Classroom Engagement & Support Map",
) -> Any:
    """Build clean Student x Week heatmap with humanized tooltips and masking diamonds."""
    go, _ = _import_plotly()

    x_cols = list(severity_df.columns)
    y_rows = [humanize_student(s) for s in severity_df.index]
    z_vals = severity_df.values

    # Humanize hover tooltips so no underscores appear on hover
    clean_hover = np.vectorize(humanize_prose_text)(hover_df.values)

    colorscale = [
        [0.00, "#10b981"],  # Positive / Constructive
        [0.35, "#38bdf8"],  # Focused / Attentive
        [0.58, "#f59e0b"],  # Clarification Needed
        [0.78, "#f97316"],  # Support Needed
        [1.00, "#dc2626"],  # Priority Support Needed
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=z_vals,
            x=x_cols,
            y=y_rows,
            customdata=clean_hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=colorscale,
            zmin=0.05,
            zmax=1.0,
            colorbar=dict(
                title="Support<br>Level",
                tickvals=[0.12, 0.55, 0.72, 0.94],
                ticktext=["Positive", "Clarification", "Disengaged", "Stressed / Priority"],
            ),
            xgap=3,
            ygap=3,
        )
    )

    mask_x: List[str] = []
    mask_y: List[str] = []
    for r_idx, sid_lbl in enumerate(y_rows):
        for c_idx, wk_col in enumerate(x_cols):
            if bool(masking_df.iloc[r_idx, c_idx]):
                mask_x.append(wk_col)
                mask_y.append(sid_lbl)

    if mask_x:
        fig.add_trace(
            go.Scatter(
                x=mask_x,
                y=mask_y,
                mode="markers",
                name="Hidden Emotion Masking (Calm Face, Stressed Voice)",
                marker=dict(
                    symbol="diamond",
                    size=9,
                    color="#6d28d9",
                    line=dict(color="white", width=1.5),
                ),
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=15)),
        height=600,
        margin=dict(l=85, r=25, t=55, b=40),
        yaxis=dict(autorange="reversed", title=""),
        xaxis=dict(title="", side="top"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.09, xanchor="center", x=0.5),
    )
    return fig


def build_student_longitudinal_figure(
    student_episodes: List[dict],
    student_id: str,
) -> Any:
    """Build clean 2-panel student timeline: Classroom State Level & Vocal Stress %."""
    go, make_subplots = _import_plotly()
    sid_label = humanize_student(student_id)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.15,
        row_heights=[0.58, 0.42],
        subplot_titles=(
            f"{sid_label} — Weekly Classroom Engagement by Subject",
            "Vocal Stress Attention Level (Hidden Emotion Masking above 60%)",
        ),
    )

    by_subj: Dict[str, List[dict]] = {}
    for ep in sorted(
        student_episodes,
        key=lambda e: (int(e["lms_schedule_context"]["week"]), int(e["lms_schedule_context"]["day_index"])),
    ):
        subj = str(ep["lms_schedule_context"]["subject"])
        by_subj.setdefault(subj, []).append(ep)

    for subj, eps in by_subj.items():
        subj_label = humanize_subject(subj)
        wks = [int(e["lms_schedule_context"]["week"]) for e in eps]
        sevs = [
            AFFECT_SEVERITY_WEIGHTS.get(str(e["m1_affective_telemetry"]["pred_academic_state"]), 0.30)
            for e in eps
        ]
        gates_pct = [round(float(e["m1_affective_telemetry"]["audio_att_weight"]) * 100.0, 1) for e in eps]
        hover_cards = [
            (
                f"<b>Week {e['lms_schedule_context']['week']} • {subj_label}</b><br>"
                f"Activity: {humanize_activity(e['lms_schedule_context']['activity_type'])}<br>"
                f"Observed State: <b>{humanize_state(e['m1_affective_telemetry']['pred_academic_state'])}</b><br>"
                f"Confidence: {float(e['m1_affective_telemetry']['confidence']) * 100:.0f}% | "
                f"Vocal Focus: {float(e['m1_affective_telemetry']['audio_att_weight']) * 100:.0f}%<br>"
                f"Hidden Masking: {'Yes (Calm Face, Stressed Voice)' if e['m1_affective_telemetry']['emotion_masking_flag'] else 'No'}"
            )
            for e in eps
        ]
        color = SUBJECT_LINE_COLORS.get(subj, "#475569")
        marker_symbols = [
            "diamond" if bool(e["m1_affective_telemetry"]["emotion_masking_flag"]) else "circle"
            for e in eps
        ]
        marker_sizes = [
            11 if bool(e["m1_affective_telemetry"]["emotion_masking_flag"]) else 7
            for e in eps
        ]

        fig.add_trace(
            go.Scatter(
                x=wks,
                y=sevs,
                mode="lines+markers",
                name=subj_label,
                line=dict(color=color, width=2.4),
                marker=dict(
                    symbol=marker_symbols,
                    size=marker_sizes,
                    color=color,
                    line=dict(color="white", width=1.2),
                ),
                hovertext=hover_cards,
                hovertemplate="%{hovertext}<extra></extra>",
                legendgroup=subj_label,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=wks,
                y=gates_pct,
                mode="lines+markers",
                name=f"{subj_label} Vocal Focus",
                line=dict(color=color, width=1.8, dash="dot"),
                marker=dict(symbol=marker_symbols, size=marker_sizes, color=color),
                hovertext=hover_cards,
                hovertemplate="%{hovertext}<extra></extra>",
                legendgroup=subj_label,
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    all_weeks = sorted({int(e["lms_schedule_context"]["week"]) for e in student_episodes}) or [1, 8]
    fig.add_hline(
        y=60.0,
        line_dash="dash",
        line_color="#6d28d9",
        annotation_text="60% Hidden Masking Threshold",
        annotation_position="top left",
        row=2,
        col=1,
    )
    fig.add_hrect(y0=0.0, y1=0.35, fillcolor="#10b981", opacity=0.07, line_width=0, row=1, col=1)
    fig.add_hrect(y0=0.65, y1=1.05, fillcolor="#ef4444", opacity=0.06, line_width=0, row=1, col=1)

    fig.update_yaxes(
        title_text="Classroom State",
        range=[0.0, 1.05],
        tickvals=[0.12, 0.55, 0.72, 0.92],
        ticktext=["Positive", "Clarification", "Disengaged", "Stressed / Agitated"],
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Vocal Focus (%)", range=[25, 103], row=2, col=1)
    fig.update_xaxes(
        title_text="Academic Week (♦ Diamond = Hidden Emotion Masking Detected)",
        tickmode="array",
        tickvals=all_weeks,
        row=2,
        col=1,
    )
    fig.update_layout(
        template="plotly_white",
        height=520,
        margin=dict(l=70, r=25, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
    )
    return fig


def build_m1_probabilities_figure(probabilities: List[float]) -> Any:
    """Horizontal bar chart of 8 classroom affective states with natural labels."""
    go, _ = _import_plotly()

    labels = [
        f"{humanize_state(ID_TO_ACADEMIC_STATE[i])}"
        for i in range(len(probabilities))
    ]
    pcts = [round(float(p) * 100.0, 1) for p in probabilities]
    colors = [STATE_COLORS.get(ID_TO_ACADEMIC_STATE[i], "#64748b") for i in range(len(probabilities))]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.1f}%" for v in pcts],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=dict(text="Predicted Affective State Breakdown", font=dict(size=14)),
        xaxis=dict(title="Confidence (%)", range=[0, max(108.0, max(pcts, default=100.0) + 14.0)]),
        yaxis=dict(autorange="reversed"),
        height=290,
        margin=dict(l=175, r=35, t=40, b=30),
    )
    return fig


def build_token_trajectory_figure(
    weekly_token_trajectory: List[dict],
    student_id: str,
) -> Any:
    """Plot cumulative raw episode log size vs. summarized GSW student memory size."""
    go, _ = _import_plotly()
    sid_label = humanize_student(student_id)

    wks = [int(item["week"]) for item in weekly_token_trajectory]
    raw_toks = [int(item["cumulative_raw_tokens"]) for item in weekly_token_trajectory]
    gsw_toks = [int(item["gsw_workspace_tokens"]) for item in weekly_token_trajectory]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wks,
            y=raw_toks,
            mode="lines+markers",
            name="Uncompressed Daily Logs",
            line=dict(color="#ef4444", width=2.3, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=wks,
            y=gsw_toks,
            mode="lines+markers",
            name="Summarized Student Memory (GSW)",
            line=dict(color="#10b981", width=3.0),
            fill="tozeroy",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=dict(text=f"{sid_label} — Memory Size Over Time (Tokens)", font=dict(size=14)),
        xaxis=dict(title="Academic Week", tickvals=wks),
        yaxis=dict(title="Memory Size (Tokens)"),
        height=290,
        margin=dict(l=55, r=25, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
    )
    return fig


def build_ablation_comparison_figures(
    m1_df: pd.DataFrame,
    rag_summary_df: pd.DataFrame,
    rag_query_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Build clean interactive Chapter 4 evaluation charts with natural labels."""
    go, _ = _import_plotly()
    figs: Dict[str, Any] = {}

    if not m1_df.empty:
        m1_labels = [humanize_variant(v) for v in m1_df["variant"]]
        fig_m1 = go.Figure()
        fig_m1.add_trace(
            go.Bar(
                name="Aligned Face & Voice Accuracy",
                x=m1_labels,
                y=(m1_df["concordant_acc_mean"] * 100.0).round(2),
                marker_color="#2563eb",
                text=(m1_df["concordant_acc_mean"] * 100.0).round(1).astype(str) + "%",
                textposition="outside",
            )
        )
        fig_m1.add_trace(
            go.Bar(
                name="Hidden Emotion-Masking Accuracy",
                x=m1_labels,
                y=(m1_df["masking_acc_mean"] * 100.0).round(2),
                marker_color="#7c3aed",
                text=(m1_df["masking_acc_mean"] * 100.0).round(1).astype(str) + "%",
                textposition="outside",
            )
        )
        fig_m1.update_layout(
            template="plotly_white",
            title="Face & Voice Recognition Accuracy (6-Fold Cross-Validation)",
            barmode="group",
            yaxis=dict(title="Accuracy (%)", range=[0, 88]),
            height=350,
            margin=dict(l=50, r=20, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        figs["m1_fig"] = fig_m1

    if not rag_summary_df.empty:
        rag_labels = [humanize_variant(v) for v in rag_summary_df["variant"]]
        fig_rag = go.Figure()
        fig_rag.add_trace(
            go.Bar(
                name="Overall Fact Accuracy",
                x=rag_labels,
                y=rag_summary_df["key_fact_match_pct"],
                marker_color="#059669",
                text=rag_summary_df["key_fact_match_pct"].round(1).astype(str) + "%",
                textposition="outside",
            )
        )
        fig_rag.add_trace(
            go.Bar(
                name="Emotion-Masking Student Accuracy",
                x=rag_labels,
                y=rag_summary_df["masking_student_key_fact_pct"],
                marker_color="#6d28d9",
                text=rag_summary_df["masking_student_key_fact_pct"].round(1).astype(str) + "%",
                textposition="outside",
            )
        )
        fig_rag.update_layout(
            template="plotly_white",
            title="AI Teacher Q&A Accuracy Across 480 Questions",
            barmode="group",
            yaxis=dict(title="Accuracy (%)", range=[0, 110]),
            height=350,
            margin=dict(l=50, r=20, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        figs["rag_overall_fig"] = fig_rag

        fig_pareto = go.Figure()
        fig_pareto.add_trace(
            go.Scatter(
                x=rag_summary_df["mean_context_tokens"],
                y=rag_summary_df["key_fact_match_pct"],
                mode="markers+text",
                text=rag_labels,
                textposition="top center",
                marker=dict(
                    size=16,
                    color=["#94a3b8", "#f59e0b", "#6366f1", "#10b981"],
                    line=dict(color="white", width=1.5),
                ),
            )
        )
        fig_pareto.update_layout(
            template="plotly_white",
            title="Memory Size (Tokens) vs. Answer Accuracy",
            xaxis=dict(title="Prompt Memory Tokens (Lower = Faster & More Compact)", range=[0, 1180]),
            yaxis=dict(title="Answer Fact Accuracy (%)", range=[35, 102]),
            height=340,
            margin=dict(l=50, r=20, t=50, b=40),
        )
        figs["rag_pareto_fig"] = fig_pareto

    if not rag_query_df.empty:
        piv = rag_query_df.pivot(index="query_type", columns="variant", values="key_fact_match_pct")
        clean_q_types = [str(q).replace("_", " ") for q in piv.index]
        fig_qt = go.Figure()
        palette = {
            "V1_Pure_Dense_Naive": "#94a3b8",
            "V2_Filtered_Naive_Top8": "#f59e0b",
            "V3_Visual_Only_GSW": "#6366f1",
            "V4_Full_Affective_GSW": "#10b981",
        }
        for col in piv.columns:
            fig_qt.add_trace(
                go.Bar(
                    name=humanize_variant(col),
                    x=clean_q_types,
                    y=list(piv[col].round(1)),
                    marker_color=palette.get(col, "#475569"),
                )
            )
        fig_qt.update_layout(
            template="plotly_white",
            title="Answer Accuracy by Question Category",
            barmode="group",
            yaxis=dict(title="Accuracy (%)", range=[0, 108]),
            height=340,
            margin=dict(l=50, r=20, t=50, b=50),
            legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
        )
        figs["rag_by_query_fig"] = fig_qt

    return figs
