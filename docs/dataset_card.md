# Dataset Card: RAVDESS Multimodal Speech-Affect Dataset (v2)

## 1. Dataset Summary & Provenance
- **Source Dataset:** Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) — Livingstone & Russo (2018), *PLOS ONE*, 13(5), e0196391. DOI: `10.1371/journal.pone.0196391` / Zenodo: `10.5281/zenodo.1188976`.
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**), fully compliant for non-commercial academic thesis research.
- **Subset Used:** **Speech-only** (`vocal_channel == 01`), paired audio-only `.wav` (`modality == 03`) and video-only `.mp4` (`modality == 02`, fallback `01`). Song recordings (`vocal_channel == 02`) are strictly excluded.
- **Total Paired Samples:** **1,440** audiovisual clips across **24 professional actors** (12 male [odd IDs `01..23`], 12 female [even IDs `02..24`]), 60 clips per actor.
- **Target Domain Application:** Regular classroom pedagogical decision support (*human-in-the-loop* teacher monitoring). No clinical diagnosis or special-education/neurodivergent assumptions are made.

---

## 2. Integrated Labeling Schema (M1 $\rightarrow$ M2 GSW $\rightarrow$ M3 Local RAG $\rightarrow$ M4 Teacher Dashboard)

Each sample is annotated across four hierarchical representation levels to bridge low-level multimodal perception (Module 1: CvT + MS-CAM) with high-level longitudinal episodic memory (Module 2: Generative Semantic Workspace):

| RAVDESS Code | `label_id` | `emotion_raw` | `academic_affect_state` (GSW Semantic Role) | `valence_group` (Pedagogical Action Tier) | Samples / Actor | Total Samples |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| `01` | `0` | `neutral` | `Focused_Attentive` | `Neutral_Constructive` | 4 | 96 |
| `02` | `1` | `calm` | `Calm_Receptive` | `Positive_Constructive` | 8 | 192 |
| `03` | `2` | `happy` | `Engaged_Enthusiastic` | `Positive_Constructive` | 8 | 192 |
| `04` | `3` | `sad` | `Fatigued_Disengaged` | `Negative_Needs_Support` | 8 | 192 |
| `05` | `4` | `angry` | `Frustrated_Agitated` | `Negative_Needs_Support` | 8 | 192 |
| `06` | `5` | `fearful` | `Anxious_Stressed` | `Negative_Needs_Support` | 8 | 192 |
| `07` | `6` | `disgust` | `Bored_Averse` | `Negative_Needs_Support` | 8 | 192 |
| `08` | `7` | `surprised` | `Confused_Startled` | `Neutral_Needs_Clarification` | 8 | 192 |

> **Class Imbalance Note:** In RAVDESS, `neutral` (`01`) is recorded only at `normal` intensity, whereas emotions `02..08` are recorded at both `normal` and `strong` intensities. Consequently, `neutral` has half the sample count (96 vs. 192). Module 1 training therefore uses inverse-frequency class-weighted cross-entropy loss and reports **Macro-F1** and **Unweighted Average Recall (UAR)** alongside accuracy.

---

## 3. Quality Control Findings & Pipeline Upgrades (`v1` $\rightarrow$ `v2`)

### 3.1 Quality Control Audit on Dataset v1 (`docs/qc/qc_summary_v1.json`)
An automated audit (`scripts/qc_faces.py`) over all 1,440 samples in `data/processed_dataset/` (v1) revealed:
- **100% Face Detection Coverage (1,440 / 1,440):** Neither OpenCV Haar Cascade nor MediaPipe FaceDetection failed on any mid-frame; bounding-box consistency between Haar and MediaPipe averaged $\text{IoU} = 0.8056$ ($\min = 0.5069$).
- **Sharpness & Exposure:** All crops passed sharpness checks (Laplacian variance mean $= 317.83$, median $= 281.25$, min $= 59.56$).
- **Three Technical Bottlenecks Identified in v1:**
  1. **Single-Frame Blink Artifacts:** Sampling only the single 50% mid-frame occasionally caught actors mid-blink (e.g., Actor 04 and Actor 17 in `01-01-01-01-01-XX`), obscuring periocular micro-expressions.
  2. **Loss of Vocal Intensity in Acoustic Normalization:** Per-sample min-max normalization to `[0, 255]` (`uint8`) coupled with `librosa.power_to_db(..., ref=np.max)` erased absolute vocal energy/loudness differences between low-arousal states (`calm`, `sad`) and high-arousal states (`angry`, `fearful`).
  3. **Small Validation Split:** A single 2-actor validation split (Actors 19–20, 120 samples, only 8 `neutral` samples) produced high variance during early stopping.

### 3.2 Upgrades in Dataset v2 (`data/processed_v2/`)
1. **Multi-Frame Facial Tensor (`(5, 224, 224, 3)` `uint8` RGB):**
   - Extracts **5 frames** uniformly across the active emotional phase ($30\%, 40\%, 50\%, 60\%, 70\%$ of clip duration), eliminating single-frame blink occlusion.
   - Uses **MediaPipe FaceDetection** (`model_selection=1` full-range + `0` short-range) with 12% symmetric padding and intra-clip median bounding-box stabilization.
   - During training, 1 of the 5 frames is sampled randomly per epoch (zero extra GPU cost per epoch while providing $5\times$ temporal augmentation). During evaluation, logits across all 5 frames are averaged.
2. **Energy-Preserving Acoustic Tensor (`(3, 224, 224)` `float16`):**
   - Audio is resampled to $16\text{ kHz}$, silence-trimmed (`top_db=25`), and standardized to $3.0\text{ s}$.
   - Channel 0: **Log-Mel Spectrogram** ($128$ Mel bins, $n_{\text{fft}}=1024$, $\text{hop}=256$, $f_{\max}=8000\text{ Hz}$) computed with a **fixed reference** `ref=1.0` (preserving true vocal energy in dB).
   - Channel 1: **MFCC** ($40$ coefficients).
   - Channel 2: **$\Delta$-MFCC** (first-order temporal derivative).
   - Stored in `float16` without per-sample min-max scaling; standardized per channel using training-fold statistics (`acoustic_norm_stats.json`).
3. **Subject-Independent 6-Fold Cross-Validation (`folds.csv`):**
   - The 24 actors are partitioned into 6 gender-balanced folds (4 actors per fold: 2 male, 2 female).
   - For test fold $k \in \{0,\dots,5\}$: validation fold $= (k+1) \bmod 6$ (4 actors, 240 samples) and training folds $= \text{remaining } 4 \text{ folds}$ (16 actors, 960 samples).
   - Produces out-of-fold predictions across all 24 actors to drive the 24 virtual students in Module 2 (GSW).

| Fold | Actors | Male Actors | Female Actors | Samples |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `01, 02, 03, 04` | `01, 03` | `02, 04` | 240 |
| `1` | `05, 06, 07, 08` | `05, 07` | `06, 08` | 240 |
| `2` | `09, 10, 11, 12` | `09, 11` | `10, 12` | 240 |
| `3` | `13, 14, 15, 16` | `13, 15` | `14, 16` | 240 |
| `4` | `17, 18, 19, 20` | `17, 19` | `18, 20` | 240 |
| `5` | `21, 22, 23, 24` | `21, 23` | `22, 24` | 240 |

---

## 4. Emotion-Masking Robustness Test Set (`metadata_masking_test.csv`)
To evaluate the Multi-Scale Channel Attention Module (MS-CAM) under cross-modal discordance (*display rules / emotion masking* in regular classrooms, where a student maintains a composed face while vocal prosody leaks stress or confusion):
- **Construction:** Each distress/confusion vocal recording (`fearful`, `angry`, `sad`, `surprised` — 32 clips/actor) is paired with a composed facial clip (`neutral` or `calm`) from the **same actor, same spoken statement (`statement_id`), and same repetition (`repetition`)**.
- **Size:** **768 pairs** across all 24 actors (128 pairs per fold), used strictly at evaluation time.

---

## 5. Methodological Limitations (Explicitly Stated for Thesis Defense)
1. **Adult Acted Proxy:** RAVDESS comprises adult professional actors performing standardized English sentences rather than spontaneous classroom recordings of school-age students. This choice respects ethical and privacy restrictions around student audiovisual data while providing a controlled benchmark.
2. **Pedagogical Affect Mapping:** The mapping from basic emotions (`emotion_raw`) to classroom states (`academic_affect_state`) is a structured domain proxy designed for pedagogical decision support, not a psychometric or clinical instrument.
3. **Constructed Cross-Modal Masking:** The emotion-masking test set combines composed facial clips and stressed vocal clips recorded in separate takes by the same actor speaking the same sentence, serving as a controlled stress test for multimodal attention fusion rather than in-the-wild masking.
