# Konteks Proyek: Affective PRAG Student System (Tesis S1)

Implementasi nyata (bukan blueprint) dari makalah "Affective-Based Encrypted RAG System Architecture"
(teks asli TR: `docs/makalah_teks_asli_TR.txt`, diagram: `docs/arsitektur_makalah.png`).

## Batasan cakupan (WAJIB)
- Sistem HANYA untuk **siswa reguler**. Jangan masukkan konteks ABK/ASD/ADHD/disleksia/NDD ke data,
  label, prompt LLM, nama variabel, maupun klaim evaluasi.
- Arsitektur & modul tetap mengikuti makalah. "Atipik duygu durum vektörü" -> `affective_state_vector`.
- Output sistem = pemantauan afektif-pedagogis untuk guru (human-in-the-loop), BUKAN diagnosis klinis.
- Motivasi MS-CAM untuk siswa reguler: emotion masking (wajah tenang, suara tegang).

## Modul
- **M1** Pengenalan emosi multimodal: CvT (wajah + Mel-spec/MFCC) + fusi MS-CAM/AFF -> vektor afektif.
  Ref: Wang dkk. 2025 (Appl. Sci. 15(6):3083); `microsoft/cvt-13`; `YimianDai/open-aff`.
- **M2** Memori episodik GSW: Operator (neokortikal) + Reconciler (hipokampal) -> ringkasan per entitas.
  Ref: arXiv 2511.07587; `roychowdhuryresearch/gsw-memory`. Pakai LLM open-weight (bukan API eksternal).
- **M3** PRAG: CKKS lokal, encrypted HNSW di cloud, SSR (HomoDist/HomoIP), OEE, PRAG-I/II.
  Ref: arXiv 2604.26525; `foursoils/Privacy-Preserving-RAG`; fallback TenSEAL.
- **M4** DPSparseVoteRAG (voter LLM, Sparse Vector Technique, majority vote (eps, delta)).
  Ref: arXiv 2412.04697; `tacchan7412/DPRAG`.
- **M5** Dasbor guru (Streamlit/Gradio).

## Data & komputasi
- Dataset: RAVDESS speech-only, 1.440 pasang wajah+audio (aktor dewasa = proksi; ditulis sebagai limitasi).
  Output ekstraksi: `data/processed_dataset/` (`metadata_labels.csv`, `tensors_npy/`, `visual_preview/`).
- Label: 8 emosi -> `academic_affect_state` -> `valence_group` (lihat `INSTRUKSI_PERSIAPAN_DATASET.md`).
- Catatan kelas longitudinal = simulasi 24 siswa virtual (Siswa_01..24 <-> aktor 01..24).
- Lokal: Python 3.11, PyTorch 2.7 CUDA, RTX 4050 6 GB. Training berat & LLM -> Modal.com.
- Bahasa komunikasi dengan pengguna: Bahasa Indonesia.

## Keputusan pengguna (2026-10-25)
- Bahasa output LLM, prompt, label, laporan eksperimen & dasbor: **Inggris**.
- Anggaran Modal: **$30/bulan** -> debug di lokal, Modal hanya untuk run final & LLM.
- Tenggat tesis: **7–8 bulan lagi (~Mei–Juni 2027)** -> tidak perlu terburu-buru; prioritaskan ketelitian, validitas ilmiah, dan verifikasi tanpa kesalahan.
- Evaluasi M1: 6-fold CV per aktor (fold k = aktor 4k+1..4k+4; val = fold (k+1) mod 6) + multi-frame
  (5 frame/video, 1 frame acak per epoch saat training).
- Discordant set -> `metadata_masking_test.csv` (emotion-masking robustness test, hanya evaluasi).
- Dataset v2 disimpan di `data/processed_v2/`; output v1 `data/processed_dataset/` tidak ditimpa.
