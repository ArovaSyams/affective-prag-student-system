# Konteks Proyek: Affective-Episodic RAG Student System (Tesis S1)

Implementasi nyata sistem **Affective-Based Episodic RAG** untuk pemantauan pedagogis siswa reguler secara lokal (diadaptasi dari makalah *"Affective-Based Encrypted RAG System Architecture"*, teks asli TR: `docs/makalah_teks_asli_TR.txt`, diagram: `docs/arsitektur_makalah.png`).

## Batasan Cakupan & Arahan Dosen Pembimbing (WAJIB)
- Sistem HANYA untuk **siswa reguler**. Jangan masukkan konteks ABK/ASD/ADHD/disleksia/NDD ke data, label, prompt LLM, nama variabel, maupun klaim evaluasi.
- "Atipik duygu durum vektörü" -> `affective_state_vector`.
- Output sistem = pemantauan afektif-pedagogis untuk guru (*human-in-the-loop*), BUKAN diagnosis klinis.
- Motivasi MS-CAM untuk siswa reguler: *emotion masking / display rules* (wajah tenang, suara tegang).
- **Penyederhanaan Arsitektur (Hasil Bimbingan Dosen, 2026-11-05):** Karena dataset yang digunakan adalah data terbuka di internet (RAVDESS) + simulasi kelas, dan seluruh memori/vektor disimpan **100% di lokal** (`data/local_memory/`, tidak di-store ke cloud), maka modul enkripsi **PRAG (CKKS/Encrypted HNSW)** dan **Differential Privacy (DPSparseVoteRAG)** **DIHAPUS/TIDAK DIGUNAKAN**. Sistem berfokus penuh pada akurasi pengenalan afektif multimodal (M1), memori episodik longitudinal GSW lokal (M2), Local Affective-Episodic RAG (M3), dan Dasbor Guru lokal (M4).

## Modul Utama (4 Modul Inti)
- **M1 (`src/m1_affect/`)** Pengenalan emosi multimodal: Dual-Stream CvT (`microsoft/cvt-13`, wajah 5-frame + Log-Mel/MFCC/Delta-MFCC) + fusi MS-CAM/iAFF -> `affective_state_vector` (256-d). Ref: Wang dkk. 2025 (Appl. Sci. 15(6):3083); `YimianDai/open-aff`. *(Selesai & Terverifikasi)*
- **M2 (`src/m2_gsw/`)** Memori episodik GSW lokal: Operator (neokortikal: ekstraksi peran semantik) + Reconciler (hipokampal: rekonsiliasi ruang-waktu per siswa) -> ringkasan entitas lokal di `data/local_memory/`. Ref: Rajesh dkk. (arXiv:2511.07587); `roychowdhuryresearch/gsw-memory`.
- **M3 (`src/m3_rag/`)** Local Affective-Episodic RAG: Pencarian lokal (FAISS / dense embedding + filter entitas/waktu di PC lokal) di atas memori GSW vs. baseline Naive Chunk RAG, dilanjutkan generasi rekomendasi pedagogis berbasis LLM open-weight.
- **M4 (`src/dashboard/`)** Dasbor keputusan guru lokal (Streamlit) dengan visualisasi Grad-CAM, gerbang atensi MS-CAM, grafik lintasan afektif siswa (GSW), dan tanya-jawab RAG pedagogis.

## Data & Komputasi
- Dataset: RAVDESS speech-only, 1.440 pasang wajah+audio (`data/processed_v2/`, aktor dewasa = proksi; ditulis sebagai limitasi).
- Label: 8 emosi -> `academic_affect_state` -> `valence_group`.
- Catatan kelas longitudinal (`src/simulation/`) = simulasi 24 siswa virtual (`Student_01..24` <-> aktor `01..24`) menggunakan prediksi Out-of-Fold (OOF) M1 (`experiments/m1_results/m1_oof_predictions_cvt_mscam_fusion.json`).
- Penyimpanan data & memori RAG: **100% di komputer lokal** (`data/processed_v2/` dan `data/local_memory/`).
- Lingkungan Python utama pengguna (WAJIB DIPAKAI): **Conda environment `affective-prag-student-system`** (`C:\Users\wifqo\anaconda3\envs\affective-prag-student-system\python.exe`), RTX 4050 6 GB. Jangan gunakan global WindowsApps Python.
- Bahasa komunikasi dengan pengguna: **Bahasa Indonesia**.
- Bahasa kode, output LLM, prompt, label, laporan eksperimen & dasbor: **Inggris**.

## Keputusan Pengguna & Aturan Kerja
- Tenggat tesis: **7–8 bulan lagi (~Mei–Juni 2027)** -> tidak perlu terburu-buru; prioritaskan ketelitian, validitas ilmiah, dan verifikasi tanpa kesalahan.
- Evaluasi M1: 6-fold CV per aktor + multi-frame (5 frame/video) + `metadata_masking_test.csv` (768 pasang uji emotion-masking). Bobot model terbaik tersimpan lokal di `experiments/m1_results/checkpoints/cvt_mscam_fusion_fold0.pt`.
- **Aturan Eksekusi Krusial (WAJIB):** Asisten HANYA menulis kode dan menjalankan pengujian ringan (*smoke test* / *unit test* lokal) untuk memastikan kode bebas bug sebelum diserahkan. Asisten **DILARANG** menjalankan sendiri eksekusi yang bersifat krusial atau berat (seperti pelatihan penuh, ekstraksi/inferensi LLM skala penuh, atau penghapusan data skala besar). Serahkan perintah (*command*) yang sudah siap pakai beserta penjelasannya agar pengguna dapat menjalankannya sendiri dan memahami alurnya secara penuh.
