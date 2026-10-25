Panduan di bawah ini disusun dalam format **Markdown (`.md`)** siap pakai. Anda dapat langsung menyalin seluruh isi respons ini (menggunakan tombol *Copy* di bagian bawah respons) dan menyimpannya di laptop Anda dengan nama **`INSTRUKSI_PERSIAPAN_DATASET.md`**.

---

# PANDUAN LENGKAP TAHAP 1: PERSIAPAN & EKSTRAKSI DATASET MULTIMODAL (RAVDESS SPEECH-ONLY)

Dokumen ini merupakan panduan teknis langkah demi langkah untuk menyiapkan, merapikan struktur direktori, mengekstrak fitur visual-akustik satu per satu, serta menyusun skema pelabelan dataset **RAVDESS** agar siap dilatih pada arsitektur **CvT (Convolutional Vision Transformer) + MS-CAM (Multi-scale Channel Attention Module)** dan terintegrasi langsung dengan modul memori episodik **GSW (Generative Semantic Workspace)**.

---

## 1. Memahami Kode File RAVDESS (Fokus: *Speech* Saja, Tanpa *Song*)

Setiap file di dalam dataset RAVDESS memiliki nama dengan format 7 blok angka yang dipisahkan tanda hubung, contohnya: `02-01-06-01-02-01-12.mp4` atau `03-01-06-01-02-01-12.wav`.

| Urutan Blok | Arti Blok | Kode yang Digunakan | Kode yang Dibuang / Diabaikan |
| --- | --- | --- | --- |
| **Blok 1** | Modalitas File | `01` (Video+Audio `.mp4`), `02` (Video saja `.mp4`), `03` (Audio saja `.wav`) | - |
| **Blok 2** | Saluran Vokal | **`01` (Speech / Ucapan bicara)** | **`02` (Song / Nyanyian) — WAJIB DIABAIKAN** |
| **Blok 3** | Jenis Emosi | `01` s/d `08` (8 kelas emosi dasar) | - |
| **Blok 4** | Intensitas Emosi | `01` (Normal), `02` (Kuat/Strong) | - |
| **Blok 5** | Kalimat (*Statement*) | `01` (*"Kids are talking by the door"*), `02` (*"Dogs are sitting by the door"*) | - |
| **Blok 6** | Pengulangan (*Repetition*) | `01` (Pengulangan ke-1), `02` (Pengulangan ke-2) | - |
| **Blok 7** | ID Aktor (*Actor*) | `01` s/d `24` (Ganjil = Pria, Genap = Wanita) | - |

**Prinsip Pemasangan 1-Lawan-1 (1-to-1 Pairing):**
Satu sampel multimodal utuh terdiri dari **1 file video wajah (`.mp4`)** dan **1 file audio suara (`.wav`)** yang memiliki **6 blok angka terakhir yang sama persis**.

* Contoh pasangan yang cocok:
* Video Wajah: `02-01-06-01-02-01-12.mp4` (atau `01-01-06-01-02-01-12.mp4`)
* Audio Suara: `03-01-06-01-02-01-12.wav`
* ID Unik Sampel (`sample_id`): `01-06-01-02-01-12`



---

## 2. Penyesuaian Struktur Folder di Laptop Anda

Sebelum menjalankan kode ekstraksi, susunlah folder proyek Anda seperti struktur di bawah ini. Anda hanya perlu memindahkan folder `Actor_01` sampai `Actor_24` hasil unduhan ke dalam folder `raw_ravdess/`:

```text
affective-prag-project/
│
├── data/
│   ├── raw_ravdess/                  # <-- TARUH FILE UNDUHAN RAVDESS DI SINI
│   │   ├── video_speech/             # Berisi Actor_01 s/d Actor_24 (file .mp4)
│   │   │   ├── Actor_01/
│   │   │   │   ├── 01-01-01-01-01-01-01.mp4 (atau 02-01-...)
│   │   │   │   └── ...
│   │   │   └── Actor_24/
│   │   │
│   │   └── audio_speech/             # Berisi Actor_01 s/d Actor_24 (file .wav)
│   │       ├── Actor_01/
│   │       │   ├── 03-01-01-01-01-01-01.wav
│   │       │   └── ...
│   │       └── Actor_24/
│   │
│   └── processed_dataset/            # <-- FOLDER INI DIBUAT OTOMATIS OLEH SKRIP
│       ├── tensors_npy/              # Untuk diunggah ke Modal.com (Training CvT + MS-CAM)
│       │   ├── faces/                # Tensor wajah ukuran (224, 224, 3) .npy
│       │   └── acoustics/            # Tensor [Mel-Spec, MFCC, Delta-MFCC] (224, 224, 3) .npy
│       ├── visual_preview/           # Untuk dicek dengan mata / dimasukkan ke Laporan & UI
│       │   ├── faces_jpg/            # Foto potongan wajah (.jpg)
│       │   └── spectrograms_png/     # Gambar grafik Mel-Spektrogram & MFCC (.png)
│       ├── metadata_labels.csv       # File label utama untuk Training, Validation, Testing
│       └── metadata_discordant.csv   # File label khusus uji ketidakcocokan wajah vs suara
│
├── extract_ravdess_1by1.py           # Skrip ekstraksi otomatis 1 per 1
└── build_discordant_set.py           # Skrip pembuat data uji MS-CAM (Wajah Tenang vs Suara Stres)

```

> **Catatan Penting Mengenai Folder Unduhan:**
> * Di RAVDESS, setiap folder `Video_Speech_Actor_XX.zip` ketika diekstrak terkadang menghasilkan **dua file `.mp4` untuk satu adegan yang sama**, yaitu kode depan `01-` (video dengan suara) dan `02-` (video bisu tanpa suara). Anda tidak perlu menghapusnya secara manual; skrip di bawah sudah otomatis memprioritaskan satu video saja agar tidak terjadi duplikasi data.
> * Jika Anda terlanjur mencampur file *Song* (`02` pada blok kedua) di dalam folder yang sama, biarkan saja karena skrip akan otomatis melompati file *Song*.
> 
> 

---

## 3. Skema Pelabelan (Labeling Schema) untuk Kompatibilitas Model Kedepannya

Agar hasil ekstraksi dataset ini langsung cocok dengan tahapan arsitektur berikutnya (mulai dari pelatihan **CvT + MS-CAM** hingga pembentukan memori episodik di **GSW**), setiap sampel diberikan **4 tingkat representasi label** di dalam `metadata_labels.csv`:

| Kode RAVDESS | `label_id` (Target Klasifikasi PyTorch) | `emotion_raw` (Emosi Dasar) | `academic_affect_state` (Untuk Input Neocortical Operator GSW) | `valence_group` (Kategori Intervensi Guru) |
| --- | --- | --- | --- | --- |
| `01` | `0` | `neutral` | `Focused_Attentive` (Fokus / Memperhatikan) | `Neutral_Constructive` |
| `02` | `1` | `calm` | `Calm_Receptive` (Tenang / Siap Menerima Materi) | `Positive_Constructive` |
| `03` | `2` | `happy` | `Engaged_Enthusiastic` (Antusias / Aktif Belajar) | `Positive_Constructive` |
| `04` | `3` | `sad` | `Fatigued_Disengaged` (Lelah / Kehilangan Minat) | `Negative_Needs_Support` |
| `05` | `4` | `angry` | `Frustrated_Agitated` (Frustrasi terhadap Materi) | `Negative_Needs_Support` |
| `06` | `5` | `fearful` | `Anxious_Stressed` (Cemas / Tertekan saat Evaluasi) | `Negative_Needs_Support` |
| `07` | `6` | `disgust` | `Bored_Averse` (Bosan / Menolak Tugas) | `Negative_Needs_Support` |
| `08` | `7` | `surprised` | `Confused_Startled` (Bingung / Kaget dengan Konsep Baru) | `Neutral_Needs_Clarification` |

### Bagaimana Label Ini Bekerja di Setiap Modul Nantinya?

1. **Pada Modul 1 (CvT + MS-CAM)**: Model dilatih menggunakan kolom `label_id` (`0` s/d `7`) dengan fungsi *Cross-Entropy Loss*. Sebelum layer klasifikasi terakhir (*classifier head*), model mengekstrak layer representasi berdimensi 128-d/256-d beserta distribusi probabilitas 8 kelasnya sebagai **Vektor Status Afektif (*Affective State Vector*)**.


2. **Pada Modul 2 (GSW - Neocortical Operator)**: Ketika sistem menggabungkan vektor emosi dengan catatan belajar harian (*Günlük Öğrenme Kayıtları*), kolom `academic_affect_state` dan skor keyakinan (*confidence score*) diubah menjadi tupel semantik `(Aktor: Siswa_A, Aktivitas: Kuis Matematika, Kondisi_Afektif: Anxious_Stressed [0.89], Waktu: Minggu_2)`.


3. **Pembagian Data Bebas Kebocoran (*Subject-Independent Split*)**:
* **`train` (Aktor 01 – 18)**: 1.080 sampel (9 pria, 9 wanita) untuk melatih bobot CvT + MS-CAM.
* **`val` (Aktor 19 – 20)**: 120 sampel (1 pria, 1 wanita) untuk memilih model terbaik (*early stopping*).
* **`test` (Aktor 21 – 24)**: 240 sampel (2 pria, 2 wanita) untuk menguji akurasi akhir pada wajah dan suara orang baru yang belum pernah dilihat model.



---

## 4. Instalasi Pustaka Python di Laptop Lokal

Buka terminal / Command Prompt di folder proyek Anda, aktifkan *virtual environment*, lalu jalankan perintah berikut:

```bash
pip install opencv-python librosa matplotlib numpy pandas tqdm scikit-learn soundfile

```

---

## 5. Kode Ekstraksi Otomatis Satu per Satu (`extract_ravdess_1by1.py`)

Salin kode di bawah ini dan simpan sebagai **`extract_ravdess_1by1.py`**.
Skrip ini akan memproses data satu per satu secara berurutan:

1. Memfilter khusus data **Speech (`01`)** dan membuang *Song* (`02`).
2. Mencari titik tengah video, mendeteksi wajah dengan OpenCV, memotong (*crop*), dan mengubah ukurannya ke $224 \times 224 \times 3$ sesuai kebutuhan input model **CvT**.


3. Membaca file audio `.wav`, memotong bagian hening di awal/akhir, lalu mengekstrak 3 saluran matriks akustik: **Channel 0 = Log-Mel Spectrogram**, **Channel 1 = MFCC**, dan **Channel 2 = Delta-MFCC** berukuran $224 \times 224 \times 3$.


4. Menyimpan file **`.npy`** (untuk pelatihan GPU) sekaligus file gambar **`.jpg` dan `.png**` (agar Anda dapat melihat hasil ekstraksi setiap data satu per satu).

```python
import os
import glob
import cv2
import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Mode non-interaktif agar cepat dan tidak membuka jendela pop-up
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==========================================
# 1. KONFIGURASI DIREKTORI & PARAMETER
# ==========================================
RAW_VIDEO_DIR = "data/raw_ravdess/video_speech"
RAW_AUDIO_DIR = "data/raw_ravdess/audio_speech"
OUTPUT_BASE_DIR = "data/processed_dataset"

IMG_SIZE = 224          # Resolusi standar input Convolutional Vision Transformer (CvT)
SAMPLE_RATE = 16000     # Frekuensi sampling standar pemrosesan sinyal suara
AUDIO_DURATION = 3.0    # Durasi seragam dalam detik
SAVE_ALL_PNG_PREVIEWS = True  # Ubah ke False jika hanya ingin menyimpan 50 sampel gambar .png pertama agar lebih cepat

# Skema Pelabelan Terintegrasi (CvT + MS-CAM -> GSW)
LABEL_SCHEMA = {
    "01": (0, "neutral",   "Focused_Attentive",     "Neutral_Constructive"),
    "02": (1, "calm",      "Calm_Receptive",        "Positive_Constructive"),
    "03": (2, "happy",     "Engaged_Enthusiastic",  "Positive_Constructive"),
    "04": (3, "sad",       "Fatigued_Disengaged",   "Negative_Needs_Support"),
    "05": (4, "angry",     "Frustrated_Agitated",   "Negative_Needs_Support"),
    "06": (5, "fearful",   "Anxious_Stressed",      "Negative_Needs_Support"),
    "07": (6, "disgust",   "Bored_Averse",          "Negative_Needs_Support"),
    "08": (7, "surprised", "Confused_Startled",     "Neutral_Needs_Clarification")
}

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ==========================================
# 2. FUNGSI EKSTRAKSI WAJAH DARI VIDEO (.MP4)
# ==========================================
def extract_face_from_video(video_path, target_size=224):
    """Membaca video .mp4, mengambil frame tengah (puncak emosi), mendeteksi dan memotong wajah."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None

    # Ambil frame tepat di 50% durasi video (saat ekspresi mikro wajah sedang aktif)
    mid_frame = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
    ret, frame_bgr = cap.read()
    cap.release()

    if not ret or frame_bgr is None:
        return None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) > 0:
        # Ambil kotak wajah terbesar
        x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        pad_x, pad_y = int(0.12 * w), int(0.12 * h)
        y1, y2 = max(0, y - pad_y), min(frame_bgr.shape[0], y + h + pad_y)
        x1, x2 = max(0, x - pad_x), min(frame_bgr.shape[1], x + w + pad_x)
        face_crop_bgr = frame_bgr[y1:y2, x1:x2]
    else:
        # Fallback: Potong bagian tengah frame jika detektor gagal
        h, w, _ = frame_bgr.shape
        min_dim = min(h, w)
        sx, sy = (w - min_dim) // 2, (h - min_dim) // 2
        face_crop_bgr = frame_bgr[sy:sy+min_dim, sx:sx+min_dim]

    face_resized_bgr = cv2.resize(face_crop_bgr, (target_size, target_size), interpolation=cv2.INTER_AREA)
    face_resized_rgb = cv2.cvtColor(face_resized_bgr, cv2.COLOR_BGR2RGB)
    return face_resized_rgb, face_resized_bgr

# ==========================================
# 3. FUNGSI EKSTRAKSI MEL-SPEKTROGRAM & MFCC (.WAV)
# ==========================================
def matrix_to_uint8(mat, target_size=224):
    """Menormalisasi matriks 2D ke rentang [0, 255] uint8 dengan ukuran 224x224."""
    mat_resized = cv2.resize(mat, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    vmin, vmax = mat_resized.min(), mat_resized.max()
    if vmax - vmin > 1e-6:
        norm = (mat_resized - vmin) / (vmax - vmin)
    else:
        norm = np.zeros_like(mat_resized)
    return (norm * 255).astype(np.uint8)

def extract_acoustic_features(audio_path, target_size=224):
    """Mengekstrak matriks Mel-Spektrogram, MFCC, dan Delta-MFCC menjadi tensor 3-Channel."""
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)

    # Standarisasi panjang sinyal audio menjadi 3.0 detik
    target_len = int(SAMPLE_RATE * AUDIO_DURATION)
    if len(y_trimmed) < target_len:
        y_fixed = np.pad(y_trimmed, (0, target_len - len(y_trimmed)), mode='constant')
    else:
        y_fixed = y_trimmed[:target_len]

    # Ekstraksi Mel-Spektrogram (128 Mel bins)
    mel_spec = librosa.feature.melspectrogram(y=y_fixed, sr=sr, n_mels=128, n_fft=1024, hop_length=256, fmax=8000)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    # Ekstraksi MFCC (40 koefisien) & Delta-MFCC
    mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=40)
    delta_mfcc = librosa.feature.delta(mfcc)

    # Susun menjadi tensor 3-Channel (224, 224, 3) untuk input CvT
    ch0_mel = matrix_to_uint8(log_mel, target_size)
    ch1_mfcc = matrix_to_uint8(mfcc, target_size)
    ch2_delta = matrix_to_uint8(delta_mfcc, target_size)
    acoustic_tensor = np.stack([ch0_mel, ch1_mfcc, ch2_delta], axis=-1)

    return acoustic_tensor, log_mel, mfcc, sr

def save_visual_spectrogram_png(log_mel, mfcc, sr, out_png_path, title_info=""):
    """Menyimpan gambar visual Mel-Spektrogram dan MFCC berdampingan (.png)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    
    img1 = librosa.display.specshow(log_mel, sr=sr, hop_length=256, x_axis='time', y_axis='mel', fmax=8000, ax=axes[0], cmap='magma')
    axes[0].set_title(f"Mel-Spectrogram ({title_info})", fontsize=9)
    fig.colorbar(img1, ax=axes[0], format="%+2.0f dB")

    img2 = librosa.display.specshow(mfcc, sr=sr, hop_length=256, x_axis='time', ax=axes[1], cmap='viridis')
    axes[1].set_title(f"MFCC ({title_info})", fontsize=9)
    fig.colorbar(img2, ax=axes[1])

    plt.tight_layout()
    plt.savefig(out_png_path, dpi=100)
    plt.close(fig)

# ==========================================
# 4. ALUR UTAMA PEMROSESAN 1 PER 1
# ==========================================
def assign_data_split(actor_num):
    """Subject-Independent Split: Aktor 1-18 Train, 19-20 Val, 21-24 Test."""
    if actor_num <= 18:
        return "train"
    elif actor_num <= 20:
        return "val"
    else:
        return "test"

def main():
    # Buat seluruh sub-folder output secara otomatis
    dirs = [
        os.path.join(OUTPUT_BASE_DIR, "tensors_npy", "faces"),
        os.path.join(OUTPUT_BASE_DIR, "tensors_npy", "acoustics"),
        os.path.join(OUTPUT_BASE_DIR, "visual_preview", "faces_jpg"),
        os.path.join(OUTPUT_BASE_DIR, "visual_preview", "spectrograms_png"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    # 1. Kumpulkan semua file Audio Speech (.wav)
    wav_files = glob.glob(os.path.join(RAW_AUDIO_DIR, "**", "*.wav"), recursive=True)
    audio_index = {}
    for wpath in wav_files:
        fname = os.path.basename(wpath).replace(".wav", "")
        parts = fname.split("-")
        # Filter ketat: Harus 7 blok, Blok ke-1 == '03' (Audio), dan Blok ke-2 == '01' (SPEECH SAJA)
        if len(parts) == 7 and parts[1] == "01":
            sample_key = "-".join(parts[1:])  # contoh: 01-06-01-02-01-12
            audio_index[sample_key] = wpath

    # 2. Kumpulkan semua file Video Speech (.mp4)
    mp4_files = glob.glob(os.path.join(RAW_VIDEO_DIR, "**", "*.mp4"), recursive=True)
    video_index = {}
    for vpath in mp4_files:
        fname = os.path.basename(vpath).replace(".mp4", "")
        parts = fname.split("-")
        # Filter ketat: Blok ke-2 == '01' (SPEECH SAJA, abaikan Song '02')
        if len(parts) == 7 and parts[1] == "01":
            sample_key = "-".join(parts[1:])
            # Prioritaskan modality '02' (video-only) atau simpan jika belum ada di indeks
            if sample_key not in video_index or parts[0] == "02":
                video_index[sample_key] = vpath

    common_keys = sorted(list(set(audio_index.keys()).intersection(set(video_index.keys()))))
    print(f"Total file Audio Speech ditemukan : {len(audio_index)}")
    print(f"Total file Video Speech ditemukan : {len(video_index)}")
    print(f"Total pasangan 1-lawan-1 cocok    : {len(common_keys)} sampel (Target normal RAVDESS: 1440)\n")

    records = []
    for idx, key in enumerate(tqdm(common_keys, desc="Mengekstrak Data 1-per-1")):
        parts = key.split("-")
        # Struktur key (6 blok): [0]=vocal(01), [1]=emotion, [2]=intensity, [3]=statement, [4]=rep, [5]=actor
        emotion_code = parts[1]
        intensity_code = parts[2]
        actor_id = int(parts[5])
        gender = "M" if actor_id % 2 == 1 else "F"

        label_id, emotion_raw, academic_state, valence_grp = LABEL_SCHEMA[emotion_code]
        split_type = assign_data_split(actor_id)

        vpath = video_index[key]
        wpath = audio_index[key]

        # Ekstraksi Wajah & Akustik
        face_res = extract_face_from_video(vpath, IMG_SIZE)
        acoustic_res = extract_acoustic_features(wpath, IMG_SIZE)

        if face_res is None or acoustic_res is None:
            print(f"[PERINGATAN] Gagal mengekstrak sampel: {key}")
            continue

        face_rgb, face_bgr = face_res
        acoustic_tensor, log_mel, mfcc, sr = acoustic_res

        # Simpan Tensor .npy untuk Training Model CvT + MS-CAM
        face_npy_rel = f"tensors_npy/faces/{key}.npy"
        acou_npy_rel = f"tensors_npy/acoustics/{key}.npy"
        np.save(os.path.join(OUTPUT_BASE_DIR, face_npy_rel), face_rgb)
        np.save(os.path.join(OUTPUT_BASE_DIR, acou_npy_rel), acoustic_tensor)

        # Simpan Gambar .jpg (Wajah) dan .png (Spektrogram) untuk Inspeksi Visual
        face_jpg_rel = f"visual_preview/faces_jpg/{key}_{emotion_raw}.jpg"
        cv2.imwrite(os.path.join(OUTPUT_BASE_DIR, face_jpg_rel), face_bgr)

        spec_png_rel = f"visual_preview/spectrograms_png/{key}_{emotion_raw}.png"
        if SAVE_ALL_PNG_PREVIEWS or idx < 50:
            save_visual_spectrogram_png(
                log_mel, mfcc, sr,
                os.path.join(OUTPUT_BASE_DIR, spec_png_rel),
                title_info=f"{emotion_raw} | Actor {actor_id:02d}"
            )

        records.append({
            "sample_id": key,
            "actor_id": actor_id,
            "gender": gender,
            "split": split_type,
            "label_id": label_id,
            "emotion_raw": emotion_raw,
            "intensity": "normal" if intensity_code == "01" else "strong",
            "academic_affect_state": academic_state,
            "valence_group": valence_grp,
            "face_npy_path": face_npy_rel,
            "acoustic_npy_path": acou_npy_rel,
            "face_jpg_path": face_jpg_rel,
            "spec_png_path": spec_png_rel
        })

    df = pd.DataFrame(records)
    csv_out = os.path.join(OUTPUT_BASE_DIR, "metadata_labels.csv")
    df.to_csv(csv_out, index=False)

    print("\n==========================================")
    print(f"EKSTRAKSI SELESAI! File label tersimpan di: {csv_out}")
    print("Ringkasan Pembagian Data (Split):")
    print(df["split"].value_counts())
    print("\nRingkasan Distribusi Kelas Emosi:")
    print(df[["label_id", "emotion_raw", "academic_affect_state"]].value_counts().sort_index())
    print("==========================================")

if __name__ == "__main__":
    main()

```

---

## 6. Kode Pembuatan Dataset Uji Ketidaksinkronan Saluran (`build_discordant_set.py`)

Dalam arsitektur makalah Anda, modul **MS-CAM** digunakan secara spesifik karena kemampuannya memberikan pembobotan dinamis melalui cabang atensi global (*global average pooling*) dan lokal (*pointwise convolution*) saat ekspresi wajah dan intonasi suara siswa tidak selaras (misalnya wajah terlihat tenang tetapi suara mengindikasikan stres/cemas).

Simpan kode berikut sebagai **`build_discordant_set.py`** dan jalankan setelah `extract_ravdess_1by1.py` selesai:

```python
import os
import pandas as pd

OUTPUT_BASE_DIR = "data/processed_dataset"
CSV_PATH = os.path.join(OUTPUT_BASE_DIR, "metadata_labels.csv")

def build_discordant_test_set():
    df = pd.read_csv(CSV_PATH)
    test_df = df[df["split"] == "test"].copy()

    # Wajah yang tampak tenang/fokus di depan kamera (neutral / calm)
    calm_faces = test_df[test_df["emotion_raw"].isin(["neutral", "calm"])]

    # Suara yang sebenarnya menyimpan emosi negatif/stres/bingung
    hidden_emotions = test_df[test_df["emotion_raw"].isin(["fearful", "angry", "sad", "surprised"])]

    discordant_pairs = []
    for _, audio_row in hidden_emotions.iterrows():
        actor = audio_row["actor_id"]
        # Cari foto wajah tenang dari aktor yang SAMA
        actor_calm_faces = calm_faces[calm_faces["actor_id"] == actor]
        if not actor_calm_faces.empty:
            face_row = actor_calm_faces.iloc[0]
            discordant_pairs.append({
                "discordant_id": f"async_{audio_row['sample_id']}",
                "actor_id": actor,
                "apparent_face_emotion": face_row["emotion_raw"],
                "true_vocal_emotion": audio_row["emotion_raw"],
                "true_label_id": audio_row["label_id"],
                "true_academic_state": audio_row["academic_affect_state"],
                "face_npy_path": face_row["face_npy_path"],           # Input Wajah: Tenang/Netral
                "acoustic_npy_path": audio_row["acoustic_npy_path"]   # Input Audio: Cemas/Frustrasi/Lelah
            })

    disc_df = pd.DataFrame(discordant_pairs)
    out_csv = os.path.join(OUTPUT_BASE_DIR, "metadata_discordant.csv")
    disc_df.to_csv(out_csv, index=False)
    print(f"Berhasil membuat {len(disc_df)} sampel uji Asinkron (Wajah Tenang vs Suara Stres) di: {out_csv}")

if __name__ == "__main__":
    build_discordant_test_set()

```

---

## 7. Daftar Periksa (Checklist) Verifikasi Hasil Tahap 1

Setelah Anda menjalankan kedua skrip di atas di laptop Anda, pastikan 4 indikator keberhasilan ini terpenuhi sebelum kita melangkah ke **Tahap 2 (Training CvT + MS-CAM di Modal.com)**:

1. **Jumlah Baris di `metadata_labels.csv**`: Terdapat tepat **1.440 baris data** (1.080 `train`, 120 `val`, dan 240 `test`).
2. **Kualitas Visual Wajah (`visual_preview/faces_jpg/`)**: Buka 5–10 file `.jpg` secara acak; pastikan wajah aktor terlihat jelas di tengah gambar dan berukuran $224 \times 224$ piksel.
3. **Kualitas Visual Spektrogram (`visual_preview/spectrograms_png/`)**: Buka beberapa file `.png`; pastikan grafik **Mel-Spectrogram** dan **MFCC** menampilkan pola kontur warna yang jelas dan tidak kosong/hitam semua.


4. **Ukuran Folder `tensors_npy/**`: Folder `data/processed_dataset/tensors_npy/` hanya akan berukuran sekitar **~430 MB** (terdiri dari 1.440 file `.npy` wajah dan 1.440 file `.npy` akustik). Hanya folder `tensors_npy/` dan kedua file `.csv` inilah yang nantinya akan diunggah ke `modal.Volume` untuk proses pelatihan GPU yang cepat dan murah.
