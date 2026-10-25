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
# Deteksi otomatis direktori input sesuai struktur folder di proyek
if os.path.exists("data/raw_ravdess/video_speech") and os.path.exists("data/raw_ravdess/audio_speech"):
    RAW_VIDEO_DIR = "data/raw_ravdess/video_speech"
    RAW_AUDIO_DIR = "data/raw_ravdess/audio_speech"
elif os.path.exists("dataset"):
    # Mendukung struktur yang saat ini ada: dataset/Video_Speech_Actor_XX dan dataset/Audio_Speech_Actors_01-24
    RAW_VIDEO_DIR = "dataset"
    RAW_AUDIO_DIR = "dataset/Audio_Speech_Actors_01-24" if os.path.exists("dataset/Audio_Speech_Actors_01-24") else "dataset"
else:
    RAW_VIDEO_DIR = "data/raw_ravdess/video_speech"
    RAW_AUDIO_DIR = "data/raw_ravdess/audio_speech"

# Folder output baru khusus dataset hasil ekstraksi yang bersih
OUTPUT_BASE_DIR = "data/processed_dataset"

IMG_SIZE = 224          # Resolusi standar input Convolutional Vision Transformer (CvT)
SAMPLE_RATE = 16000     # Frekuensi sampling standar pemrosesan sinyal suara
AUDIO_DURATION = 3.0    # Durasi seragam dalam detik
SAVE_ALL_PNG_PREVIEWS = True  # Simpan visual spektrogram untuk semua sampel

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

    print(f"Mencari audio di : {RAW_AUDIO_DIR}")
    print(f"Mencari video di : {RAW_VIDEO_DIR}")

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

    if len(common_keys) == 0:
        print("[ERROR] Tidak ditemukan pasangan yang cocok! Periksa jalur direktori RAW_AUDIO_DIR dan RAW_VIDEO_DIR.")
        return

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

        if (idx + 1) % 100 == 0 or (idx + 1) == len(common_keys):
            print(f"--> Kemajuan: {idx + 1}/{len(common_keys)} sampel selesai diproses...", flush=True)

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
