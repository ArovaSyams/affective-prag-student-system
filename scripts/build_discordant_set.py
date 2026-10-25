import os
import pandas as pd

OUTPUT_BASE_DIR = "data/processed_dataset"
CSV_PATH = os.path.join(OUTPUT_BASE_DIR, "metadata_labels.csv")

def build_discordant_test_set():
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] File metadata tidak ditemukan: {CSV_PATH}. Harap jalankan extract_ravdess_1by1.py terlebih dahulu.")
        return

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
