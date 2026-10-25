"""Fast & Reliable Dataset v2 Uploader to Modal Volume (`affect-data`).

Instead of uploading 2,884 small `.npy` files individually over HTTP (which stalls on
Windows socket concurrency limits), this script:
1. Compresses `data/processed_v2/` into a single archive `data/processed_v2.tar.gz`.
2. Uploads the single archive to Modal Volume `affect-data` (skips if already uploaded).
3. Invokes a lightweight CPU function on Modal to extract `/mnt/processed_v2.tar.gz`
   into `/mnt/processed_v2/`, remove the archive, commit the volume, and verify file
   counts directly inside Modal storage.
"""

from __future__ import annotations

import tarfile
import time
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_V2_DIR = PROJECT_ROOT / "data" / "processed_v2"
ARCHIVE_PATH = PROJECT_ROOT / "data" / "processed_v2.tar.gz"
VOLUME_NAME = "affect-data"

app = modal.App("affective-prag-upload-v2")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={"/mnt": vol}, cpu=2.0, timeout=600)
def unpack_and_verify_remote() -> dict:
    """Unpack `/mnt/processed_v2.tar.gz` inside Modal Volume and verify counts."""
    import tarfile
    from pathlib import Path

    mnt = Path("/mnt")
    tar_path = mnt / "processed_v2.tar.gz"
    v2_dir = mnt / "processed_v2"

    if tar_path.exists():
        print(f"Unpacking {tar_path} ({tar_path.stat().st_size / (1024**2):.2f} MB) on Modal...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=mnt)
        tar_path.unlink()
        vol.commit()
    elif not v2_dir.exists():
        raise FileNotFoundError(f"Neither {tar_path} nor {v2_dir} found on Modal Volume!")

    n_faces = len(list((v2_dir / "tensors_npy" / "faces").glob("*.npy")))
    n_acou = len(list((v2_dir / "tensors_npy" / "acoustics").glob("*.npy")))
    meta_files = [p.name for p in v2_dir.glob("*") if p.is_file()]

    summary = {
        "volume_name": VOLUME_NAME,
        "remote_path": "/processed_v2",
        "face_npy_count": n_faces,
        "acoustic_npy_count": n_acou,
        "metadata_files": sorted(meta_files),
    }
    print("Remote verification summary:", summary)
    return summary


def build_local_archive() -> Path:
    """Create `data/processed_v2.tar.gz` with fast gzip compression (compresslevel=1)."""
    from tqdm import tqdm

    if not PROCESSED_V2_DIR.exists():
        raise FileNotFoundError(f"Missing {PROCESSED_V2_DIR}")

    all_files = sorted([p for p in PROCESSED_V2_DIR.rglob("*") if p.is_file()])
    print(f"Packing {len(all_files)} files into {ARCHIVE_PATH.name} (compresslevel=1)...")
    t0 = time.time()
    with tarfile.open(ARCHIVE_PATH, "w:gz", compresslevel=1) as tar:
        for fpath in tqdm(all_files, desc="Compressing v2"):
            arcname = f"processed_v2/{fpath.relative_to(PROCESSED_V2_DIR).as_posix()}"
            tar.add(fpath, arcname=arcname)

    size_mb = ARCHIVE_PATH.stat().st_size / (1024**2)
    print(f"Archive created in {time.time() - t0:.1f}s: {size_mb:.2f} MB")
    return ARCHIVE_PATH


@app.local_entrypoint()
def main() -> None:
    remote_entries = [entry.path for entry in vol.listdir("/")]
    print("Current Modal Volume root entries:", remote_entries)

    if "processed_v2.tar.gz" not in remote_entries and "/processed_v2.tar.gz" not in remote_entries and "processed_v2" not in remote_entries and "/processed_v2" not in remote_entries:
        archive = ARCHIVE_PATH if ARCHIVE_PATH.exists() else build_local_archive()
        size_mb = archive.stat().st_size / (1024**2)
        print(f"Uploading single archive ({size_mb:.2f} MB) to Modal Volume '{VOLUME_NAME}'...")
        t0 = time.time()
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(archive), "/processed_v2.tar.gz")
        print(f"Upload finished in {time.time() - t0:.1f}s.")
    else:
        print("Archive or folder already present on Modal Volume; skipping upload.")

    print("Running remote unpack & verification on Modal...")
    res = unpack_and_verify_remote.remote()
    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()
    print("\n=== Modal Volume Upload & Verification Complete ===")
    print(res)
