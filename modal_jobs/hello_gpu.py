"""Modal GPU smoke test for Affective-PRAG M1 training environment.

Run after `modal setup`:
    modal run modal_jobs/hello_gpu.py
"""

import modal

app = modal.App("affective-prag-smoke-test")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.4.0",
    "transformers>=4.45.0",
    "timm>=1.0.0",
    "numpy>=2.0.0",
)


@app.function(image=image, gpu="L4", timeout=180)
def check_gpu_environment() -> dict:
    import platform
    import torch
    import transformers

    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else 0.0
    )

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": device_name,
        "vram_gb": vram_gb,
    }
    print("=== Modal GPU Smoke Test ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return info


@app.local_entrypoint()
def main() -> None:
    res = check_gpu_environment.remote()
    print("\nSmoke test completed successfully:", res)
