"""Module 4 (M4): Human-in-the-Loop Teacher Decision-Support Dashboard (Local Streamlit Application)."""

from __future__ import annotations

import os

# Guard against Windows Conda MKL + PyTorch CPU OpenMP (`libiomp5md.dll`) duplicate init Error #15
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__all__ = [
    "data_loader",
    "m1_live",
    "sandbox_engine",
    "ui_components",
]
