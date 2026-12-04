"""Project paths; Keras datasets and pretrained weights are cached in data/keras."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
os.environ.setdefault("KERAS_HOME", str(DATA_DIR / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
