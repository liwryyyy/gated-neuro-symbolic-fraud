"""Central configuration for improved neuro-symbolic fraud detection experiments."""
from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "work" / "data" / "kaggle" / "creditcard.csv"
OUTPUT_ROOT = ROOT_DIR / "outputs" / "improved"

# Keep temporary / matplotlib caches inside E: project workspace
TEMP_DIR = ROOT_DIR / "work" / "temp"
MPL_CONFIG_DIR = ROOT_DIR / "work" / "matplotlib"

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

SEED = 42
DEFAULT_BATCH_SIZE = 512
DEFAULT_EPOCHS = 30
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_NUM_THREADS = min(8, os.cpu_count() or 4)
