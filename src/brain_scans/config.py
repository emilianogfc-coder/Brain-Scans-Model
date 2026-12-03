"""All the project's settings"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Dataset settings
S3_BUCKET = os.getenv("S3_BUCKET")
S3_PREFIX = os.getenv("S3_PREFIX")
EXTERNAL_PREFIX = f"{S3_PREFIX}/external"
AWS_REGION = os.getenv("AWS_REGION")

# Where the outputs are saved
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings.parquet"
EXTERNAL_EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings_ucsf.parquet"
CLASSIFIER_PATH = ARTIFACTS_DIR / "classifier.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Embedding model
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
EMBEDDING_DIM = 512

# Preprocessing
RGB_CHANNELS = (0, 2, 3) # FLAIR, T1-Gd, T2
SLICES_PER_CLASS = 10
MIN_BRAIN_PIXELS = 2000 # skip slices with less brain than ~3.5% of 240x240

SEED = 42
HOLDOUT_FRACTION = 0.1 # 10% validation, 10% test, 80% train