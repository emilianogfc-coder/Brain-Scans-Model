"""
Reading the dataset form the S3 bucket and splitting the patients.

nibabel only reads the NIfTI files and the labels come from the dataset's own masks files:
    - 0: background
    - 1: Edema
    - 2: Non-enhancing tumor
    - 3: Enhancing tumor
"""

import gzip
import json
import os
from functools import cache
from pathlib import Path

import boto3
import nibabel as nib
import numpy as np

from . import config

@cache
def _s3_client(pid: int):
    return boto3.client("s3", region_name = config.AWS_REGION)

def read_s3(key: str, prefix: str | None = None) -> bytes:
    """Download one file from the dataset folder in S3 and return its bytes."""
    prefix = prefix or config.S3_PREFIX
    return _s3_client(os.getpid()).get_object(Bucket=config.S3_BUCKET, Key=f"{prefix}/{key}")["Body"].read()

def load_nifti(key: str, prefix: str | None = None) -> np.ndarray:
    """Loads the file from S3 as NumPy array.
    
    Scans from the dataset come out as (240, 240, 155, 4): height, width, slices, MRI sequences.
    Masks come out as (240, 240, 155).
    """

    raw = read_s3(key, prefix)
    if key.endswith(".gz"):
        raw = gzip.decompress(raw)
    return nib.Nifti1Image.from_bytes(raw).get_fdata(dtype=np.float32)

def list_patients(prefix: str | None = None) -> list[tuple[str, str]]:
    """Returns (image_key, label_key) pairs fore very patient in dataset.json"""
    training = json.loads(read_s3("dataset.json", prefix))["training"]
    return [
        (t["image"].removeprefix("./"), t["label"].removeprefix("./"))
        for t in training
    ]

def patient_id(image_key: str) -> str:
    return Path(image_key).name.removesuffix(".nii.gz")

def split_patients(patient_ids, holdout = config.HOLDOUT_FRACTION, seed = config.SEED) -> tuple[list[str], list[str], list[str]]:
    """Splits the patients because neighboring slices of the same scan look almost identical.
    If one patient appears in both training and test sets the scores will be inflated.
    """

    ids = sorted(set(patient_ids))
    order = np.random.default_rng(seed).permutation(len(ids))
    n = int(len(ids) * holdout)
    test = [ids[i] for i in order[:n]]
    val = [ids[i] for i in order[n : 2 * n]]
    train = [ids[i] for i in order[2 * n:]]

    return train, val, test