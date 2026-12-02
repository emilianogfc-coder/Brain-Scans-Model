"""Turning slices into vectors with BiomedCLIP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import config, data, preprocessing

def load_biomedclip(device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = open_clip.create_model_from_pretrained(config.BIOMEDCLIP)
    return model.eval().to(device), preprocess, device

@torch.inference_mode()
def embed_images(images, model, preprocess, device) -> np.ndarray:
    batch = torch.stack([preprocess(img) for img in images]).to(device)
    return model.encode_image(batch, normalize=True).cpu().numpy()

def build_embeddings(limit: int | None = None, workers: int = 8) -> pd.DataFrame:
    patients = data.list_patients()[:limit]
    image_keys, label_keys = zip(*patients)
    model, preprocess, device = load_biomedclip()

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(preprocessing.prepare_patient, range(len(patients)), image_keys, label_keys)
        for patient_id, picks, images in tqdm(jobs, total=len(patients), desc="Embedding"):
            if not images:
                continue
            vectors = embed_images(images, model, preprocess, device)
            for (z, label), vector in zip(picks, vectors, strict=True):
                rows.append({"patient_id": patient_id, "slice": z, "label": label, "embeddings": vector})
    
    return pd.DataFrame(rows)

def save_embeddings(df: pd.DataFrame, path: Path = config.EMBEDDINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)

def load_embeddings(path: Path = config.EMBEDDINGS_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)

def to_arrays(df: pd.DataFrame):
    """"Split the table into x (vectors), y (labels) and groups (patient IDs)."""
    X = np.stack(df["embeddings"].to_numpy())
    y = df["label"].to_numpy()
    groups = df["patient_id"].to_numpy()
    return X, y, groups

def main():
    parser = argparse.ArgumentParser(description="Embed MRI slices with BiomedCLIP.")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N patients")
    parser.add_argument("--out", type=Path, default=config.EMBEDDINGS_PATH)
    args = parser.parse_args()

    df = build_embeddings(limit=args.limit)
    save_embeddings(df, args.out)
    print(f"Saved {len(df)} slices from {df['patient_id'].nunique()} patients to {args.out}")


if __name__ == "__main__":
    main()