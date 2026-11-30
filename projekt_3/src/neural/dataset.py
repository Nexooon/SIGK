import csv
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from neural.features import encode_scene_features


def create_or_load_splits(dataset_dir: str, seed: int = 42):
    """Tworzy (lub wczytuje) deterministyczny podział: 70% train (2100), 10% val (300), 20% test (600)."""
    splits_path = os.path.join(dataset_dir, "splits.json")
    csv_path = os.path.join(dataset_dir, "metadata.csv")

    with open(csv_path, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if os.path.exists(splits_path):
        with open(splits_path, mode="r", encoding="utf-8") as f:
            splits = json.load(f)
        return rows, splits

    n = len(rows)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()

    n_test = int(round(0.20 * n))  # 600 dla 3000 obrazów
    n_val = int(round(0.10 * n))   # 300 dla 3000 obrazów

    splits = {
        "test": indices[:n_test],
        "val": indices[n_test : n_test + n_val],
        "train": indices[n_test + n_val :],
    }

    with open(splits_path, mode="w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print(
        f"Zapisano podział zbioru w {splits_path}: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )
    return rows, splits


class PhongDataset(Dataset):
    def __init__(self, dataset_dir: str, split: str = "train", feature_mode: str = "relative"):
        self.dataset_dir = dataset_dir
        self.images_dir = os.path.join(dataset_dir, "images")
        self.feature_mode = feature_mode

        rows, splits = create_or_load_splits(dataset_dir)
        self.samples = [rows[i] for i in splits[split]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]

        obj_pos = [float(row["obj_x"]), float(row["obj_y"]), float(row["obj_z"])]
        light_pos = [float(row["light_x"]), float(row["light_y"]), float(row["light_z"])]
        diffuse_rgb = [float(row["diffuse_r"]), float(row["diffuse_g"]), float(row["diffuse_b"])]
        shininess = float(row["shininess"])

        cond = encode_scene_features(
            obj_pos=obj_pos,
            light_pos=light_pos,
            diffuse_rgb=diffuse_rgb,
            shininess=shininess,
            mode=self.feature_mode,
        )

        img_path = os.path.join(self.images_dir, row["filename"])
        img = Image.open(img_path).convert("RGB")
        img_np = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1))
        cond_tensor = torch.from_numpy(cond)

        return cond_tensor, img_tensor, row["filename"]
