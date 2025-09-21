#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path
import csv
import math
import shutil
from tqdm import tqdm
import cv2
import numpy as np
import random

# ========================= CONFIG =========================
base = Path(__file__).parent

# INPUT: new folder structure
input_root = base / "pngs_by_patient"  # patient folders: pngs_by_patient/<patient>/*.png

# OUTPUT: low-field images (flat folder) + Colab-ready splits
lowfield_dir = base / "Dataset/pngs_low_field"
output_base  = base / "Dataset/images_to_colab"
train_clean  = output_base / "training_clean"
train_noisy  = output_base / "training_noisy"
val_clean    = output_base / "validation_clean"
val_noisy    = output_base / "validation_noisy"
test_clean   = output_base / "test_clean"
test_noisy   = output_base / "test_noisy"

write_csv_map = True  # keep a degradation map CSV (like before)

# ---- Split sizing ----
# We'll hold out EXACTLY 2 patients for validation and 2 for test (patient-level split, no leakage),
# then sample up to these counts from each split.
TRAIN_TARGET = 4000
VAL_TARGET   = 500
TEST_TARGET  = 500
VAL_PATIENTS = 2
TEST_PATIENTS= 2

# Random seed (for reproducibility) – used for both degradation RNG and sampling/shuffling
RANDOM_SEED = 42

# ---- Low-field generation variables ----
# Downsampling
DOWNSAMPLE_SCALE = 0.5  # e.g., 0.5 → half-resolution

# Gaussian noise
NOISE_STD_RANGE = (8.0, 28.0)  # On 0–255 scale
NOISE_APPLY_P = 1.0            # Always apply for training dataset

# Gaussian blur
BLUR_APPLY_P = 0.9
BLUR_SIGMA_RANGE = (0.6, 1.5)  # Reasonable for low-field
BLUR_KERNEL_MAX = 9            # Will be computed based on sigma

# Contrast degradation
CONTRAST_APPLY_P = 0.7
ALPHA_RANGE = (0.6, 0.9)       # Contrast multiplier
BETA_RANGE = (-10, 10)         # Brightness shift
# =========================================================


# ----------------- Low-field ops -----------------

# downsample image based on the assigned variable above, resizing it to the new size, then upscaling back to original size artificially.
def downsample_image(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape
    new_size = (int(w * scale), int(h * scale))
    small = cv2.resize(img, new_size, interpolation=cv2.INTER_LINEAR)
    upscaled = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return upscaled

# add gaussian noise to the image based on the variables.
def add_gaussian_noise(img: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0, std, size=img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

# applies gaussian blur to the image based on the variables above.
def apply_gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    k = max(3, int(math.ceil(sigma * 6)) | 1)  # ensure odd
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)

# adjust the contrast of the image based on the variables above.
def adjust_contrast(img: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    adjusted = img.astype(np.float32) * alpha + beta
    return np.clip(adjusted, 0, 255).astype(np.uint8)


# ----------------- Helpers -----------------

# lists patients with their image paths
def list_patient_pngs(root: Path):
    """Return dict: patient_id -> [Path, ...] (sorted)."""
    patients = {}
    for pdir in sorted([d for d in root.iterdir() if d.is_dir()]):
        pid = pdir.name
        imgs = sorted([p for p in pdir.glob("*.png")])
        if imgs:
            patients[pid] = imgs
    return patients

# renames images to have unique names based on patient name.
def unique_names(patient_id: str, img_path: Path):
    """
    Unique, collision-free base names for clean/noisy files after flattening.
    Embed patient ID. Keep original stem (may include _fNNN).
    """
    stem = img_path.stem  # e.g., img_000123 or img_000123_f007
    clean_name = f"{patient_id}__{stem}.png"
    noisy_name = f"{patient_id}__{stem}_lowfield.png"
    return clean_name, noisy_name

# creates a low-field image for the input image, applying all the steps above based on the variables above.
def degrade_one(img_gray_u8: np.ndarray, rng: np.random.Generator):
    """Apply the full low-field chain."""
    degraded = downsample_image(img_gray_u8, DOWNSAMPLE_SCALE)

    # Noise
    apply_noise = rng.random() < NOISE_APPLY_P
    noise_std = float(rng.uniform(*NOISE_STD_RANGE)) if apply_noise else 0.0
    if apply_noise:
        degraded = add_gaussian_noise(degraded, noise_std, rng)

    # Blur
    apply_blur = rng.random() < BLUR_APPLY_P
    blur_sigma = float(rng.uniform(*BLUR_SIGMA_RANGE)) if apply_blur else 0.0
    if apply_blur and blur_sigma > 0:
        degraded = apply_gaussian_blur(degraded, blur_sigma)

    # Contrast
    apply_contrast = rng.random() < CONTRAST_APPLY_P
    alpha = float(rng.uniform(*ALPHA_RANGE)) if apply_contrast else 1.0
    beta  = float(rng.uniform(*BETA_RANGE))  if apply_contrast else 0.0
    if apply_contrast:
        degraded = adjust_contrast(degraded, alpha, beta)

    return degraded, noise_std, blur_sigma, alpha, beta


# creates train/validation/test splits
def sample_split(patients_dict, rng_np, n_val_pat=2, n_test_pat=2,
                 train_target=4000, val_target=500, test_target=500):
    """Patient-level split; then sample up to target counts per split."""
    all_patients = sorted(patients_dict.keys())
    if len(all_patients) < (n_val_pat + n_test_pat + 1):
        raise SystemExit(f"Not enough patients ({len(all_patients)}) to hold out {n_val_pat}+{n_test_pat}.")

    perm = rng_np.permutation(len(all_patients))
    val_pat_ids  = [all_patients[i] for i in perm[:n_val_pat]]
    test_pat_ids = [all_patients[i] for i in perm[n_val_pat:n_val_pat+n_test_pat]]
    train_pat_ids= [all_patients[i] for i in perm[n_val_pat+n_test_pat:]]

    # Gather paths
    train_paths = [p for pid in train_pat_ids for p in patients_dict[pid]]
    val_paths   = [p for pid in val_pat_ids   for p in patients_dict[pid]]
    test_paths  = [p for pid in test_pat_ids  for p in patients_dict[pid]]

    # Sample (without replacement)
    def _sample(paths, target):
        if target is None or target >= len(paths):
            return paths
        idx = rng_np.choice(len(paths), size=target, replace=False)
        return [paths[i] for i in sorted(idx)]

    return {
        "train_patients": train_pat_ids,
        "val_patients":   val_pat_ids,
        "test_patients":  test_pat_ids,
        "train": _sample(train_paths, train_target),
        "val":   _sample(val_paths,   val_target),
        "test":  _sample(test_paths,  test_target),
    }


# ensures that the desired folders exist and creates them if not
def ensure_dirs():
    for d in [lowfield_dir, train_clean, train_noisy, val_clean, val_noisy, test_clean, test_noisy]:
        d.mkdir(parents=True, exist_ok=True)


def main():
    # Seeds
    rng_np = np.random.default_rng(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    # 1) Discover images per patient
    patients = list_patient_pngs(input_root)
    if not patients:
        raise SystemExit(f"No PNGs found under {input_root}")
    print(f"Found {len(patients)} patients.")

    # 2) Split by patient, then sample counts
    split = sample_split(
        patients, rng_np,
        n_val_pat=VAL_PATIENTS, n_test_pat=TEST_PATIENTS,
        train_target=TRAIN_TARGET, val_target=VAL_TARGET, test_target=TEST_TARGET
    )
    print(f"Patients → train: {len(split['train_patients'])}, val: {len(split['val_patients'])}, test: {len(split['test_patients'])}")
    print(f"Images   → train: {len(split['train'])}, val: {len(split['val'])}, test: {len(split['test'])}")

    ensure_dirs()

    # 3) Degrade ONLY the selected images (faster) and copy paired files into split folders
    if write_csv_map:
        csv_path = lowfield_dir / "degradation_map.csv"
        csv_rows = [
            ("input_path", "output_path", "noise_std", "blur_sigma", "contrast_alpha", "contrast_beta")
        ]

    # Helper to process one split
    def process_split(name, paths, out_clean_dir, out_noisy_dir):
        nonlocal csv_rows
        bar = tqdm(paths, desc=f"{name}: degrading + copying", unit="img")
        for p in bar:
            # patient id = parent folder name
            patient_id = p.parent.name
            clean_name, noisy_name = unique_names(patient_id, p)

            # read gray
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                bar.write(f"Warning: failed to load {p}")
                continue

            # degrade
            degraded, noise_std, blur_sigma, alpha, beta = degrade_one(img, rng_np)

            # save degraded to the global lowfield folder (flat)
            noisy_path = lowfield_dir / noisy_name
            cv2.imwrite(str(noisy_path), degraded)

            # copy clean + noisy into split folders with the unique names
            shutil.copy2(p, out_clean_dir / clean_name)
            shutil.copy2(noisy_path, out_noisy_dir / noisy_name)

            # CSV row
            if write_csv_map:
                csv_rows.append((
                    str(p), str(noisy_path),
                    f"{noise_std:.2f}", f"{blur_sigma:.2f}",
                    f"{alpha:.2f}", f"{beta:.1f}"
                ))

    # Train / Val / Test
    process_split("train", split["train"], train_clean, train_noisy)
    process_split("val",   split["val"],   val_clean,   val_noisy)
    process_split("test",  split["test"],  test_clean,  test_noisy)

    # 4) Write degradation map if requested
    if write_csv_map:
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(csv_rows)

    # 5) Write a splits manifest (optional, handy for bookkeeping)
    manifest = output_base / "splits_manifest.csv"
    with manifest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","patient_id","orig_path","clean_dest","noisy_dest"])
        for split_name, (cdir, ndir, paths) in {
            "train": (train_clean, train_noisy, split["train"]),
            "val":   (val_clean,   val_noisy,   split["val"]),
            "test":  (test_clean,  test_noisy,  split["test"]),
        }.items():
            for p in paths:
                pid = p.parent.name
                clean_name, noisy_name = unique_names(pid, p)
                w.writerow([
                    split_name, pid, str(p),
                    str((cdir / clean_name).resolve()),
                    str((ndir / noisy_name).resolve())
                ])

    print("\n✅ Done.")
    print(f"Low-field images: {lowfield_dir.resolve()}")
    print(f"Splits written under: {output_base.resolve()}")
    if write_csv_map:
        print(f"Degradation CSV: {csv_path.resolve()}")
    print(f"Splits manifest: {manifest.resolve()}")

if __name__ == "__main__":
    main()
