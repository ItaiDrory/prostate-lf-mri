#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

# replace any character that is not alphanumeric, underscore, period or hyphen with underscore, or 'unknown' if unsuccessful
def sanitize(text: str) -> str:
    if text is None:
        return "unknown"
    text = str(text).strip()
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text) or "unknown"

# convert DICOM to a numpy pixel array
def read_pixel_array(ds):
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept
    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr_min, arr_max = np.nanmin(arr), np.nanmax(arr)
        arr = arr_max - (arr - arr_min)
    return arr

# normalize pixel values by percentiles
def percentile_normalize(img, p_low=0.5, p_high=99.5):
    finite = np.isfinite(img)
    if not np.any(finite):
        return np.zeros_like(img, dtype=np.uint8)
    lo, hi = np.percentile(img[finite], [p_low, p_high])
    if hi <= lo:
        lo, hi = float(np.nanmin(img)), float(np.nanmax(img))
        if hi <= lo:
            return np.zeros_like(img, dtype=np.uint8)
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    return (img * 255).astype(np.uint8)

# save the processed image as png
def save_png(array2d, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array2d).save(out_path)

# load dicom series to a map by subjet (patient)
def load_series_to_subject_map(csv_path: Path):
    mapping = {}
    if not csv_path.exists():
        return mapping
    def norm(s): return s.strip().lower()
    want_series = {"series uid", "series_uid", "seriesinstanceuid"}
    want_subject = {"subject id", "subject_id", "patientid", "patient id"}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            return {}
        try:
            series_col = next(c for c in rdr.fieldnames if norm(c) in want_series)
            subj_col   = next(c for c in rdr.fieldnames if norm(c) in want_subject)
        except StopIteration:
            return {}
        for row in rdr:
            s = row.get(series_col, "").strip()
            u = row.get(subj_col, "").strip()
            if s and u:
                mapping[s] = u
    return mapping

def main():
    base = Path(__file__).parent
    dicom_root = base / "PROSTATE_MRI"
    out_root   = base / "pngs_by_patient"
    meta_csv   = base / "metadata.csv"
    index_csv  = out_root / "index.csv"

    if not dicom_root.exists():
        raise SystemExit(f"Input folder not found: {dicom_root}")

    series_to_subject = load_series_to_subject_map(meta_csv)

    dcm_paths = sorted(
        p for p in dicom_root.rglob("*")
        if p.is_file() and (p.suffix.lower() in (".dcm", "") )
    )
    if not dcm_paths:
        raise SystemExit("No DICOM files found.")

    print(f"Scanning {len(dcm_paths)} files...")
    out_root.mkdir(parents=True, exist_ok=True)

    per_patient_counts = {}

    with index_csv.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)  # <-- renamed (fix 1)
        writer.writerow([
            "patient_id", "study_uid", "series_uid", "sop_instance_uid",
            "frame_index", "dicom_path", "png_path", "height", "width"
        ])

        count_files, count_pngs, errors = 0, 0, 0

        for path in dcm_paths:
            try:
                ds = pydicom.dcmread(path, force=True)

                patient_id = str(getattr(ds, "PatientID", "")).strip()
                if not patient_id:
                    series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
                    patient_id = series_to_subject.get(series_uid, "") or "unknown"
                patient_id_sanit = sanitize(patient_id)

                study_uid  = str(getattr(ds, "StudyInstanceUID", "")).strip()
                series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
                sop_uid    = str(getattr(ds, "SOPInstanceUID", "")).strip()

                arr = read_pixel_array(ds)
                if arr.ndim == 2:
                    frames = [arr]
                elif arr.ndim == 3:
                    frames = [arr[i] for i in range(arr.shape[0])]
                else:
                    warnings.warn(f"Unsupported pixel array shape {arr.shape} in {path.name}; skipping.")
                    continue

                if patient_id_sanit not in per_patient_counts:
                    per_patient_counts[patient_id_sanit] = 0

                for fi, frame in enumerate(frames):
                    u8 = percentile_normalize(frame)
                    per_patient_counts[patient_id_sanit] += 1
                    idx = per_patient_counts[patient_id_sanit]

                    out_dir = out_root / patient_id_sanit
                    out_name = f"img_{idx:06d}.png" if len(frames) == 1 else f"img_{idx:06d}_f{fi:03d}.png"
                    out_path = out_dir / out_name
                    save_png(u8, out_path)

                    count_pngs += 1
                    height, width = int(u8.shape[0]), int(u8.shape[1])  # <-- renamed (fix 2)
                    writer.writerow([  # <-- use writer (fix 3)
                        patient_id_sanit, study_uid, series_uid, sop_uid,
                        fi if len(frames) > 1 else 0,
                        str(path), str(out_path), height, width
                    ])

                count_files += 1

            except Exception as e:
                errors += 1
                warnings.warn(f"Failed on {path}: {e}")

    print("\nDone.")
    print(f"  DICOM files processed: {count_files}")
    print(f"  PNGs written:          {count_pngs}")
    print(f"  Errors:                {errors}")
    print(f"Output root: {out_root.resolve()}")
    print(f"Manifest:    {index_csv.resolve()}")

if __name__ == "__main__":
    main()
