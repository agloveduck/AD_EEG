#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute dwPLI-based functional connectivity (FC) features from the cleaned
resting-state EEG recordings (Resting_H5_cleaned).

Each recording is segmented into non-overlapping 10 s windows. For every
epoch we band-pass filter the signals, obtain their analytic representations
via the Hilbert transform, and then evaluate the debiased weighted phase lag
index (dwPLI) between every channel pair. The output CSV
(Subject, Group, Epoch, Band, Connection, Value) can be ingested directly
by the existing paper-style ML pipeline (after pivoting to wide format).
"""

import logging
import os
import tempfile
from typing import Dict, Iterable, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt


# ===================== User configuration =====================
DATA_DIR = "Resting_H5_cleaned"
OUTPUT_CSV = "epoch_level_fc_dwpli_10s.csv"

# EEG各频段范围；保留与PSD脚本一致的设定，方便后续对比
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

EPOCH_SEC = 10.0
# 巴特沃斯带通滤波器阶数（越高越陡峭但越容易失真），这里沿用4阶
BP_ORDER = 4.0

# Direct Numba/Matplotlib caches to writable folders (prevents runtime warnings).
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
# ===============================================================

_SOS_CACHE: Dict[Tuple[float, float, float], np.ndarray] = {}


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def list_group_files(data_dir: str) -> Iterable[Tuple[str, str]]:
    """
    遍历每个诊断分组目录，返回(组别, 文件路径)
    """
    for group in sorted(os.listdir(data_dir)):
        group_dir = os.path.join(data_dir, group)
        if not os.path.isdir(group_dir):
            continue
        for fname in sorted(os.listdir(group_dir)):
            if fname.lower().endswith(".h5"):
                yield group, os.path.join(group_dir, fname)


def segment_epochs(data: np.ndarray, sfreq: float, epoch_sec: float) -> np.ndarray:
    """
    将长段EEG切成固定时长（默认10s）的连续epoch，返回 shape=(n_epoch, n_ch, n_samples)
    """
    samples_per_epoch = int(round(epoch_sec * sfreq))
    if samples_per_epoch <= 0:
        raise ValueError("EPOCH_SEC must be positive.")

    total_samples = data.shape[1]
    usable = (total_samples // samples_per_epoch) * samples_per_epoch
    if usable < samples_per_epoch:
        return np.empty((0, data.shape[0], samples_per_epoch))

    trimmed = data[:, :usable]
    reshaped = trimmed.reshape(data.shape[0], -1, samples_per_epoch)
    return np.transpose(reshaped, (1, 0, 2))


def get_band_sos(sfreq: float, band: Tuple[float, float]) -> np.ndarray:
    """
    为指定采样率+频段构建带通滤波器（sos格式），并做缓存避免重复设计
    """
    key = (round(float(sfreq), 6), band[0], band[1])
    if key not in _SOS_CACHE:
        nyquist = sfreq / 2.0
        fmin, fmax = band
        if fmin <= 0 or fmax >= nyquist:
            raise ValueError(f"Invalid band {band} for sfreq={sfreq}.")
        _SOS_CACHE[key] = butter(BP_ORDER, [fmin, fmax], btype="band", fs=sfreq, output="sos")
    return _SOS_CACHE[key]


def build_connection_names(ch_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    构造所有通道对的上三角索引以及可读名字(如 Fp1-Fp2)
    """
    idx_i, idx_j, labels = [], [], []
    for i, name_i in enumerate(ch_names):
        for j in range(i + 1, len(ch_names)):
            idx_i.append(i)
            idx_j.append(j)
            labels.append(f"{name_i}-{ch_names[j]}")
    return np.array(idx_i), np.array(idx_j), labels


def compute_dwpli_values(epoch_data: np.ndarray, sfreq: float, band: Tuple[float, float],
                         idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
    """
    Compute dwPLI for all channel pairs in a single epoch and band.
    中文提示：先带通滤波 -> Hilbert解析信号 -> 按dwPLI公式计算所有通道对
    """
    sos = get_band_sos(sfreq, band)
    # Zero-phase filtering keeps phase relationships intact.
    filtered = sosfiltfilt(sos, epoch_data, axis=1)
    analytic = hilbert(filtered, axis=1)

    values = np.zeros(len(idx_i), dtype=float)
    for k, (i, j) in enumerate(zip(idx_i, idx_j)):
        im_csd = np.imag(analytic[i] * np.conjugate(analytic[j]))
        sum_im = np.sum(im_csd)
        sum_abs_im = np.sum(np.abs(im_csd))
        sum_sq_im = np.sum(im_csd ** 2)

        denom = (sum_abs_im ** 2) - sum_sq_im
        if denom <= 0:
            values[k] = 0.0
            continue

        num = (sum_im ** 2) - sum_sq_im
        val = num / denom
        if np.isnan(val) or np.isinf(val):
            val = 0.0
        values[k] = float(np.clip(val.real, 0.0, 1.0))
    return values


def load_h5(file_path: str) -> Tuple[np.ndarray, List[str], float]:
    with h5py.File(file_path, "r") as f:
        data = np.asarray(f["data"], dtype=np.float64)
        ch_names = [
            name.decode("utf-8") if isinstance(name, bytes) else str(name) for name in f["ch_names"][:]
        ]
        sfreq = float(f["sfreq"][()])
    return data, ch_names, sfreq


def derive_subject_id(file_path: str) -> str:
    base = os.path.splitext(os.path.basename(file_path))[0]
    if base.endswith("_cleaned"):
        base = base[:-8]
    return base


def main() -> None:
    setup_logging()

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"DATA_DIR not found: {DATA_DIR}")

    # records用于收集所有epoch/频段/通道对的dwPLI数值
    records = []
    total_epochs = 0

    logging.info(f"Scanning EEG files under {DATA_DIR} ...")

    for group, file_path in list_group_files(DATA_DIR):
        data, ch_names, sfreq = load_h5(file_path)
        if data.ndim != 2:
            logging.warning(f"Skip {file_path}: expected 2D array, got {data.shape}")
            continue
        if data.shape[0] < 2:
            logging.warning(f"Skip {file_path}: need >=2 channels for FC.")
            continue

        epochs = segment_epochs(data, sfreq, EPOCH_SEC)
        if epochs.size == 0:
            logging.warning(f"Skip {file_path}: recording shorter than one epoch.")
            continue

        idx_i, idx_j, conn_labels = build_connection_names(ch_names)
        subject_id = derive_subject_id(file_path)
        logging.info(f"{subject_id} ({group}): {len(epochs)} epochs, {len(conn_labels)} connections.")

        for epoch_idx, epoch in enumerate(epochs):
            total_epochs += 1
            for band_name, band_range in BANDS.items():
                try:
                    values = compute_dwpli_values(epoch, sfreq, band_range, idx_i, idx_j)
                except Exception as exc:
                    logging.error(f"dwPLI failed for {subject_id} epoch {epoch_idx} band {band_name}: {exc}")
                    continue
                for conn_label, value in zip(conn_labels, values):
                    records.append({
                        "Subject": subject_id,
                        "Group": group,
                        "Epoch": epoch_idx,
                        "Band": band_name,
                        "Connection": conn_label,
                        "Value": float(value),
                    })

    if not records:
        logging.warning("No FC values were computed. Check the input folders and parameters.")
        return

    df = pd.DataFrame.from_records(records)
    df.sort_values(["Subject", "Epoch", "Band", "Connection"], inplace=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    logging.info(
        f"\n✅ Saved {len(df)} FC entries "
        f"({df['Subject'].nunique()} subjects, {total_epochs} epochs) to {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
