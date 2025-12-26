import os
import h5py
import numpy as np
import pandas as pd
import mne

# ---------------------------------------
# 参数
# ---------------------------------------
root_dir = "./Resting_H5_cleaned"
groups = ["AD", "MCI", "SCD", "HC"]
save_path = "./epoch_level_psd_10s.csv"

freq_bands = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45)
}

# 计算比值
def compute_ratios(band_dict):
    eps = 1e-12
    TAR = band_dict["theta"] / (band_dict["alpha"] + eps)
    TBR = band_dict["theta"] / (band_dict["beta"] + eps)
    GAR = band_dict["gamma"] / (band_dict["alpha"] + eps)
    return {"TAR": TAR, "TBR": TBR, "GAR": GAR}


# ---------------------------------------
# 主循环：切 10s 窗 -> PSD -> 相对 PSD
# ---------------------------------------
rows = []

for group in groups:
    group_dir = os.path.join(root_dir, group)

    for fname in os.listdir(group_dir):
        if not fname.endswith("_cleaned.h5"):
            continue

        path = os.path.join(group_dir, fname)
        subject = fname.replace("_cleaned.h5", "")

        # ---- 读取 h5 ----
        with h5py.File(path, "r") as f:
            data = np.array(f["data"])  # (19, T)
            ch_names = [c.decode() for c in f["ch_names"]]
            sfreq = float(f["sfreq"][()])

        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
        raw = mne.io.RawArray(data, info, verbose=False)

        # ---- 切 10s 窗，5s 重叠 ----
        epochs = mne.make_fixed_length_epochs(
            raw, duration=10.0, overlap=5.0, preload=True, verbose=False
        )

        # ---- 对每个窗做 PSD ----
        psd = epochs.compute_psd(
            method="welch",
            fmin=1, fmax=45,
            n_fft=int(10*sfreq),
            n_overlap=int(5*sfreq),
            window="hamming",
            verbose=False
        )
        freqs = psd.freqs
        psd_data = psd.get_data()  # (n_epoch, 19, n_freqs)

        for ep in range(psd_data.shape[0]):
            epoch_psd = psd_data[ep]
            band_rel = {}

            # ---- 计算相对 PSD ----
            band_abs = {}
            for band, (f1, f2) in freq_bands.items():
                mask = (freqs >= f1) & (freqs < f2)
                band_abs[band] = epoch_psd[:, mask].mean(axis=1)

            total = np.sum(np.vstack(list(band_abs.values())), axis=0) + 1e-12
            for b in freq_bands:
                band_rel[b] = band_abs[b] / total

            # ---- 加比值 ----
            ratios = compute_ratios(band_rel)

            # ---- 保存：一条记录 = 一个 epoch × 一个通道 × 一个指标 ----
            for ch_i, ch in enumerate(ch_names):

                # 5个PSD
                for b in freq_bands:
                    rows.append([subject, group, ep, ch, b, band_rel[b][ch_i]])

                # 3个比值
                for rb in ["TAR", "TBR", "GAR"]:
                    rows.append([subject, group, ep, ch, rb, ratios[rb][ch_i]])


df = pd.DataFrame(rows, columns=[
    "Subject", "Group", "Epoch", "Channel", "Band", "Value"
])
df.to_csv(save_path, index=False)
print("✅ 已保存:", save_path)
