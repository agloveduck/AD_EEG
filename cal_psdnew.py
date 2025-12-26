import os
import h5py
import numpy as np
import mne
import pandas as pd

# === 基本参数设置 ===
root_dir = './Resting_H5_cleaned'
groups = ['AD', 'MCI', 'SCD', 'HC']
sfreq_expected = 500.0

# 频段设置
freq_bands = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}

# 比值（频段比）名称，仅作为标签使用
ratio_names = ['TAR', 'TBR', 'GAR']

# 脑区划分（按19 通道）
region_map = {
    'Fp1': 'Frontal', 'Fp2': 'Frontal',
    'F3': 'Frontal', 'F4': 'Frontal',
    'F7': 'Frontal', 'F8': 'Frontal',
    'Fz': 'Frontal',
    'C3': 'Central', 'C4': 'Central', 'Cz': 'Central',
    'P3': 'Parietal', 'P4': 'Parietal', 'Pz': 'Parietal',
    'O1': 'Occipital', 'O2': 'Occipital',
    'T3': 'Temporal', 'T4': 'Temporal', 'T5': 'Temporal', 'T6': 'Temporal',
}

# 结果保存路径
save_dir = './PSD_results_10s'
os.makedirs(save_dir, exist_ok=True)


# === 工具函数 ===

def load_h5_to_raw(h5_path):
    """从 .h5 读取数据并转换为 MNE RawArray"""
    with h5py.File(h5_path, 'r') as f:
        data = np.array(f['data'])          # shape: (n_channels, n_times)
        ch_names = [c.decode('utf-8') for c in f['ch_names']]
        sfreq = float(f['sfreq'][()])

    if sfreq != sfreq_expected:
        print(f"⚠ 采样率与预期不符：{sfreq} != {sfreq_expected} Hz, 仍继续处理...")

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


def compute_relative_psd(raw, win_sec=10.0):
    """
    使用 Welch 计算 1–45 Hz 的相对 PSD：
    - 窗长 win_sec（默认 10 s）
    - 50% 重叠
    - Hamming 窗
    - n_fft = win_length
    返回：dict[band_name] -> array(shape: n_channels)
    """
    sfreq = raw.info['sfreq']
    win_length = int(win_sec * sfreq)   # 10s 窗长度
    n_fft = win_length
    n_overlap = win_length // 2         # 50% 重叠

    psd = raw.compute_psd(
        method='welch',
        fmin=1, fmax=45,
        n_fft=n_fft,
        n_overlap=n_overlap,
        window='hamming',
        verbose=False
    )
    freqs = psd.freqs
    psd_data = psd.get_data()  # shape: (n_channels, n_freqs)

    band_powers = {}
    for band_name, (fmin, fmax) in freq_bands.items():
        freq_mask = (freqs >= fmin) & (freqs < fmax)
        band_powers[band_name] = np.mean(psd_data[:, freq_mask], axis=1)

    # 计算相对功率（除以五个频段之和）
    total_power = np.sum(np.array(list(band_powers.values())), axis=0)  # shape: (n_channels,)
    # 防止除零
    total_power[total_power == 0] = 1e-12

    relative_power = {b: p / total_power for b, p in band_powers.items()}
    return relative_power


def compute_psd_ratios(relative_power):
    """
    根据相对 PSD 计算：
    - TAR = theta / (alpha + eps)
    - TBR = theta / (beta  + eps)
    - GAR = gamma / (alpha + eps)
    """
    theta = relative_power['theta']
    alpha = relative_power['alpha']
    beta = relative_power['beta']
    gamma = relative_power['gamma']

    eps = 1e-12
    TAR = theta / (alpha + eps)
    TBR = theta / (beta + eps)
    GAR = gamma / (alpha + eps)

    return {
        'TAR': TAR,
        'TBR': TBR,
        'GAR': GAR,
    }


# === 主循环：逐被试计算相对 PSD + 比值 ===

results = []

for group in groups:
    group_path = os.path.join(root_dir, group)
    if not os.path.exists(group_path):
        print(f"⚠ 跳过不存在的组别：{group_path}")
        continue

    for fname in os.listdir(group_path):
        if not fname.endswith('_cleaned.h5'):
            continue

        h5_path = os.path.join(group_path, fname)
        subject_id = fname.replace('_cleaned.h5', '')
        print(f"▶ 处理: Group={group}, Subject={subject_id}")

        raw = load_h5_to_raw(h5_path)
        ch_names = raw.ch_names

        # 1) 计算 5 频段相对 PSD（10s Welch）
        rel_psd = compute_relative_psd(raw, win_sec=10.0)

        # 2) 计算 TAR/TBR/GAR
        ratios = compute_psd_ratios(rel_psd)

        # 3) 将通道 × 频段 × 比值展开成长表格
        for ch_idx, ch in enumerate(ch_names):

            # 5 个频段
            for band_name, vals in rel_psd.items():
                value = float(vals[ch_idx])
                results.append({
                    'Subject': subject_id,
                    'Group': group,
                    'Channel': ch,
                    'Band': band_name,
                    'Type': 'PSD',      # 区分是原始频段
                    'Value': value
                })

            # 3 个比值（作为“伪频段”存储）
            for ratio_name, vals in ratios.items():
                value = float(vals[ch_idx])
                results.append({
                    'Subject': subject_id,
                    'Group': group,
                    'Channel': ch,
                    'Band': ratio_name,  # 这里 Band 列直接写 TAR/TBR/GAR
                    'Type': 'Ratio',
                    'Value': value
                })

# 汇总为 DataFrame
df = pd.DataFrame(results)

# 保存通道级所有数据
all_path = os.path.join(save_dir, 'relative_psd_ratio_all_subjects.csv')
df.to_csv(all_path, index=False, encoding='utf-8-sig')
print(f"✅ 通道级相对 PSD + 比值保存至: {all_path}")


# === 脑区平均（含比值） ===

# 加上 Region 信息
df_region = df.copy()
df_region['Region'] = df_region['Channel'].map(region_map)

# 丢掉没有定义 Region 的通道（理论上不会有）
df_region = df_region.dropna(subset=['Region'])

# 按 Subject, Group, Region, Band 取平均
region_avg = (
    df_region
    .groupby(['Subject', 'Group', 'Region', 'Band'])['Value']
    .mean()
    .reset_index()
)

region_path = os.path.join(save_dir, 'region_mean_psd_ratio.csv')
region_avg.to_csv(region_path, index=False, encoding='utf-8-sig')
print(f"✅ 脑区平均（含比值）保存至: {region_path}")


# === 全通道平均（含比值） ===

global_avg = (
    df.groupby(['Subject', 'Group', 'Band'])['Value']
    .mean()
    .reset_index()
)

global_path = os.path.join(save_dir, 'global_mean_psd_ratio.csv')
global_avg.to_csv(global_path, index=False, encoding='utf-8-sig')
print(f"✅ 全局平均（含比值）保存至: {global_path}")
