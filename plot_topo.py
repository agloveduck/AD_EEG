import os
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt

# ======================
# 路径与参数设置
# ======================
BASE_DIR   = './PSD_results_10s'

psd_path   = os.path.join(BASE_DIR, 'relative_psd_ratio_all_subjects.csv')
stats_path = os.path.join(BASE_DIR, 'statistics_channel', 'channel_wilcoxon_fdr_log.csv')
save_dir   = os.path.join(BASE_DIR, 'plots_topomap_all_comparisons')
os.makedirs(save_dir, exist_ok=True)

# EEG通道布局（标准10-20）
montage = mne.channels.make_standard_montage('standard_1020')

# 频段顺序，只画交集部分
bands_order = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'TAR', 'TBR', 'GAR']

# 所有组别
groups = ['AD', 'MCI', 'SCD', 'HC']

# 所有组间比较
comparisons = [
    ('AD', 'HC'),
    ('MCI', 'HC'),
    ('SCD', 'HC'),
    ('AD', 'MCI'),
    ('AD', 'SCD'),
    ('MCI', 'SCD')
]

# ======================
# 加载数据
# ======================
df_psd = pd.read_csv(psd_path)
df_stats = pd.read_csv(stats_path)

# 统一列名
if 'Value' in df_psd.columns:
    df_psd.rename(columns={'Value': 'PSD'}, inplace=True)

# 用交集确定要画的频段
available_bands = sorted(df_psd['Band'].unique())
bands = [b for b in bands_order if b in available_bands]

print("将绘制的频段：", bands)

# ======================
# 绘图函数
# ======================
def plot_topomap_for_band(band, df_psd, df_stats, save_dir):
    print(f'绘制频段: {band}')

    # 提取该频段 PSD 数据并计算组平均 (Group × Channel)
    df_band = df_psd[df_psd['Band'] == band]
    group_means = (
        df_band.groupby(['Group', 'Channel'])['PSD']
        .mean()
        .unstack('Channel')
    )

    # 取 montage 中和 PSD 一致的通道
    ch_names = [ch for ch in montage.ch_names if ch in group_means.columns]
    if not ch_names:
        print(f'⚠️ 频段 {band} 没有匹配通道，跳过')
        return

    pos = montage.get_positions()['ch_pos']
    ch_pos = np.array([pos[ch][:2] for ch in ch_names])

    # ======================
    # 图形布局
    # ======================
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f'Channel-level Topomaps: {band}', fontsize=16, y=0.95)

    # 颜色范围（避免被极端值控制）
    psd_min, psd_max = df_band['PSD'].quantile([0.05, 0.95])

    # ---------------------------
    # 上排：四组平均拓扑图
    # ---------------------------
    for i, group in enumerate(groups):
        ax = plt.subplot2grid((2, 6), (0, i + 1))

        if group in group_means.index:
            data = group_means.loc[group, ch_names].values
            im, _ = mne.viz.plot_topomap(
                data,
                ch_pos,
                axes=ax,
                show=False,
                cmap='RdBu_r',
                contours=0
            )
            im.set_clim(psd_min, psd_max)
            n = df_band[df_band['Group'] == group]['Subject'].nunique()
            ax.set_title(f'{group} (n={n})', fontsize=12)
        else:
            ax.set_visible(False)

    # 上排 colorbar
    cbar_ax = fig.add_axes([0.92, 0.63, 0.015, 0.28])
    if any(x in band.lower() for x in ['ratio', 'tar', 'tbr', 'gar']):
        label_text = 'Global log power ratio'
    else:
        label_text = 'Global relative PSD'
    plt.colorbar(im, cax=cbar_ax, label=label_text)

    # ---------------------------
    # 下排：六组差异拓扑图 (g1 - g2)
    # ---------------------------
    for j, (g1, g2) in enumerate(comparisons):
        ax = plt.subplot2grid((2, 6), (1, j))

        # 如果有缺失组就跳过
        if g1 not in group_means.index or g2 not in group_means.index:
            ax.axis('off')
            continue

        diff_vals = group_means.loc[g1, ch_names] - group_means.loc[g2, ch_names]

        cond1 = (df_stats['Group1'] == g1) & (df_stats['Group2'] == g2)
        cond2 = (df_stats['Group1'] == g2) & (df_stats['Group2'] == g1)

        sig_df = df_stats[
            (df_stats['Band'] == band) &
            (cond1 | cond2) &
            (df_stats['significant'] == True)
            ]
        sig_channels = sig_df['Channel'].tolist()

        im_diff, _ = mne.viz.plot_topomap(
            diff_vals.values,
            ch_pos,
            axes=ax,
            show=False,
            cmap='RdBu_r',
            contours=0
        )
        vmax = max(abs(diff_vals.min()), abs(diff_vals.max()))
        if vmax == 0:
            vmax = 1e-6
        im_diff.set_clim(-vmax, vmax)

        ax.set_title(f'{g1} - {g2}', fontsize=10)

        # 在显著通道上画黑圈
        for ch in sig_channels:
            if ch in ch_names:
                idx = ch_names.index(ch)
                x, y = ch_pos[idx]
                ax.plot(x, y, 'o', color='k', markersize=6, markeredgecolor='white')

        # 下方添加显著通道名（每5个换一行）
        if sig_channels:
            lines = [", ".join(sig_channels[i:i + 5]) for i in range(0, len(sig_channels), 5)]
            sig_text = "\n".join(lines)
        else:
            sig_text = "No sig."

        ax.text(0, -0.18, sig_text, ha='center', va='top', fontsize=9, wrap=True)

    # 下排 colorbar（差值）
    cbar_ax2 = fig.add_axes([0.92, 0.13, 0.015, 0.28])
    plt.colorbar(im_diff, cax=cbar_ax2, label='Difference (g1 - g2)')

    # 保存
    plt.subplots_adjust(top=0.90, hspace=0.5, wspace=0.3)
    save_path = os.path.join(save_dir, f'topomap_{band}_channel_10s.png')
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f'✅ 已保存: {save_path}')


# ======================
# 主循环
# ======================
if __name__ == '__main__':
    for band in bands:
        plot_topomap_for_band(band, df_psd, df_stats, save_dir)

    print("🎉 所有频段通道级地形图绘制完成！")
