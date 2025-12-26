import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ====================== 路径设置 ======================
base_dir = './PSD_results_10s'

psd_path      = os.path.join(base_dir, 'global_mean_psd_ratio.csv')
wilcoxon_path = os.path.join(base_dir, 'statistics_global', 'global_wilcoxon_fdr_log.csv')
save_fig      = os.path.join(base_dir, 'global_psd_group_diff_boxplot.png')

# ====================== 配置 ======================
bands = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'TAR', 'TBR', 'GAR']
band_labels = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma', 'TAR', 'TBR', 'GAR']
groups = ['AD', 'MCI', 'SCD', 'HC']

# 颜色可以按需改，这里和你原来保持一致
group_colors = ['#FAA09C', '#CEBAF0', '#FFCFD1', '#B6E2DC']

# ====================== 数据读取 ======================
psd_df = pd.read_csv(psd_path)
wilcoxon_df = pd.read_csv(wilcoxon_path)

psd_df['Band'] = pd.Categorical(psd_df['Band'], categories=bands, ordered=True)
psd_df['Group'] = pd.Categorical(psd_df['Group'], categories=groups, ordered=True)

# ====================== 星号函数（用 FDR 后的 p） ======================
def p_to_star(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'ns'

# ====================== 绘制箱线图 ======================
fig, axes = plt.subplots(1, len(bands), figsize=(24, 5), sharey=False)

for i, band in enumerate(bands):
    ax = axes[i]
    band_data = psd_df[psd_df['Band'] == band]

    # 如果这个频段没有数据就跳过
    if band_data.empty:
        ax.set_visible(False)
        continue

    # 绘制箱线图（每组一个 box）
    box = ax.boxplot(
        [band_data[band_data['Group'] == g]['Value'] for g in groups],
        labels=groups,
        patch_artist=True,
        widths=0.6,
        medianprops=dict(color='black', linewidth=1.5),
        showfliers=False  # 不显示离群点，图更干净
    )

    # 给每个 box 上色
    for patch, color in zip(box['boxes'], group_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # ------- 添加显著性连线和星号（使用 FDR 结果） -------
    sig_records = wilcoxon_df[
        (wilcoxon_df['Band'] == band) &
        (wilcoxon_df['significant'] == True)
    ]

    if not band_data['Value'].empty:
        y_max_all = band_data.groupby('Group')['Value'].max().max()
        y_min_all = band_data.groupby('Group')['Value'].min().min()
        # 防止范围太小导致线重叠
        value_range = max(y_max_all - y_min_all, 1e-6)
        step = value_range * 0.15
    else:
        y_max_all = 1.0
        step = 0.1

    for j, (_, row) in enumerate(sig_records.iterrows()):
        g1, g2 = row['Group1'], row['Group2']
        idx1, idx2 = groups.index(g1), groups.index(g2)
        if idx1 > idx2:
            idx1, idx2 = idx2, idx1

        line_y = y_max_all + step * (j + 1)

        # 用 FDR 校正后的 p_fdr 来决定星号
        p_for_star = row.get('p_fdr', row['p_raw'])
        star = p_to_star(p_for_star)

        # 画横线
        ax.plot([idx1 + 1, idx2 + 1], [line_y, line_y], lw=1.2, c='k')
        # 星号
        ax.text(
            (idx1 + 1 + idx2 + 1) / 2,
            line_y + step * 0.05,
            star,
            ha='center',
            va='bottom',
            fontsize=11,
            fontweight='bold'
        )

    # ------- 轴标签和标题 -------
    if band in ['TAR', 'TBR', 'GAR']:
        ax.set_ylabel(f'Global Ratio ({band})', fontsize=11)
    elif i == 0:
        ax.set_ylabel('Global Relative PSD', fontsize=11)

    ax.set_title(band_labels[i], fontsize=13, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.suptitle('Group Differences in Global PSD / Ratios', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.5)
plt.savefig(save_fig, dpi=300, bbox_inches='tight')
plt.show()

print(f"✅ 箱线图已保存至 {save_fig}")
