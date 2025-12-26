# stats_psd_all_levels.py
import os
import itertools
import pandas as pd
import numpy as np
from statsmodels.formula.api import ols
import statsmodels.api as sm
from scipy.stats import ranksums   # Wilcoxon rank-sum
from statsmodels.stats.multitest import multipletests

# ====================== 配置区域 ======================
# 这里改成你“新 PSD 结果”的目录
BASE_DIR = './PSD_results_10s'

GLOBAL_PATH  = os.path.join(BASE_DIR, 'global_mean_psd_ratio.csv')
REGION_PATH  = os.path.join(BASE_DIR, 'region_mean_psd_ratio.csv')
CHANNEL_PATH = os.path.join(BASE_DIR, 'relative_psd_ratio_all_subjects.csv')

DEMOGRAPHICS_PATH = './demographics_only_AD_MCI_SCD_HC_with_edu_years.csv'
ALPHA = 0.05


# ====================== 工具函数 ======================
def merge_age(df: pd.DataFrame) -> pd.DataFrame:
    """把年龄信息合并进来"""
    demo = pd.read_csv(DEMOGRAPHICS_PATH)[['Subject', 'Age']]
    df = df.merge(demo, on='Subject', how='left')
    return df


# ====================== 1. 全局平均统计 ======================
def run_global_stats():
    print("\n=== 全局平均 (global_mean_psd_ratio) 统计开始 ===")
    df = pd.read_csv(GLOBAL_PATH)
    df = merge_age(df)

    # 去掉缺失值
    df = df.dropna(subset=['Value', 'Age'])

    bands = sorted(df['Band'].unique())
    groups = sorted(df['Group'].unique())

    ancova_rows = []
    pairwise_rows = []

    # --- ANCOVA + 记录需要做两两比较的 Band ---
    for band in bands:
        sub = df[df['Band'] == band]
        if sub['Group'].nunique() < 2:
            continue

        # ANCOVA: Value ~ Group + Age
        model = ols('Value ~ C(Group) + Age', data=sub).fit()
        table = sm.stats.anova_lm(model, typ=2)

        f_group = table.loc['C(Group)', 'F']
        p_group = table.loc['C(Group)', 'PR(>F)']
        f_age   = table.loc['Age', 'F']
        p_age   = table.loc['Age', 'PR(>F)']

        ancova_rows.append({
            'Band': band,
            'F_Group': f_group,
            'p_Group': p_group,
            'F_Age': f_age,
            'p_Age': p_age
        })

        # 只有在组效应显著时才做 Wilcoxon
        if p_group < ALPHA:
            for g1, g2 in itertools.combinations(groups, 2):
                v1 = sub[sub['Group'] == g1]['Value']
                v2 = sub[sub['Group'] == g2]['Value']
                if len(v1) == 0 or len(v2) == 0:
                    continue
                stat, p_raw = ranksums(v1, v2)
                pairwise_rows.append({
                    'Band': band,
                    'Group1': g1,
                    'Group2': g2,
                    'p_raw': p_raw
                })

    # 保存 ANCOVA 结果
    save_dir = os.path.join(BASE_DIR, 'statistics_global')
    os.makedirs(save_dir, exist_ok=True)

    ancova_df = pd.DataFrame(ancova_rows)
    ancova_path = os.path.join(save_dir, 'global_ancova_summary_log.csv')
    ancova_df.to_csv(ancova_path, index=False)
    print(f"✅ 全局 ANCOVA 结果已保存: {ancova_path}")

    # FDR 校正（在所有 pairwise 检验上统一做 FDR）
    if pairwise_rows:
        pvals = [r['p_raw'] for r in pairwise_rows]
        reject, p_fdr, _, _ = multipletests(pvals, alpha=ALPHA, method='fdr_bh')
        for i, r in enumerate(pairwise_rows):
            r['p_fdr'] = p_fdr[i]
            r['significant'] = reject[i]

        pairwise_df = pd.DataFrame(pairwise_rows)
        pairwise_path = os.path.join(save_dir, 'global_wilcoxon_fdr_log.csv')
        pairwise_df.to_csv(pairwise_path, index=False)
        print(f"✅ 全局 Wilcoxon+FDR 结果已保存: {pairwise_path}")
    else:
        print("⚠️ 全局层面无显著组效应，无需两两比较。")


# ====================== 2. 脑区平均统计 ======================
def run_region_stats():
    print("\n=== 脑区平均 (region_mean_psd_ratio) 统计开始 ===")
    df = pd.read_csv(REGION_PATH)
    df = merge_age(df)
    df = df.dropna(subset=['Value', 'Age'])

    bands   = sorted(df['Band'].unique())
    regions = sorted(df['Region'].unique())
    groups  = sorted(df['Group'].unique())

    ancova_rows = []
    pairwise_rows = []

    for band in bands:
        for region in regions:
            sub = df[(df['Band'] == band) & (df['Region'] == region)]
            if sub['Group'].nunique() < 2:
                continue

            model = ols('Value ~ C(Group) + Age', data=sub).fit()
            table = sm.stats.anova_lm(model, typ=2)

            f_group = table.loc['C(Group)', 'F']
            p_group = table.loc['C(Group)', 'PR(>F)']
            f_age   = table.loc['Age', 'F']
            p_age   = table.loc['Age', 'PR(>F)']

            ancova_rows.append({
                'Band': band,
                'Region': region,
                'F_Group': f_group,
                'p_Group': p_group,
                'F_Age': f_age,
                'p_Age': p_age
            })

            if p_group < ALPHA:
                for g1, g2 in itertools.combinations(groups, 2):
                    v1 = sub[sub['Group'] == g1]['Value']
                    v2 = sub[sub['Group'] == g2]['Value']
                    if len(v1) == 0 or len(v2) == 0:
                        continue
                    stat, p_raw = ranksums(v1, v2)
                    pairwise_rows.append({
                        'Band': band,
                        'Region': region,
                        'Group1': g1,
                        'Group2': g2,
                        'p_raw': p_raw
                    })

    save_dir = os.path.join(BASE_DIR, 'statistics_region')
    os.makedirs(save_dir, exist_ok=True)

    ancova_df = pd.DataFrame(ancova_rows)
    ancova_path = os.path.join(save_dir, 'region_ancova_summary_log.csv')
    ancova_df.to_csv(ancova_path, index=False)
    print(f"✅ 脑区 ANCOVA 结果已保存: {ancova_path}")

    if pairwise_rows:
        pvals = [r['p_raw'] for r in pairwise_rows]
        reject, p_fdr, _, _ = multipletests(pvals, alpha=ALPHA, method='fdr_bh')
        for i, r in enumerate(pairwise_rows):
            r['p_fdr'] = p_fdr[i]
            r['significant'] = reject[i]

        pairwise_df = pd.DataFrame(pairwise_rows)
        pairwise_path = os.path.join(save_dir, 'region_wilcoxon_fdr_log.csv')
        pairwise_df.to_csv(pairwise_path, index=False)
        print(f"✅ 脑区 Wilcoxon+FDR 结果已保存: {pairwise_path}")
    else:
        print("⚠️ 脑区层面无显著组效应，无需两两比较。")


# ====================== 3. 通道级统计 ======================
def run_channel_stats():
    print("\n=== 通道级 (relative_psd_all_subjects) 统计开始 ===")
    df = pd.read_csv(CHANNEL_PATH)
    df = merge_age(df)
    df = df.dropna(subset=['Value', 'Age'])

    bands    = sorted(df['Band'].unique())
    channels = sorted(df['Channel'].unique())
    groups   = sorted(df['Group'].unique())

    ancova_rows = []
    wilcoxon_rows = []

    for band in bands:
        for ch in channels:
            sub = df[(df['Band'] == band) & (df['Channel'] == ch)]
            if sub['Group'].nunique() < 2:
                continue

            # ANCOVA
            model = ols('Value ~ C(Group) + Age', data=sub).fit()
            table = sm.stats.anova_lm(model, typ=2)

            f_group = table.loc['C(Group)', 'F']
            p_group = table.loc['C(Group)', 'PR(>F)']
            f_age   = table.loc['Age', 'F']
            p_age   = table.loc['Age', 'PR(>F)']

            ancova_rows.append({
                'Band': band,
                'Channel': ch,
                'F_Group': f_group,
                'p_Group': p_group,
                'F_Age': f_age,
                'p_Age': p_age
            })

            # 若该通道-频段的组效应显著，则做组间两两比较 + FDR（在该通道-频段内）
            if p_group < ALPHA:
                pairs = []
                for g1, g2 in itertools.combinations(groups, 2):
                    v1 = sub[sub['Group'] == g1]['Value']
                    v2 = sub[sub['Group'] == g2]['Value']
                    if len(v1) == 0 or len(v2) == 0:
                        continue
                    stat, p_raw = ranksums(v1, v2)
                    pairs.append({
                        'Band': band,
                        'Channel': ch,
                        'Group1': g1,
                        'Group2': g2,
                        'p_raw': p_raw
                    })

                if pairs:
                    pvals = [x['p_raw'] for x in pairs]
                    reject, p_fdr, _, _ = multipletests(pvals, alpha=ALPHA, method='fdr_bh')
                    for k, x in enumerate(pairs):
                        x['p_fdr'] = p_fdr[k]
                        x['significant'] = reject[k]
                        wilcoxon_rows.append(x)

    save_dir = os.path.join(BASE_DIR, 'statistics_channel')
    os.makedirs(save_dir, exist_ok=True)

    ancova_df = pd.DataFrame(ancova_rows)
    ancova_path = os.path.join(save_dir, 'channel_ancova_summary_log.csv')
    ancova_df.to_csv(ancova_path, index=False)
    print(f"✅ 通道级 ANCOVA 结果已保存: {ancova_path}")

    wilcoxon_df = pd.DataFrame(wilcoxon_rows)
    wilcoxon_path = os.path.join(save_dir, 'channel_wilcoxon_fdr_log.csv')
    wilcoxon_df.to_csv(wilcoxon_path, index=False)
    print(f"✅ 通道级 Wilcoxon+FDR 结果已保存: {wilcoxon_path}")


# ====================== 主函数 ======================
if __name__ == '__main__':
    run_global_stats()
    run_region_stats()
    run_channel_stats()
    print("\n🎉 所有层面的统计分析完成！")
