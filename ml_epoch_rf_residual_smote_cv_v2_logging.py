# -*- coding: utf-8 -*-
"""
Epoch-level RF + Age residual + SMOTE + CV
二分类任务: AD vs HC, MCI vs HC, SCD vs HC

V2 changes (2025-12-12):
1) Save a full training log to ./ML_results/logs/*.log (captures all stdout/stderr, incl. GridSearchCV verbose).
2) Save train/test evaluation metrics:
   Accuracy, Precision, Recall, F1, AUC, Specificity
   - Window-level (epoch-level)
   - Subject-level
   - Top-K features (window-level)
3) Additionally save a dedicated test-set metrics summary CSV to ./ML_results/test_metrics_summary.csv
Other behaviors remain the same.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import GridSearchCV


# ============================================================
# 日志：把所有 stdout/stderr 同时写入屏幕 + 文件（包含 sklearn verbose）
# ============================================================
class Tee:
    """A minimal 'tee' stream: write to multiple streams."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


# ============================================================
# 工具函数
# ============================================================
def compute_specificity(y_true, y_pred):
    """计算特异性 specificity = TN / (TN + FP)"""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp + 1e-12)


def safe_auc(y_true, y_score):
    """AUC 需要同时存在两类；若不满足则返回 NaN。"""
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def compute_metrics(y_true, y_pred, y_score=None):
    """
    计算常用二分类指标（默认正类=1）：
    Accuracy, Precision, Recall, F1, AUC, Specificity
    y_score 用于 AUC（建议传入预测概率[:,1]）
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(compute_specificity(y_true, y_pred)),
    }
    if y_score is None:
        metrics["auc"] = float("nan")
    else:
        metrics["auc"] = safe_auc(y_true, y_score)
    return metrics


def residualize_on_age(X_train, X_test, age_train, age_test):
    """
    对特征矩阵 X (n_samples × n_features) 做线性回归残差化：
    X ~ 1 + Age
    只在训练集估计回归系数，然后同样应用到测试集。
    """
    age_train = np.asarray(age_train).reshape(-1, 1)
    age_test = np.asarray(age_test).reshape(-1, 1)

    ones_train = np.ones_like(age_train)
    ones_test = np.ones_like(age_test)

    # 设计矩阵 C = [1, Age]
    C_train = np.concatenate([ones_train, age_train], axis=1)
    C_test = np.concatenate([ones_test, age_test], axis=1)

    # 最小二乘：β = (C^T C)^(-1) C^T X
    CtC_inv = np.linalg.inv(C_train.T @ C_train)
    beta = CtC_inv @ C_train.T @ X_train   # shape: (2, n_features)

    # 残差：X_resid = X - C β
    X_train_resid = X_train - C_train @ beta
    X_test_resid = X_test - C_test @ beta

    return X_train_resid, X_test_resid


def prepare_pairwise_dataset(epoch_df, demo_df, stats_df,
                             case_group, ctrl_group):
    """
    为某个二分类任务（例如 AD vs HC）准备 epoch-level 特征矩阵。
    步骤：
    1) 只保留 case + control 两组
    2) 和人口学表（Age）合并
    3) 从统计结果中找出该 pair 的显著 Band×Channel 特征
    4) 只保留这些显著特征，并 pivot 成一行一个 epoch
    """

    # -------- 1) 只保留 case + control 两组 --------
    df = epoch_df[epoch_df["Group"].isin([case_group, ctrl_group])].copy()

    # 合并人口学信息（确保有 Age）
    df = df.merge(demo_df, on=["Subject", "Group"], how="inner")

    # -------- 2) 选取显著特征 (Band×Channel) --------
    # 注意：Wilcoxon 里 Group1/Group2 顺序可能是 AD vs HC 或 HC vs AD，所以用 OR
    cond1 = (stats_df["Group1"] == case_group) & (stats_df["Group2"] == ctrl_group)
    cond2 = (stats_df["Group1"] == ctrl_group) & (stats_df["Group2"] == case_group)
    sig_feat = stats_df[(cond1 | cond2) & (stats_df["significant"] == True)]

    if sig_feat.empty:
        print(f"⚠️ {case_group} vs {ctrl_group} 没有显著通道/频段特征，跳过。")
        return None

    # 避免 SettingWithCopyWarning
    sig_feat = sig_feat.copy()
    sig_feat["FeatureName"] = sig_feat["Band"] + "_" + sig_feat["Channel"]
    keep_features = set(sig_feat["FeatureName"])

    # 在 epoch_df 中构造 FeatureName 列
    df["FeatureName"] = df["Band"] + "_" + df["Channel"]

    # 只保留显著特征对应的行
    df = df[df["FeatureName"].isin(keep_features)].copy()

    # -------- 3) pivot 成一行一个 epoch --------
    # epoch_df 中 PSD 值列名假定为 "Value"
    value_col = "Value"

    df_wide = df.pivot_table(
        index=["Subject", "Epoch", "Group", "Age"],   # 这里不再包含教育信息
        columns="FeatureName",
        values=value_col
    ).reset_index()

    # 检查是否两组都有
    groups_present = df_wide["Group"].unique().tolist()
    if not (case_group in groups_present and ctrl_group in groups_present):
        print(f"⚠️ {case_group} vs {ctrl_group} 在 pivot 后只剩下组 {groups_present}，跳过。")
        return None

    print(f"\n📊 {case_group} vs {ctrl_group} epoch-level 数据量：")
    print(df_wide.groupby("Group")["Subject"].nunique().rename("N_subjects"))
    print(df_wide.groupby("Group")["Epoch"].count().rename("N_epochs"))

    return df_wide


def run_single_task(df_wide, case_group, ctrl_group, random_state=42):
    """
    对某个二分类任务执行：
    - 按 Subject 做 80/20 分层划分
    - Age 残差化
    - 标准化 + SMOTE
    - 随机森林 + GridSearchCV（折数自适应）
    - Test 上评估（window-level & subject-level）
    - 基于特征重要性做一次 Top-K 特征的简化模型
    - 额外：保存 train/test 的 Accuracy/Precision/Recall/F1/AUC/Specificity
    """

    # -------- 按 Subject 做 80/20 划分 --------
    subjects = df_wide["Subject"].unique()
    sub_group = df_wide.groupby("Subject")["Group"].first()
    labels_sub = (sub_group == case_group).astype(int)  # 1 = case, 0 = control

    # 如果某一类被试本来就太少，这里直接提示并返回
    binc = np.bincount(labels_sub.values)
    if len(binc) < 2 or binc.min() < 2:
        print(f"\n⚠️ 任务 {case_group} vs {ctrl_group}：按被试统计，某一类被试数 < 2，无法做可靠 80/20 拆分，跳过。")
        return None

    train_sub, test_sub = train_test_split(
        subjects,
        test_size=0.2,
        stratify=labels_sub.values,
        random_state=random_state
    )

    train_df = df_wide[df_wide["Subject"].isin(train_sub)].copy()
    test_df = df_wide[df_wide["Subject"].isin(test_sub)].copy()

    # -------- 提取特征、标签、Age --------
    feature_cols = [c for c in df_wide.columns if c not in
                    ["Subject", "Epoch", "Group", "Age"]]

    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values

    y_train = (train_df["Group"] == case_group).astype(int).values
    y_test = (test_df["Group"] == case_group).astype(int).values

    age_train = train_df["Age"].values
    age_test = test_df["Age"].values

    # 再检查一次：epoch-level 训练集中是否包含两类
    binc_train = np.bincount(y_train)
    if len(binc_train) < 2 or binc_train.min() < 2:
        print(f"\n⚠️ 任务 {case_group} vs {ctrl_group}：训练集中某一类 epoch 数 < 2（{binc_train}），无法用 SMOTE/CV，跳过。")
        return None

    # -------- Age 残差化 --------
    X_train_resid, X_test_resid = residualize_on_age(
        X_train, X_test, age_train, age_test
    )

    # -------- 构建 RF + SMOTE + StandardScaler pipeline --------
    pipe = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=random_state)),
        ("rf", RandomForestClassifier(random_state=random_state))
    ])

    param_grid = {
        "rf__n_estimators": [100, 200, 500],
        "rf__max_depth": [None, 5, 10],
        "rf__min_samples_leaf": [1, 2, 4]
    }

    # CV 折数自适应：不能超过少数类样本数
    min_class_count = binc_train.min()
    n_splits = min(5, int(min_class_count))
    if n_splits < 2:
        print(f"\n⚠️ 任务 {case_group} vs {ctrl_group}：epoch-level 少数类样本过少，无法做 CV，跳过。")
        return None

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    print("\n==============================")
    print(f"🔍 训练任务: {case_group} vs {ctrl_group}")
    print(f"训练样本窗数: {X_train_resid.shape[0]}, 测试样本窗数: {X_test_resid.shape[0]}")
    print(f"训练集中类别分布 (0=Ctrl,1=Case): {binc_train}")
    print(f"特征数: {X_train_resid.shape[1]}")
    print(f"使用 CV 折数: {n_splits}")
    print("==============================")

    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    grid.fit(X_train_resid, y_train)

    print("最佳参数:", grid.best_params_)
    print("Train CV 最佳 AUC:", grid.best_score_)

    best_model = grid.best_estimator_

    # -------- Train-set（可选）评估：在训练集上计算一次（注意：偏乐观，仅作参考）--------
    y_pred_train = best_model.predict(X_train_resid)
    y_proba_train = best_model.predict_proba(X_train_resid)[:, 1]
    metrics_train_window = compute_metrics(y_train, y_pred_train, y_proba_train)

    # -------- Window-level 测试集评估 --------
    y_pred = best_model.predict(X_test_resid)
    y_proba = best_model.predict_proba(X_test_resid)[:, 1]

    metrics_test_window = compute_metrics(y_test, y_pred, y_proba)

    print("\n--- Window-level Classification Report ---")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"AUC: {metrics_test_window['auc']:.3f}")
    print(f"Specificity: {metrics_test_window['specificity']:.3f}")

    # -------- Subject-level：按被试平均概率 --------
    test_df = test_df.copy()
    test_df["y_true"] = y_test
    test_df["y_pred"] = y_pred
    test_df["y_proba"] = y_proba

    sub_prob = test_df.groupby("Subject")["y_proba"].mean()
    sub_true = test_df.groupby("Subject")["y_true"].first()

    sub_pred = (sub_prob >= 0.5).astype(int)

    metrics_test_subject = compute_metrics(sub_true.values, sub_pred.values, sub_prob.values)

    print("\n--- Subject-level Performance ---")
    print(classification_report(sub_true, sub_pred, digits=3))
    print(f"Subject-level AUC: {metrics_test_subject['auc']:.3f}")
    print(f"Subject-level Specificity: {metrics_test_subject['specificity']:.3f}")

    # -------- 基于特征重要性做 Top-K 特征筛选（RFE 的简化版本）--------
    rf = best_model.named_steps["rf"]
    importances = rf.feature_importances_
    feature_importance = pd.Series(importances, index=feature_cols)

    # 选前 K 个重要特征（例如 20 个或不超过一半）
    if len(feature_cols) > 1:
        K = min(20, len(feature_cols) // 2)
    else:
        K = 1
    top_features = feature_importance.sort_values(ascending=False).head(K).index.tolist()

    print(f"\n基于重要性 Top-{K} 特征：")
    print(top_features)

    # 用 top_features 重新训练一个简化模型（不再 GridSearch，只用最佳参数）
    idx_top = [feature_cols.index(f) for f in top_features]
    X_train_top = X_train_resid[:, idx_top]
    X_test_top = X_test_resid[:, idx_top]

    best_params = grid.best_params_
    rf_simple = RandomForestClassifier(
        n_estimators=best_params["rf__n_estimators"],
        max_depth=best_params["rf__max_depth"],
        min_samples_leaf=best_params["rf__min_samples_leaf"],
        random_state=rf.random_state
    )

    pipe_simple = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=rf.random_state)),
        ("rf", rf_simple)
    ])

    pipe_simple.fit(X_train_top, y_train)
    y_pred_top = pipe_simple.predict(X_test_top)
    y_proba_top = pipe_simple.predict_proba(X_test_top)[:, 1]

    metrics_test_window_top = compute_metrics(y_test, y_pred_top, y_proba_top)

    print("\n--- Window-level (Top-K features) ---")
    print(classification_report(y_test, y_pred_top, digits=3))
    print(f"AUC (Top-K): {metrics_test_window_top['auc']:.3f}")
    print(f"Specificity (Top-K): {metrics_test_window_top['specificity']:.3f}")

    # 额外：把测试集预测逐epoch保存（便于你后续复现/画ROC/排错）
    # （你如果不需要，也可以注释掉；不影响其他流程）
    per_epoch_pred = test_df[["Subject", "Epoch"]].copy()
    per_epoch_pred["y_true"] = y_test
    per_epoch_pred["y_pred"] = y_pred
    per_epoch_pred["y_proba"] = y_proba

    return {
        "best_params": grid.best_params_,
        "train_cv_best_auc": float(grid.best_score_),

        # train (reference only)
        "train_window": metrics_train_window,

        # test
        "test_window": metrics_test_window,
        "test_subject": metrics_test_subject,
        "test_window_top": metrics_test_window_top,

        "top_features": top_features,
        "n_features": int(X_train_resid.shape[1]),
        "n_train_windows": int(X_train_resid.shape[0]),
        "n_test_windows": int(X_test_resid.shape[0]),
        "per_epoch_pred_df": per_epoch_pred  # DataFrame, main program will save to CSV per task
    }


# ============================================================
# 主程序入口
# ============================================================
if __name__ == "__main__":
    # 输出目录
    out_dir = "./ML_results"
    os.makedirs(out_dir, exist_ok=True)

    # 日志文件（捕获全部 stdout/stderr）
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"ml_epoch_rf_residual_smote_{run_tag}.log")
    log_f = open(log_path, "w", encoding="utf-8", buffering=1)

    # tee stdout/stderr
    _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(sys.stdout, log_f)
    sys.stderr = Tee(sys.stderr, log_f)

    try:
        print("📝 Log file:", log_path)

        # 1) 载入 epoch-level PSD 特征
        epoch_path = "./epoch_level_psd_10s.csv"
        if not os.path.exists(epoch_path):
            raise FileNotFoundError(f"❌ 找不到 {epoch_path}，请确认路径。")
        epoch_df = pd.read_csv(epoch_path)

        # 2) 载入人口学信息（只用 Age 残差化）
        demo_path = "./demographics_only_AD_MCI_SCD_HC_with_edu_years.csv"
        if not os.path.exists(demo_path):
            raise FileNotFoundError(f"❌ 找不到 {demo_path}，请确认路径。")
        demo_df = pd.read_csv(demo_path)

        # 只保留 Subject / Group / Age
        if not all(col in demo_df.columns for col in ["Subject", "Group", "Age"]):
            raise ValueError(f"❌ 人口学文件缺少 Subject/Group/Age 列，当前列为：{demo_df.columns}")

        demo_df = demo_df[["Subject", "Group", "Age"]]

        # 3) 载入通道级显著性结果
        stats_path = "./PSD_results_10s/statistics_channel/channel_wilcoxon_fdr_log.csv"
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"❌ 找不到 {stats_path}，请确认路径。")
        stats_df = pd.read_csv(stats_path)

        # 必要列检查
        needed_cols = ["Band", "Channel", "Group1", "Group2", "significant"]
        if not all(c in stats_df.columns for c in needed_cols):
            raise ValueError(f"❌ 统计结果文件缺少必要列 {needed_cols}，当前列为：{stats_df.columns}")

        # 需要跑的二分类任务
        tasks = [
            ("AD", "HC"),
            ("MCI", "HC"),
            ("SCD", "HC"),
        ]

        all_results = {}
        test_metrics_rows = []

        for case_group, ctrl_group in tasks:
            df_pair = prepare_pairwise_dataset(epoch_df, demo_df, stats_df,
                                               case_group, ctrl_group)
            if df_pair is None or df_pair.empty:
                print(f"\n⚠️ 任务 {case_group} vs {ctrl_group} 无有效数据或无显著特征，跳过。")
                continue

            res = run_single_task(df_pair, case_group, ctrl_group)
            if res is None:
                print(f"⚠️ 任务 {case_group} vs {ctrl_group} 因样本不足或类别问题未完成。")
                continue

            # 保存逐epoch预测（测试集）
            pred_df = res.pop("per_epoch_pred_df", None)
            if pred_df is not None and isinstance(pred_df, pd.DataFrame):
                pred_out = os.path.join(out_dir, f"test_pred_epoch_{case_group}_vs_{ctrl_group}.csv")
                pred_df.to_csv(pred_out, index=False, encoding="utf-8-sig")
                print("✅ Saved test per-epoch predictions:", pred_out)

            all_results[f"{case_group}_vs_{ctrl_group}"] = res

            # 额外保存“测试集指标汇总表”（window/subject/window_top 三行）
            for level_key, level_name in [
                ("test_window", "window"),
                ("test_subject", "subject"),
                ("test_window_top", "window_top"),
            ]:
                m = res.get(level_key, {})
                test_metrics_rows.append({
                    "task": f"{case_group}_vs_{ctrl_group}",
                    "level": level_name,
                    "accuracy": m.get("accuracy", np.nan),
                    "precision": m.get("precision", np.nan),
                    "recall": m.get("recall", np.nan),
                    "f1": m.get("f1", np.nan),
                    "auc": m.get("auc", np.nan),
                    "specificity": m.get("specificity", np.nan),
                    "n_features": res.get("n_features", np.nan),
                    "n_train_windows": res.get("n_train_windows", np.nan),
                    "n_test_windows": res.get("n_test_windows", np.nan),
                })

        # 4) 保存汇总结果 JSON（更丰富：含 train/test 多指标）
        out_path = os.path.join(out_dir, "ML_results_epoch_rf_residual_smote.json")
        pd.Series(all_results).to_json(out_path, force_ascii=False)
        print("\n✅ 所有任务完成，结果已保存：", out_path)

        # 5) 另存一个“测试集评价指标”CSV（你要求的）
        if len(test_metrics_rows) > 0:
            df_test_metrics = pd.DataFrame(test_metrics_rows)
            test_metrics_path = os.path.join(out_dir, "test_metrics_summary.csv")
            df_test_metrics.to_csv(test_metrics_path, index=False, encoding="utf-8-sig")
            print("✅ 测试集评价指标汇总已保存：", test_metrics_path)
        else:
            print("⚠️ 没有任何任务完成，因此未生成 test_metrics_summary.csv")

        print("✅ Done.")

    finally:
        # restore stdout/stderr and close log
        sys.stdout = _orig_stdout
        sys.stderr = _orig_stderr
        try:
            log_f.close()
        except Exception:
            pass
