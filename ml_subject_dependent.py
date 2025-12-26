# -*- coding: utf-8 -*-
"""
Epoch-level RF + Age residual + SMOTE + CV
对照实验：Subject-dependent / epoch-mixed split（同一被试epoch可进train/test）
二分类任务: AD vs HC, MCI vs HC, SCD vs HC

保持原流程不变，只修改 train/test 拆分方式，并确保保存：
accuracy, precision, recall, f1, auc, specificity
"""

import os
import sys
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import GridSearchCV


# ============================================================
# 工具函数
# ============================================================
def compute_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp + 1e-12)


def compute_metrics(y_true, y_pred, y_proba):
    """返回 Accuracy/Precision/Recall/F1/AUC/Specificity（binary，正类=1）"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except Exception:
        auc = float("nan")
    spec = compute_specificity(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auc": float(auc),
        "specificity": float(spec),
    }


def residualize_on_age(X_train, X_test, age_train, age_test):
    age_train = np.asarray(age_train).reshape(-1, 1)
    age_test = np.asarray(age_test).reshape(-1, 1)

    ones_train = np.ones_like(age_train)
    ones_test = np.ones_like(age_test)

    C_train = np.concatenate([ones_train, age_train], axis=1)  # [1, Age]
    C_test = np.concatenate([ones_test, age_test], axis=1)

    CtC_inv = np.linalg.inv(C_train.T @ C_train)
    beta = CtC_inv @ C_train.T @ X_train  # (2, n_features)

    X_train_resid = X_train - C_train @ beta
    X_test_resid = X_test - C_test @ beta
    return X_train_resid, X_test_resid


def prepare_pairwise_dataset(epoch_df, demo_df, stats_df, case_group, ctrl_group):
    df = epoch_df[epoch_df["Group"].isin([case_group, ctrl_group])].copy()
    df = df.merge(demo_df, on=["Subject", "Group"], how="inner")

    cond1 = (stats_df["Group1"] == case_group) & (stats_df["Group2"] == ctrl_group)
    cond2 = (stats_df["Group1"] == ctrl_group) & (stats_df["Group2"] == case_group)
    sig_feat = stats_df[(cond1 | cond2) & (stats_df["significant"] == True)]

    if sig_feat.empty:
        logging.warning(f"{case_group} vs {ctrl_group} 没有显著特征，跳过。")
        return None

    sig_feat = sig_feat.copy()
    sig_feat["FeatureName"] = sig_feat["Band"] + "_" + sig_feat["Channel"]
    keep_features = set(sig_feat["FeatureName"])

    df["FeatureName"] = df["Band"] + "_" + df["Channel"]
    df = df[df["FeatureName"].isin(keep_features)].copy()

    df_wide = df.pivot_table(
        index=["Subject", "Epoch", "Group", "Age"],
        columns="FeatureName",
        values="Value"
    ).reset_index()

    groups_present = df_wide["Group"].unique().tolist()
    if not (case_group in groups_present and ctrl_group in groups_present):
        logging.warning(f"{case_group} vs {ctrl_group} pivot后只剩 {groups_present}，跳过。")
        return None

    logging.info(f"\n📊 {case_group} vs {ctrl_group} epoch-level 数据量：")
    logging.info(df_wide.groupby("Group")["Subject"].nunique().rename("N_subjects").to_string())
    logging.info(df_wide.groupby("Group")["Epoch"].count().rename("N_epochs").to_string())

    return df_wide


def run_single_task_epoch_mixed(df_wide, case_group, ctrl_group,
                               random_state=42, out_dir="./ML_results"):

    feature_cols = [c for c in df_wide.columns if c not in ["Subject", "Epoch", "Group", "Age"]]

    # epoch-level 标签
    y_all = (df_wide["Group"] == case_group).astype(int).values

    # epoch-mixed 80/20
    train_idx, test_idx = train_test_split(
        np.arange(len(df_wide)),
        test_size=0.2,
        stratify=y_all,
        random_state=random_state
    )

    train_df = df_wide.iloc[train_idx].copy()
    test_df = df_wide.iloc[test_idx].copy()

    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values
    y_train = (train_df["Group"] == case_group).astype(int).values
    y_test = (test_df["Group"] == case_group).astype(int).values
    age_train = train_df["Age"].values
    age_test = test_df["Age"].values

    binc_train = np.bincount(y_train)
    if len(binc_train) < 2 or binc_train.min() < 2:
        logging.warning(f"{case_group} vs {ctrl_group}：训练集某类epoch太少 {binc_train}，跳过。")
        return None

    # Age residual
    X_train_resid, X_test_resid = residualize_on_age(X_train, X_test, age_train, age_test)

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

    min_class_count = binc_train.min()
    n_splits = min(5, int(min_class_count))
    if n_splits < 2:
        logging.warning(f"{case_group} vs {ctrl_group}：少数类epoch太少，无法CV，跳过。")
        return None

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    logging.info("\n==============================")
    logging.info(f"🔍 训练任务: {case_group} vs {ctrl_group} (EPOCH-MIXED split)")
    logging.info(f"训练样本窗数: {X_train_resid.shape[0]}, 测试样本窗数: {X_test_resid.shape[0]}")
    logging.info(f"训练集中类别分布 (0=Ctrl,1=Case): {binc_train}")
    logging.info(f"特征数: {X_train_resid.shape[1]}")
    logging.info(f"使用 CV 折数: {n_splits}")
    logging.info("==============================")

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

    best_model = grid.best_estimator_
    logging.info(f"最佳参数: {grid.best_params_}")
    logging.info(f"Train CV 最佳 AUC: {grid.best_score_}")

    # -------- Test：Window-level（epoch-level）--------
    y_pred = best_model.predict(X_test_resid)
    y_proba = best_model.predict_proba(X_test_resid)[:, 1]

    logging.info("\n--- Window-level (epoch-mixed) Classification Report ---")
    logging.info("\n" + classification_report(y_test, y_pred, digits=3))

    test_window_metrics = compute_metrics(y_test, y_pred, y_proba)
    logging.info(f"Test Window Metrics: {test_window_metrics}")

    # -------- Subject-level：按被试平均概率 --------
    test_df = test_df.copy()
    test_df["y_true"] = y_test
    test_df["y_pred"] = y_pred
    test_df["y_proba"] = y_proba

    sub_prob = test_df.groupby("Subject")["y_proba"].mean()
    sub_true = test_df.groupby("Subject")["y_true"].first()
    sub_pred = (sub_prob >= 0.5).astype(int)

    test_subject_metrics = compute_metrics(sub_true.values, sub_pred.values, sub_prob.values)
    logging.info("\n--- Subject-level (epoch-mixed test) ---")
    logging.info("\n" + classification_report(sub_true, sub_pred, digits=3))
    logging.info(f"Test Subject Metrics: {test_subject_metrics}")

    # 保存逐-epoch预测（便于复现/画ROC/排查）
    os.makedirs(out_dir, exist_ok=True)
    pred_path = os.path.join(out_dir, f"test_pred_epoch_mixed_{case_group}_vs_{ctrl_group}.csv")
    test_df.to_csv(pred_path, index=False)

    return {
        "split_mode": "epoch_mixed",
        "best_params": grid.best_params_,
        "train_cv_best_auc": float(grid.best_score_),

        # ✅ 确保完整保存 6 项指标
        "test_window": test_window_metrics,
        "test_subject": test_subject_metrics,

        "n_features": int(len(feature_cols)),
        "n_train_windows": int(X_train_resid.shape[0]),
        "n_test_windows": int(X_test_resid.shape[0]),
        "test_pred_epoch_path": pred_path,
    }


def setup_logging(out_dir="./ML_results"):
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"ml_epoch_rf_residual_smote_epoch_mixed_{ts}.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    return log_path


def flatten_test_metrics(all_results):
    """把 JSON 里的 test_window / test_subject 拉平成表格，写CSV用"""
    rows = []
    for task, res in all_results.items():
        nfeat = res.get("n_features")
        ntr = res.get("n_train_windows")
        nte = res.get("n_test_windows")

        for level in ["test_window", "test_subject"]:
            m = res.get(level, {})
            rows.append({
                "task": task,
                "level": level.replace("test_", ""),
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "auc": m.get("auc"),
                "specificity": m.get("specificity"),
                "n_features": nfeat,
                "n_train_windows": ntr,
                "n_test_windows": nte
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_dir = "./ML_results_dependent"
    log_path = setup_logging(out_dir)
    logging.info(f"Log saved to: {log_path}")

    epoch_path = "./epoch_level_psd_10s.csv"
    demo_path = "./demographics_only_AD_MCI_SCD_HC_with_edu_years.csv"
    stats_path = "./PSD_results_10s/statistics_channel/channel_wilcoxon_fdr_log.csv"

    epoch_df = pd.read_csv(epoch_path)
    demo_df = pd.read_csv(demo_path)[["Subject", "Group", "Age"]]
    stats_df = pd.read_csv(stats_path)

    tasks = [("AD", "HC"), ("MCI", "HC"), ("SCD", "HC")]
    all_results = {}

    for case_group, ctrl_group in tasks:
        df_pair = prepare_pairwise_dataset(epoch_df, demo_df, stats_df, case_group, ctrl_group)
        if df_pair is None or df_pair.empty:
            continue
        res = run_single_task_epoch_mixed(df_pair, case_group, ctrl_group, out_dir=out_dir)
        if res is not None:
            all_results[f"{case_group}_vs_{ctrl_group}"] = res

    out_json = os.path.join(out_dir, "ML_results_epoch_rf_residual_smote_epoch_mixed.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logging.info(f"\n✅ epoch-mixed 结果已保存：{out_json}")

    # ✅ 另存测试集指标汇总 CSV
    df_sum = flatten_test_metrics(all_results)
    out_csv = os.path.join(out_dir, "test_metrics_summary_epoch_mixed.csv")
    df_sum.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logging.info(f"✅ 测试集指标汇总已保存：{out_csv}")
