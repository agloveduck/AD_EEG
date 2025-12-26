# -*- coding: utf-8 -*-
"""
Paper-style pipeline BUT subject-independent split:
- Subject-wise stratified 80/20 split (NO epoch leakage)
- Feature selection on TRAIN only via one-way ANOVA controlling Age (education ignored)
- Residualize on Age (train-fit -> apply test), scale, SMOTE, RF + GridSearchCV
- Evaluate window-level + subject-level

Outputs:
- ./ML_results_paper_style_subj_indep/ML_results_paper_style_subj_indep.json
- ./ML_results_paper_style_subj_indep/test_metrics_summary_paper_style_subj_indep.csv
- ./ML_results_paper_style_subj_indep/anova_features_<task>.csv
- ./ML_results_paper_style_subj_indep/test_pred_epoch_paper_style_subj_indep_<task>.csv
- logs/
"""

import os
import sys
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# ================= Metrics =================
def compute_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float(tn / (tn + fp + 1e-12))


def compute_metrics(y_true, y_pred, y_proba):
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


# ================= Age residualization =================
def residualize_on_age(X_train, X_test, age_train, age_test):
    age_train = np.asarray(age_train).reshape(-1, 1)
    age_test = np.asarray(age_test).reshape(-1, 1)

    ones_train = np.ones_like(age_train)
    ones_test = np.ones_like(age_test)

    C_train = np.concatenate([ones_train, age_train], axis=1)  # [1, Age]
    C_test = np.concatenate([ones_test, age_test], axis=1)

    beta = np.linalg.inv(C_train.T @ C_train) @ (C_train.T @ X_train)

    X_train_resid = X_train - C_train @ beta
    X_test_resid = X_test - C_test @ beta
    return X_train_resid, X_test_resid


# ================= Train-only ANOVA feature selection (control Age) =================
def select_features_anova_train_control_age(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    y_train: np.ndarray,
    age_train: np.ndarray,
    p_thresh: float = 0.05,
    min_keep: int = 5,
    use_fdr: bool = False
):
    y = np.asarray(y_train).astype(int)
    age = np.asarray(age_train).reshape(-1, 1)
    ones = np.ones_like(age)
    C = np.hstack([ones, age])  # [1, Age]

    idx0 = (y == 0)
    idx1 = (y == 1)

    pvals = np.zeros(len(feature_cols), dtype=float)

    for i, col in enumerate(feature_cols):
        x = train_df[col].values.astype(float)

        beta = np.linalg.lstsq(C, x, rcond=None)[0]
        x_resid = x - C @ beta

        try:
            _, p = stats.f_oneway(x_resid[idx0], x_resid[idx1])
        except Exception:
            p = 1.0
        pvals[i] = p

    if use_fdr:
        order = np.argsort(pvals)
        ranked = pvals[order]
        m = len(ranked)
        bh = ranked * m / (np.arange(1, m + 1))
        bh = np.minimum.accumulate(bh[::-1])[::-1]
        pvals_adj = np.empty_like(pvals)
        pvals_adj[order] = np.minimum(bh, 1.0)
        p_use = pvals_adj
    else:
        p_use = pvals

    sel_mask = p_use < p_thresh

    if sel_mask.sum() < min_keep:
        keep_idx = np.argsort(p_use)[:min_keep]
        sel_mask = np.zeros_like(sel_mask, dtype=bool)
        sel_mask[keep_idx] = True

    selected_cols = [feature_cols[i] for i in np.where(sel_mask)[0]]

    df_feat = pd.DataFrame({
        "feature": feature_cols,
        "p_value": p_use,
        "selected": sel_mask
    }).sort_values("p_value", ascending=True).reset_index(drop=True)

    return selected_cols, df_feat


# ================= Build wide df for a pair =================
def prepare_pairwise_dataset(epoch_df, demo_df, case_group, ctrl_group):
    df = epoch_df[epoch_df["Group"].isin([case_group, ctrl_group])].copy()
    df = df.merge(demo_df, on=["Subject", "Group"], how="inner")

    df["FeatureName"] = df["Band"].astype(str) + "_" + df["Channel"].astype(str)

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


# ================= Subject-independent paper-style run =================
def run_single_task_paper_style_subject_independent(
    df_wide,
    case_group,
    ctrl_group,
    random_state=42,
    out_dir="./ML_results_paper_style_subj_indep",
    anova_p_thresh=0.05,
    anova_min_keep=5,
    anova_use_fdr=False
):
    all_feature_cols = [c for c in df_wide.columns if c not in ["Subject", "Epoch", "Group", "Age"]]

    # ---------- subject-wise split ----------
    sub_df = df_wide.groupby("Subject").agg(
        Group=("Group", "first")
    ).reset_index()
    sub_df["y"] = (sub_df["Group"] == case_group).astype(int)

    train_sub, test_sub = train_test_split(
        sub_df,
        test_size=0.2,
        stratify=sub_df["y"].values,
        random_state=random_state
    )

    train_subjects = set(train_sub["Subject"].tolist())
    test_subjects = set(test_sub["Subject"].tolist())

    train_df = df_wide[df_wide["Subject"].isin(train_subjects)].copy()
    test_df = df_wide[df_wide["Subject"].isin(test_subjects)].copy()

    y_train = (train_df["Group"] == case_group).astype(int).values
    y_test = (test_df["Group"] == case_group).astype(int).values
    age_train = train_df["Age"].values
    age_test = test_df["Age"].values

    binc_train = np.bincount(y_train)
    if len(binc_train) < 2 or binc_train.min() < 2:
        logging.warning(f"{case_group} vs {ctrl_group}：训练集某类epoch太少 {binc_train}，跳过。")
        return None

    # ---------- train-only ANOVA feature selection ----------
    selected_cols, df_anova = select_features_anova_train_control_age(
        train_df=train_df,
        feature_cols=all_feature_cols,
        y_train=y_train,
        age_train=age_train,
        p_thresh=anova_p_thresh,
        min_keep=anova_min_keep,
        use_fdr=anova_use_fdr
    )

    os.makedirs(out_dir, exist_ok=True)
    feat_csv = os.path.join(out_dir, f"anova_features_{case_group}_vs_{ctrl_group}.csv")
    df_anova.to_csv(feat_csv, index=False, encoding="utf-8-sig")

    X_train = train_df[selected_cols].values
    X_test = test_df[selected_cols].values

    # ---------- residualize on age ----------
    X_train_resid, X_test_resid = residualize_on_age(X_train, X_test, age_train, age_test)

    # ---------- model ----------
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
    logging.info(f"🔍 训练任务: {case_group} vs {ctrl_group} (PAPER-STYLE + SUBJECT-INDEPENDENT split)")
    logging.info(f"训练被试数: {len(train_subjects)}, 测试被试数: {len(test_subjects)}")
    logging.info(f"训练样本窗数: {X_train_resid.shape[0]}, 测试样本窗数: {X_test_resid.shape[0]}")
    logging.info(f"训练集中类别分布 (0=Ctrl,1=Case): {binc_train}")
    logging.info(f"特征数(ANOVA后): {X_train_resid.shape[1]}")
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

    # ---------- test window-level ----------
    y_pred = best_model.predict(X_test_resid)
    y_proba = best_model.predict_proba(X_test_resid)[:, 1]

    test_window_metrics = compute_metrics(y_test, y_pred, y_proba)
    logging.info("\n--- Window-level (subject-independent) ---")
    logging.info("\n" + classification_report(y_test, y_pred, digits=3))
    logging.info(f"Test Window Metrics: {test_window_metrics}")

    # ---------- subject-level ----------
    test_df_out = test_df[["Subject", "Epoch", "Group", "Age"]].copy()
    test_df_out["y_true"] = y_test
    test_df_out["y_pred"] = y_pred
    test_df_out["y_proba"] = y_proba

    sub_prob = test_df_out.groupby("Subject")["y_proba"].mean()
    sub_true = test_df_out.groupby("Subject")["y_true"].first()
    sub_pred = (sub_prob >= 0.5).astype(int)

    test_subject_metrics = compute_metrics(sub_true.values, sub_pred.values, sub_prob.values)
    logging.info("\n--- Subject-level (subject-independent) ---")
    logging.info("\n" + classification_report(sub_true, sub_pred, digits=3))
    logging.info(f"Test Subject Metrics: {test_subject_metrics}")

    pred_csv = os.path.join(out_dir, f"test_pred_epoch_paper_style_subj_indep_{case_group}_vs_{ctrl_group}.csv")
    test_df_out.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    return {
        "split_mode": "paper_style_subject_independent_split",
        "best_params": grid.best_params_,
        "train_cv_best_auc": float(grid.best_score_),

        "test_window": test_window_metrics,
        "test_subject": test_subject_metrics,

        "n_features_before": int(len(all_feature_cols)),
        "n_features_after_anova": int(len(selected_cols)),
        "n_train_subjects": int(len(train_subjects)),
        "n_test_subjects": int(len(test_subjects)),
        "n_train_windows": int(X_train_resid.shape[0]),
        "n_test_windows": int(X_test_resid.shape[0]),

        "anova_features_csv": feat_csv,
        "test_pred_epoch_path": pred_csv,
    }


def setup_logging(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"ml_paper_style_subj_indep_{ts}.log")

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
    rows = []
    for task, res in all_results.items():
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
                "n_features_before": res.get("n_features_before"),
                "n_features_after_anova": res.get("n_features_after_anova"),
                "n_train_subjects": res.get("n_train_subjects"),
                "n_test_subjects": res.get("n_test_subjects"),
                "n_train_windows": res.get("n_train_windows"),
                "n_test_windows": res.get("n_test_windows"),
                "split_mode": res.get("split_mode"),
                "anova_features_csv": res.get("anova_features_csv"),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_dir = "./ML_results_paper_style_subj_indep"
    log_path = setup_logging(out_dir)
    logging.info(f"Log saved to: {log_path}")

    epoch_path = "./epoch_level_psd_10s.csv"
    demo_path = "./demographics_only_AD_MCI_SCD_HC_with_edu_years.csv"

    epoch_df = pd.read_csv(epoch_path)
    demo_df = pd.read_csv(demo_path)[["Subject", "Group", "Age"]]

    tasks = [("AD", "HC"), ("MCI", "HC"), ("SCD", "HC")]
    all_results = {}

    for case_group, ctrl_group in tasks:
        df_wide = prepare_pairwise_dataset(epoch_df, demo_df, case_group, ctrl_group)
        if df_wide is None or df_wide.empty:
            continue

        res = run_single_task_paper_style_subject_independent(
            df_wide,
            case_group=case_group,
            ctrl_group=ctrl_group,
            random_state=42,
            out_dir=out_dir,
            anova_p_thresh=0.05,
            anova_min_keep=5,
            anova_use_fdr=False
        )
        if res is not None:
            all_results[f"{case_group}_vs_{ctrl_group}"] = res

    out_json = os.path.join(out_dir, "ML_results_paper_style_subj_indep.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logging.info(f"\n✅ Results saved: {out_json}")

    df_sum = flatten_test_metrics(all_results)
    out_csv = os.path.join(out_dir, "test_metrics_summary_paper_style_subj_indep.csv")
    df_sum.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logging.info(f"✅ Summary CSV saved: {out_csv}")
