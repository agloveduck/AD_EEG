# -*- coding: utf-8 -*-
"""
Paper-style + Subject-independent split + 6 pairwise tasks + PR-AUC.

Tasks (4 groups: AD/MCI/SCD/HC) => 6 pairwise:
AD vs HC
MCI vs HC
SCD vs HC
AD vs MCI
AD vs SCD
MCI vs SCD

Pipeline per task:
1) Subject-wise stratified 80/20 split (NO epoch leakage)
2) Train-only feature selection:
   - for each feature: residualize on Age in TRAIN
   - one-way ANOVA between ctrl(0) and case(1)
   - keep p < ANOVA_P; if too few, keep top ANOVA_MIN_KEEP
3) Build X from selected features
4) Residualize whole X on Age (train-fit -> apply test)
5) ImbPipeline: StandardScaler -> SMOTE -> RandomForest(class_weight="balanced")
6) GridSearchCV on TRAIN with ROC-AUC, CV=StratifiedKFold (epoch-level within train)
   (保持与你之前paper-style版本一致；若你想更严格，可换 StratifiedGroupKFold)
7) Evaluate on TEST:
   - Window-level (epoch-level) using threshold=0.5
   - Subject-level: mean proba per subject, threshold=0.5

Metrics saved (ALL are POSITIVE CLASS metrics for precision/recall/f1):
accuracy, precision, recall, f1, roc_auc, pr_auc(AP), specificity

Outputs under OUT_DIR:
- logs/*.log
- anova_features_<case>_vs_<ctrl>.csv
- test_pred_epoch_paperstyle_<case>_vs_<ctrl>.csv
- ML_results_paperstyle_subj_indep_with_prauc.json
- test_metrics_summary_paperstyle_subj_indep_with_prauc.csv
"""

import os
import sys
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# ===================== USER CONFIG =====================
OUT_DIR = r"./ML_results_paperstyle_subj_indep_weighted_6pairs"

# !!! 改成你真实存在的文件路径（强烈建议绝对路径） !!!
EPOCH_PATH = r"epoch_level_psd_10s.csv"
DEMO_PATH  = r"demographics_only_AD_MCI_SCD_HC_with_edu_years.csv"

RANDOM_STATE = 42

# Train-only ANOVA feature selection (control Age)
ANOVA_P = 0.05
ANOVA_MIN_KEEP = 5
ANOVA_USE_FDR = False  # paper未明确；默认不做FDR

# 6 pairwise tasks (case_group, ctrl_group)
TASKS = [
    ("AD", "HC"),
    ("MCI", "HC"),
    ("SCD", "HC"),
    ("AD", "MCI"),
    ("AD", "SCD"),
    ("MCI", "SCD"),
]
# =======================================================


# ===================== Logging =====================
def setup_logging(out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"ml_paperstyle_subj_indep_{ts}.log")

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


# ===================== Metrics =====================
def compute_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float(tn / (tn + fp + 1e-12))


def compute_metrics(y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)

    # === weighted avg (what you want to save as p/r/F1) ===
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_w  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_w   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # === also keep positive-class metrics (optional but recommended) ===
    prec_pos = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_pos  = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_pos   = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, y_proba)
    except Exception:
        roc_auc = float("nan")

    try:
        pr_auc = average_precision_score(y_true, y_proba)
    except Exception:
        pr_auc = float("nan")

    spec = compute_specificity(y_true, y_pred)

    return {
        "accuracy": float(acc),

        # 这三个字段会被你后面 flatten_test_metrics() 写进 CSV：现在就是 weighted avg
        "precision": float(prec_w),
        "recall": float(rec_w),
        "f1": float(f1_w),
        #
        # # 额外保留正类指标，方便你在论文里同时汇报/对照
        # "precision_pos": float(prec_pos),
        # "recall_pos": float(rec_pos),
        # "f1_pos": float(f1_pos),

        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "specificity": float(spec),
    }



# ===================== Age residualization =====================
def residualize_on_age(X_train, X_test, age_train, age_test):
    """
    X_resid = X - [1,Age] * beta, where beta is fit on TRAIN only.
    """
    age_train = np.asarray(age_train).reshape(-1, 1)
    age_test = np.asarray(age_test).reshape(-1, 1)

    ones_train = np.ones_like(age_train)
    ones_test = np.ones_like(age_test)

    C_train = np.concatenate([ones_train, age_train], axis=1)  # [1, Age]
    C_test = np.concatenate([ones_test, age_test], axis=1)

    beta = np.linalg.lstsq(C_train, X_train, rcond=None)[0]  # (2, n_features)

    X_train_resid = X_train - C_train @ beta
    X_test_resid = X_test - C_test @ beta
    return X_train_resid, X_test_resid


# ===================== Train-only ANOVA feature selection (control Age) =====================
def select_features_anova_train_control_age(train_df, feature_cols, y_train, age_train,
                                            p_thresh=0.05, min_keep=5, use_fdr=False):
    """
    For each feature:
      1) residualize feature on Age within TRAIN
      2) one-way ANOVA between y=0 and y=1
      3) select p < p_thresh (or top min_keep if too few)
    """
    y = np.asarray(y_train).astype(int)
    age = np.asarray(age_train).reshape(-1, 1)
    ones = np.ones_like(age)
    C = np.hstack([ones, age])  # [1, Age]

    idx0 = (y == 0)
    idx1 = (y == 1)

    pvals = np.zeros(len(feature_cols), dtype=float)

    for i, col in enumerate(feature_cols):
        x = train_df[col].values.astype(float)

        # residualize on Age (train-only)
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

    # keep at least min_keep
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


# ===================== Data prep: long -> wide =====================
def prepare_pairwise_dataset(epoch_df, demo_df, case_group, ctrl_group):
    """
    Expect epoch_df columns: Subject, Epoch, Group, Channel, Band, Value
    demo_df columns: Subject, Group, Age
    """
    df = epoch_df[epoch_df["Group"].isin([case_group, ctrl_group])].copy()
    df = df.merge(demo_df, on=["Subject", "Group"], how="inner")

    # feature key: Band_Channel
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


# ===================== Run one task =====================
def run_task_paperstyle_subj_indep(df_wide, case_group, ctrl_group, out_dir=OUT_DIR):
    """
    Subject-independent split; then train-only ANOVA feature selection (control Age);
    then residualize X on Age; then RF+SMOTE pipeline with GridSearchCV;
    evaluate on test with threshold=0.5
    """
    all_feature_cols = [c for c in df_wide.columns if c not in ["Subject", "Epoch", "Group", "Age"]]

    # Subject-wise stratified split
    sub_df = df_wide.groupby("Subject").agg(Group=("Group", "first")).reset_index()
    sub_df["y"] = (sub_df["Group"] == case_group).astype(int)

    train_sub, test_sub = train_test_split(
        sub_df,
        test_size=0.2,
        stratify=sub_df["y"].values,
        random_state=RANDOM_STATE
    )

    train_subjects = set(train_sub["Subject"].tolist())
    test_subjects = set(test_sub["Subject"].tolist())

    train_df = df_wide[df_wide["Subject"].isin(train_subjects)].copy()
    test_df = df_wide[df_wide["Subject"].isin(test_subjects)].copy()

    # labels
    y_train = (train_df["Group"] == case_group).astype(int).values
    y_test = (test_df["Group"] == case_group).astype(int).values
    age_train = train_df["Age"].values
    age_test = test_df["Age"].values

    binc_train = np.bincount(y_train)
    if len(binc_train) < 2 or binc_train.min() < 2:
        logging.warning(f"{case_group} vs {ctrl_group}：训练集某类epoch太少 {binc_train}，跳过。")
        return None

    # Train-only ANOVA feature selection
    selected_cols, df_anova = select_features_anova_train_control_age(
        train_df=train_df,
        feature_cols=all_feature_cols,
        y_train=y_train,
        age_train=age_train,
        p_thresh=ANOVA_P,
        min_keep=ANOVA_MIN_KEEP,
        use_fdr=ANOVA_USE_FDR
    )

    os.makedirs(out_dir, exist_ok=True)
    feat_csv = os.path.join(out_dir, f"anova_features_{case_group}_vs_{ctrl_group}.csv")
    df_anova.to_csv(feat_csv, index=False, encoding="utf-8-sig")

    # Build X (selected features)
    X_train = train_df[selected_cols].values
    X_test = test_df[selected_cols].values

    # Residualize full matrix on Age (train-fit -> apply test)
    X_train_resid, X_test_resid = residualize_on_age(X_train, X_test, age_train, age_test)

    # Pipeline
    pipe = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"))
    ])

    param_grid = {
        "rf__n_estimators": [100, 200, 500],
        "rf__max_depth": [None, 5, 10],
        "rf__min_samples_leaf": [1, 2, 4]
    }

    min_class_count = int(binc_train.min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        logging.warning(f"{case_group} vs {ctrl_group}：少数类epoch太少，无法CV，跳过。")
        return None

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    logging.info("\n==============================")
    logging.info(f"🔍 训练任务: {case_group} vs {ctrl_group} (PAPER-STYLE + SUBJECT-INDEPENDENT split)")
    logging.info(f"训练被试数: {len(train_subjects)}, 测试被试数: {len(test_subjects)}")
    logging.info(f"训练样本窗数: {X_train_resid.shape[0]}, 测试样本窗数: {X_test_resid.shape[0]}")
    logging.info(f"训练集中类别分布 (0=Ctrl,1=Case): {binc_train}")
    logging.info(f"特征数(ANOVA后): {len(selected_cols)} (before={len(all_feature_cols)})")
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
    logging.info(f"Train CV 最佳 ROC-AUC: {grid.best_score_}")

    # ===== TEST: window-level =====
    y_proba = best_model.predict_proba(X_test_resid)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    logging.info("\n--- Window-level (subject-independent) ---")
    logging.info("\n" + classification_report(y_test, y_pred, digits=3))

    test_window_metrics = compute_metrics(y_test, y_pred, y_proba)
    logging.info(f"Test Window Metrics: {test_window_metrics}")

    # ===== TEST: subject-level (mean proba per subject) =====
    test_out = test_df[["Subject", "Epoch", "Group", "Age"]].copy()
    test_out["y_true"] = y_test
    test_out["y_proba"] = y_proba
    test_out["y_pred"] = y_pred

    sub_prob = test_out.groupby("Subject")["y_proba"].mean()
    sub_true = test_out.groupby("Subject")["y_true"].first()
    sub_pred = (sub_prob.values >= 0.5).astype(int)

    logging.info("\n--- Subject-level (subject-independent) ---")
    logging.info("\n" + classification_report(sub_true.values, sub_pred, digits=3))

    test_subject_metrics = compute_metrics(sub_true.values, sub_pred, sub_prob.values)
    logging.info(f"Test Subject Metrics: {test_subject_metrics}")

    # Save per-epoch test predictions
    pred_csv = os.path.join(out_dir, f"test_pred_epoch_paperstyle_{case_group}_vs_{ctrl_group}.csv")
    test_out.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    return {
        "split_mode": "paper_style_subject_independent_split",
        "case_group": case_group,
        "ctrl_group": ctrl_group,
        "pos_label_definition": f"1={case_group}, 0={ctrl_group}",

        "best_params": grid.best_params_,
        "train_cv_best_roc_auc": float(grid.best_score_),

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


# ===================== Flatten summary =====================
def flatten_test_metrics(all_results):
    rows = []
    for task, res in all_results.items():
        base = {
            "task": task,
            "split_mode": res.get("split_mode"),
            "pos_label_definition": res.get("pos_label_definition"),
            "train_cv_best_roc_auc": res.get("train_cv_best_roc_auc"),
            "n_features_before": res.get("n_features_before"),
            "n_features_after_anova": res.get("n_features_after_anova"),
            "n_train_subjects": res.get("n_train_subjects"),
            "n_test_subjects": res.get("n_test_subjects"),
            "n_train_windows": res.get("n_train_windows"),
            "n_test_windows": res.get("n_test_windows"),
            "anova_features_csv": res.get("anova_features_csv"),
            "test_pred_epoch_path": res.get("test_pred_epoch_path"),
        }

        for level in ["test_window", "test_subject"]:
            m = res.get(level, {})
            rows.append({
                **base,
                "level": level.replace("test_", ""),
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"),
                "pr_auc": m.get("pr_auc"),
                "specificity": m.get("specificity"),
            })
    return pd.DataFrame(rows)


# ===================== Main =====================
if __name__ == "__main__":
    log_path = setup_logging()
    logging.info(f"Log saved to: {log_path}")

    if not os.path.exists(EPOCH_PATH):
        raise FileNotFoundError(f"EPOCH_PATH not found: {EPOCH_PATH}")
    if not os.path.exists(DEMO_PATH):
        raise FileNotFoundError(f"DEMO_PATH not found: {DEMO_PATH}")

    epoch_df = pd.read_csv(EPOCH_PATH)
    demo_df = pd.read_csv(DEMO_PATH)[["Subject", "Group", "Age"]]

    required_cols = {"Subject", "Epoch", "Group", "Channel", "Band", "Value"}
    missing = required_cols - set(epoch_df.columns)
    if missing:
        raise ValueError(f"epoch_df missing columns: {missing}")

    all_results = {}

    for case_group, ctrl_group in TASKS:
        df_wide = prepare_pairwise_dataset(epoch_df, demo_df, case_group, ctrl_group)
        if df_wide is None or df_wide.empty:
            continue

        res = run_task_paperstyle_subj_indep(df_wide, case_group, ctrl_group, out_dir=OUT_DIR)
        if res is not None:
            task_name = f"{case_group}_vs_{ctrl_group}"
            all_results[task_name] = res

    # Save JSON
    out_json = os.path.join(OUT_DIR, "ML_results_paperstyle_subj_indep_with_prauc.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logging.info(f"\n✅ Results JSON saved: {out_json}")

    # Save summary CSV
    df_sum = flatten_test_metrics(all_results)
    out_csv = os.path.join(OUT_DIR, "test_metrics_summary_paperstyle_subj_indep_with_prauc.csv")
    df_sum.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logging.info(f"✅ Summary CSV saved: {out_csv}")
