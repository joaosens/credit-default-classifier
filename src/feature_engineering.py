import pandas as pd
import joblib

def load_previous(path):

    prev = pd.read_csv(path)

    prev_app_count = prev.groupby("SK_ID_CURR").size().rename("prev_app_count")
    
    prev_approved = (
        prev[prev["NAME_CONTRACT_STATUS"] == "Approved"]
        .groupby("SK_ID_CURR")
        .size()
        .rename("prev_approved_count")
    )

    prev_refused = (
        prev[prev["NAME_CONTRACT_STATUS"] == "Refused"]
        .groupby("SK_ID_CURR")
        .size()
        .rename("prev_refused_count")
    )

    prev_amt_mean = (
        prev.groupby("SK_ID_CURR")["AMT_APPLICATION"]
        .mean()
        .rename("prev_amt_application_mean")
    )

    prev_last_decision = (
        prev.groupby("SK_ID_CURR")["DAYS_DECISION"]
        .max()
        .rename("prev_last_decision")
    )

    prev_agg = pd.concat(
        [prev_app_count, prev_approved, prev_refused,
         prev_amt_mean, prev_last_decision],
        axis=1
    )

    prev_agg["prev_refused_ratio"] = (
        prev_agg["prev_refused_count"] / prev_agg["prev_app_count"]
    )

    prev_agg = prev_agg.reset_index()
    
    return prev_agg

def load_installments(path):

    inst = pd.read_csv(path)

    inst["delay"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["payment_diff"] = inst["AMT_PAYMENT"] - inst["AMT_INSTALMENT"]

    inst_agg = inst.groupby("SK_ID_CURR").agg(
        inst_count=("SK_ID_CURR", "count"),
        inst_delay_mean=("delay", "mean"),
        inst_late_ratio=("delay", lambda x: (x > 0).mean()),
        inst_payment_diff_mean=("payment_diff", "mean")
    ).reset_index()

    return inst_agg

def load_bureau(path):

    bur = pd.read_csv(path)

    bur["has_overdue"] = (bur["CREDIT_DAY_OVERDUE"] > 0).astype(int)
    bur["is_active"] = (bur["CREDIT_ACTIVE"] == "Active").astype(int)

    bur_agg = bur.groupby("SK_ID_CURR").agg(
        bur_count=("SK_ID_BUREAU", "count"),
        bur_active_ratio=("is_active", "mean"),
        bur_total_credit_sum=("AMT_CREDIT_SUM", "sum"),
        bur_total_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bur_total_overdue=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        bur_overdue_ratio=("has_overdue", "mean"),
        bur_max_overdue=("AMT_CREDIT_MAX_OVERDUE", "max"),
        bur_avg_days_overdue=("CREDIT_DAY_OVERDUE", "mean")
    ).reset_index()

    return bur_agg

def build_features(df_base, prev_path, inst_path, bur_path):

    prev_agg = load_previous(prev_path)
    inst_agg = load_installments(inst_path)
    bur_agg = load_bureau(bur_path)

    df = df_base.merge(prev_agg, on="SK_ID_CURR", how="left")
    df = df.merge(inst_agg, on="SK_ID_CURR", how="left")
    df = df.merge(bur_agg, on="SK_ID_CURR", how="left")

    return df