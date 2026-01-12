import sys
import joblib
import pandas as pd

# ==============================
# CONFIG
# ==============================
FEATURES = [
    "LIMIT_BAL",
    "avg_bill_last_3",
    "avg_payment_last_3",
    "utilization_ratio",
    "payment_consistency",
    "AGE"
]

SEGMENT_BY_LIMIT = {
    "low": 30000,
    "medium": 100000
}

RANGE_CAPS = {
    "low": (0, 20000),
    "medium": (5000, 80000),
    "high": (20000, 250000)
}

QUANTILES = {
    "low": (20, 80),
    "medium": (25, 75),
    "high": (30, 70)
}

# ==============================
# SEGMENT ASSIGNMENT
# ==============================
def assign_segment_inference(df):
    df = df.copy()
    df["segment"] = "high"
    df.loc[df["LIMIT_BAL"] < SEGMENT_BY_LIMIT["medium"], "segment"] = "medium"
    df.loc[df["LIMIT_BAL"] < SEGMENT_BY_LIMIT["low"], "segment"] = "low"
    return df

# ==============================
# RISK LOGIC
# ==============================
def compute_risk_score(df):
    utilization_risk = df["utilization_ratio"]
    payment_risk = 1 - df["payment_consistency"]
    exposure_risk = (df["avg_bill_last_3"] / df["LIMIT_BAL"]).clip(0, 1)

    risk = (
        0.4 * utilization_risk +
        0.4 * payment_risk +
        0.2 * exposure_risk
    )

    return risk.clip(0, 1)

def assign_decision(row):
    uncertainty = row["range_width"] / max(row["spend_upper"], 1)
    risk = row["risk_score"]

    if risk < 0.35 and uncertainty < 0.6:
        return "AUTO_APPROVE"
    elif risk < 0.65:
        return "REVIEW"
    else:
        return "BLOCK"

def decision_explanation(row):
    reasons = []

    if row["utilization_ratio"] > 0.75:
        reasons.append("high credit utilization")

    if row["payment_consistency"] < 0.5:
        reasons.append("inconsistent repayment behavior")

    if row["avg_payment_last_3"] < 0.4 * row["avg_bill_last_3"]:
        reasons.append("payments cover a small portion of billed amount")

    if row["risk_score"] < 0.35:
        return "Low behavioral risk based on stable usage and repayment patterns"

    if row["risk_score"] < 0.65:
        return "Moderate risk due to " + ", ".join(reasons) if reasons else "moderate uncertainty in spending behavior"

    return "High risk driven by " + ", ".join(reasons) if reasons else "high uncertainty and adverse usage signals"

# ==============================
# CORE PIPELINE
# ==============================
def run_prediction_pipeline(df):
    df = assign_segment_inference(df)
    outputs = []

    for segment in ["low", "medium", "high"]:
        seg_df = df[df["segment"] == segment].copy()
        if seg_df.empty:
            continue

        q_low, q_high = QUANTILES[segment]

        model_low = joblib.load(f"models/{segment}_q{q_low}.pkl")
        model_high = joblib.load(f"models/{segment}_q{q_high}.pkl")

        seg_df["spend_lower"] = model_low.predict(seg_df[FEATURES])
        seg_df["spend_upper"] = model_high.predict(seg_df[FEATURES])

        low_cap, high_cap = RANGE_CAPS[segment]
        seg_df["spend_lower"] = seg_df["spend_lower"].clip(lower=low_cap)
        seg_df["spend_upper"] = seg_df["spend_upper"].clip(upper=high_cap)

        seg_df["spend_upper"] = seg_df[["spend_lower", "spend_upper"]].max(axis=1)
        seg_df["range_width"] = seg_df["spend_upper"] - seg_df["spend_lower"]

        seg_df["risk_score"] = compute_risk_score(seg_df)
        seg_df["decision_flag"] = seg_df.apply(assign_decision, axis=1)
        seg_df["decision_explanation"] = seg_df.apply(decision_explanation, axis=1)

        outputs.append(seg_df)

    return pd.concat(outputs).reset_index(drop=True)

# ==============================
# CLI ENTRYPOINT
# ==============================
def main(input_csv):
    df = pd.read_csv(input_csv)
    preds = run_prediction_pipeline(df)
    preds.to_csv("data/predicted_ranges.csv", index=False)
    print("✅ Spend ranges generated → data/predicted_ranges.csv")

if __name__ == "__main__":
    main(sys.argv[1])

