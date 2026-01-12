import pandas as pd

df = pd.read_csv("data/predicted_ranges.csv")

summary = df.groupby("segment").agg({
    "risk_score": "mean",
    "range_width": "mean",
    "decision_flag": lambda x: (x == "BLOCK").mean()
})

summary.to_csv("reports/model_monitoring_summary.csv")
print("✅ Monitoring snapshot generated")
