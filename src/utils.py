def assign_spend_segment(df):
    """
    Assign spend segment using the best available spend proxy.
    Priority is given to actual spend, then billing-based proxies.
    """

    # Spend proxy priority (business-informed)
    possible_cols = [
        "avg_monthly_spend",
        "monthly_spend",
        "total_spend",
        "avg_spend_3m",
        "avg_bill_last_3",   # ← YOUR DATA USES THIS
        "LIMIT_BAL"          # last-resort proxy
    ]

    spend_col = None
    for col in possible_cols:
        if col in df.columns:
            spend_col = col
            break

    if spend_col is None:
        raise ValueError(
            f"No spend proxy found for segmentation. "
            f"Expected one of: {possible_cols}"
        )

    low_cut = df[spend_col].quantile(0.30)
    high_cut = df[spend_col].quantile(0.70)

    def segment(x):
        if x <= low_cut:
            return "low"
        elif x <= high_cut:
            return "medium"
        else:
            return "high"

    df["segment"] = df[spend_col].apply(segment)
    df["_segment_proxy"] = spend_col  # audit/debug column (optional)

    return df

