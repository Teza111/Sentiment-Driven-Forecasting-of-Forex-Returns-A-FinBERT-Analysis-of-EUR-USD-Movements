
def label_binary_return(x):
    if x > 0.1:
        return "positive"
    elif x < -0.1:
        return "negative"
    return None

def label_binary_sentiment(x):
    if x > 0.1:
        return "positive"
    elif x < -0.1:
        return "negative"
    return None

def evaluate_binary(df, actual_col="return", prediction_col="sentiment"):
    df["actual_direction"] = df[actual_col].apply(label_binary_return)
    df["predicted_direction"] = df[prediction_col].apply(label_binary_sentiment)
    df_filtered = df.dropna(subset=["actual_direction", "predicted_direction"])

    if df_filtered.empty:
        return {"Accuracy": None, "Precision": None, "Recall": None, "F1-Score": None, "Samples": 0}

    return {
        "Accuracy": round(accuracy_score(df_filtered["actual_direction"], df_filtered["predicted_direction"]) * 100, 2),
        "Precision": round(precision_score(df_filtered["actual_direction"], df_filtered["predicted_direction"], average="macro") * 100, 2),
        "Recall": round(recall_score(df_filtered["actual_direction"], df_filtered["predicted_direction"], average="macro") * 100, 2),
        "F1-Score": round(f1_score(df_filtered["actual_direction"], df_filtered["predicted_direction"], average="macro") * 100, 2),
        "Samples": len(df_filtered)
    }

# === Load Data ===

# Replace with your actual file paths
return_df = pd.read_csv("Merged_Forex_Sentiment_Data.csv", parse_dates=["Date"])
return_df.rename(columns={"Date": "date", "Return": "return"}, inplace=True)

df_dynamic = pd.read_csv("Dynamic_Nonoverlapping_Sentiment.csv", parse_dates=["date"])
df_forward = pd.read_csv("Daily_Aggregated_Sentiment.csv", parse_dates=["Date"])
df_forward.rename(columns={"Date": "date", "Sentiment_Score": "forward_filled_sentiment"}, inplace=True)
df_forward["forward_filled_sentiment"] = df_forward["forward_filled_sentiment"].ffill()
df_thursday = pd.read_csv("thursday_sentiment_with_5d_return.csv", parse_dates=["Date"])
df_thursday.rename(columns={
    "Date": "date",
    "Sentiment_Score": "thursday_sentiment",
    "5d_forward_return": "return"
}, inplace=True)

# === Merge All Strategies ===
df = return_df.copy()
df = pd.merge(df, df_dynamic[["date", "dynamic_sentiment"]], on="date", how="left")
df = pd.merge(df, df_forward[["date", "forward_filled_sentiment"]], on="date", how="left")
df = pd.merge(df, df_thursday[["date", "thursday_sentiment"]], on="date", how="left")

# === Evaluate Strategies ===
strategy_columns = {
    "Dynamic": "dynamic_sentiment",
    "Forward-Filled": "forward_filled_sentiment",
    "Thursday-Based": "thursday_sentiment"
}

results = {}
for strategy, col in strategy_columns.items():
    if col in df.columns:
        results[strategy] = evaluate_binary(df.copy(), actual_col="return", prediction_col=col)

# === Output Results Table ===
results_df = pd.DataFrame.from_dict(results, orient="index")
print("\n📊 Binary Classification Results (No Neutral):\n")
print(results_df)
