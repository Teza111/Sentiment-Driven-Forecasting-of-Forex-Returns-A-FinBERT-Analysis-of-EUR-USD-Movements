import pandas as pd

# === Load Data ===
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/Daily_Aggregated_Sentiment.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# === Standardize Column Names ===
df.rename(columns={"Date": "date", "Sentiment_Score": "sentiment_score"}, inplace=True)
df = df.sort_values("date").reset_index(drop=True)

# === Parameters ===
threshold = 0.3  # What counts as a substantial shift
max_hold_days = 5  # Max days to hold the same sentiment

# === Initialize Output ===
df["dynamic_sentiment"] = None
last_sent = None
last_update_idx = None

# === Generate Dynamic Sentiment Signal ===
for i, row in df.iterrows():
    current_sent = row["sentiment_score"]
    if last_sent is None:
        df.at[i, "dynamic_sentiment"] = current_sent
        last_sent = current_sent
        last_update_idx = i
    else:
        days_since_update = i - last_update_idx
        if abs(current_sent - last_sent) >= threshold or days_since_update >= max_hold_days:
            df.at[i, "dynamic_sentiment"] = current_sent
            last_sent = current_sent
            last_update_idx = i
        else:
            df.at[i, "dynamic_sentiment"] = last_sent

# === Save Output ===
output_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/Dynamic_Nonoverlapping_Sentiment.csv"
df.to_csv(output_path, index=False)
print(f"✅ Saved dynamic sentiment signal to: {output_path}")
