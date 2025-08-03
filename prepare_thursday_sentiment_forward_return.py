import pandas as pd

# Load the merged dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/Merged_Forex_Sentiment_Data.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Ensure proper sorting
df = df.sort_values("Date").reset_index(drop=True)

# Extract Thursdays only
df["weekday"] = df["Date"].dt.weekday
df_thursday = df[df["weekday"] == 3].copy()  # Thursday = 3

# Shift the return by -5 to get 5-day forward return
df["5d_forward_return"] = df["Return"].shift(-5)

# Merge Thursday sentiment with its corresponding 5-day forward return
df_thursday = pd.merge(
    df_thursday[["Date", "Sentiment_Score"]],
    df[["Date", "5d_forward_return"]],
    on="Date",
    how="left"
)

# Drop rows with missing values (e.g. at the end of the dataset)
df_thursday = df_thursday.dropna()

# Save result
output_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/thursday_sentiment_with_5d_return.csv"
df_thursday.to_csv(output_path, index=False)
print(f"✅ Thursday-based sentiment and 5-day forward return saved to:\n{output_path}")
