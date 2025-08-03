import pandas as pd

# Load merged dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/merged_sentiment_forex.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Convert sentiment labels to numeric values
sentiment_mapping = {"negative": -1, "neutral": 0, "positive": 1}
df["Pretrained_Sentiment_Score"] = df["Pretrained_Sentiment"].map(sentiment_mapping)
df["Finetuned_Sentiment_Score"] = df["Finetuned_Sentiment"].map(sentiment_mapping)

# Compute daily Forex returns if not already present
if "Return" not in df.columns:
    df["Return"] = df["Close"].pct_change()

# Filter only extreme sentiment values (-1 and 1)
extreme_df = df[(df["Pretrained_Sentiment_Score"].abs() == 1) | (df["Finetuned_Sentiment_Score"].abs() == 1)]

# Compute correlation
correlation_results = extreme_df[["Pretrained_Sentiment_Score", "Finetuned_Sentiment_Score", "Return"]].corr()

# Save correlation results
correlation_results.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/extreme_sentiment_forex_correlation.csv")

print("✅ Correlation analysis for extreme sentiment saved to 'extreme_sentiment_forex_correlation.csv'.")
print(correlation_results)