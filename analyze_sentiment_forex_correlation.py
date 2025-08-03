import pandas as pd

# Load merged dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/merged_sentiment_forex.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Convert sentiment labels to numeric values
sentiment_mapping = {"negative": -1, "neutral": 0, "positive": 1}
df["Pretrained_Sentiment_Score"] = df["Pretrained_Sentiment"].map(sentiment_mapping)
df["Finetuned_Sentiment_Score"] = df["Finetuned_Sentiment"].map(sentiment_mapping)

# Compute daily Forex returns
df["Return"] = df["Close"].pct_change()

# Compute correlation
correlation_results = df[["Pretrained_Sentiment_Score", "Finetuned_Sentiment_Score", "Return"]].corr()

# Save correlation results
correlation_results.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/sentiment_forex_correlation.csv")

print("✅ Correlation analysis saved to 'sentiment_forex_correlation.csv'.")
print(correlation_results)
