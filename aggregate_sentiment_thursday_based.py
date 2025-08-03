import pandas as pd

# Load sentiment data
sentiment_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_news_finetuned_sentiment.csv"
df = pd.read_csv(sentiment_file, parse_dates=["Date"])

# Convert sentiment labels to numeric scores
sentiment_map = {"positive": 1, "neutral": 0, "negative": -1}
df["sentiment_score"] = df["Finetuned_Sentiment"].map(sentiment_map)

# Filter for Thursdays only
df_thursday = df[df["Date"].dt.weekday == 3]  # Monday=0, ..., Thursday=3

# Group by week (based on Thursday dates)
df_thursday = df_thursday.copy()
df_thursday["week_start"] = df_thursday["Date"]
weekly_sentiment = df_thursday.groupby("week_start")["sentiment_score"].mean().reset_index()

# Save the weekly sentiment to CSV
weekly_sentiment.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/weekly_sentiment_thursday.csv", index=False)
print("✅ Weekly Thursday-based sentiment aggregation saved to 'weekly_sentiment_thursday.csv'")
