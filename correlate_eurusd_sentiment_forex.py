import pandas as pd

# Load EUR/USD sentiment data
sentiment_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_predictions.csv"
sentiment_data = pd.read_csv(sentiment_file)

# Load Forex data
forex_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data_fixed.csv"
forex_data = pd.read_csv(forex_file, parse_dates=["Date"])

# Ensure the sentiment data has the correct date format
sentiment_data["date"] = pd.to_datetime(sentiment_data["date"], errors="coerce")

# Convert sentiment labels to numeric values
sentiment_mapping = {"negative": -1, "neutral": 0, "positive": 1}
sentiment_data["sentiment_numeric"] = sentiment_data["predicted_sentiment"].map(sentiment_mapping)

# Aggregate daily average sentiment
daily_sentiment = sentiment_data.groupby("date")["sentiment_numeric"].mean().reset_index()

# Merge with Forex data
merged_data = pd.merge(forex_data, daily_sentiment, left_on="Date", right_on="date", how="inner")

# Calculate daily returns (percentage change)
merged_data["return"] = merged_data["Close"].pct_change() * 100  # Convert to percentage

# Calculate 7-day rolling volatility (standard deviation)
merged_data["volatility"] = merged_data["return"].rolling(window=7).std()

# Drop NaN values from returns and volatility
merged_data = merged_data.dropna()

# Save the merged dataset
output_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_forex.csv"
merged_data.to_csv(output_file, index=False)

print(f"Correlation dataset saved to: {output_file}")
print(merged_data.head())

# Save correlation results
correlation_matrix = merged_data[["sentiment_numeric", "return", "volatility"]].corr()
correlation_matrix.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_forex_correlation.csv")

print("\nCorrelation between Sentiment and Forex Metrics:")
print(correlation_matrix)
