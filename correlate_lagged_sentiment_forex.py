import pandas as pd

# Load the merged dataset with EUR/USD forex data and sentiment
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_forex.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Create lagged sentiment variables
df["sentiment_lag_1"] = df["sentiment_numeric"].shift(1)
df["sentiment_lag_3"] = df["sentiment_numeric"].shift(3)
df["sentiment_lag_7"] = df["sentiment_numeric"].shift(7)

# Drop rows with NaN values due to shifting
df.dropna(inplace=True)

# Compute correlation matrix
correlation_matrix = df[["sentiment_lag_1", "sentiment_lag_3", "sentiment_lag_7", "return"]].corr()

# Save correlation results
correlation_output_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/lagged_sentiment_correlation.csv"
correlation_matrix.to_csv(correlation_output_path)

# Print results
print("Correlation Matrix for Lagged Sentiment and Forex Returns:")
print(correlation_matrix)
print(f"\nCorrelation results saved to: {correlation_output_path}")
