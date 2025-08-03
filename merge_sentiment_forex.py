import pandas as pd

# Load sentiment analysis results
sentiment_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_news_filtered_sentiment_comparison.csv"
sentiment_df = pd.read_csv(sentiment_file)

# Load Forex price data
forex_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data_fixed.csv"
forex_df = pd.read_csv(forex_file, parse_dates=["Date"])

# Convert sentiment dataset date format if needed
sentiment_df["Date"] = pd.to_datetime(sentiment_df["Date"], errors='coerce')

# Merge sentiment and Forex price data on Date
merged_df = pd.merge(forex_df, sentiment_df, on="Date", how="inner")

# Save the merged dataset
merged_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/merged_sentiment_forex.csv"
merged_df.to_csv(merged_file, index=False)

print(f"Merged dataset saved to: {merged_file}")
print(merged_df.head())
