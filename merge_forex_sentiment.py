import pandas as pd

# Load the Fixed Forex Data
forex_file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data_fixed.csv"
forex_data = pd.read_csv(forex_file_path, parse_dates=['Date'])

# Load the Sentiment Data
sentiment_file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/daily_sentiment.csv"
sentiment_data = pd.read_csv(sentiment_file_path, parse_dates=['date'])

# Merge Forex Data with Sentiment Data on 'Date'
merged_data = pd.merge(forex_data, sentiment_data, left_on='Date', right_on='date', how='inner')

# Display the first few rows of the merged data
print("\nFirst few rows of Merged Forex and Sentiment Data:")
print(merged_data.head())

# Calculate Daily Forex Returns (Percentage Change)
merged_data['return'] = merged_data['Close'].pct_change() * 100  # Daily percentage change

# Calculate Correlation between Sentiment and Forex Returns
correlation = merged_data[['sentiment_numeric', 'return']].corr()

print("\nCorrelation between Sentiment and Forex Returns:")
print(correlation)

# Save the Merged Data for further analysis
merged_output_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/merged_forex_sentiment.csv"
merged_data.to_csv(merged_output_file, index=False)

print(f"\nMerged Forex and Sentiment Data saved to: {merged_output_file}")
