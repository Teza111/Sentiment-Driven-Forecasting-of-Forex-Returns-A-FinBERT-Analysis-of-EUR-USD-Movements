import pandas as pd
import yfinance as yf

# Load Forex data (EUR/USD) from the CSV file you saved
forex_data = pd.read_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data.csv", parse_dates=["Date"])

# Check the first few rows of Forex data
print("First few rows of Forex data:")
print(forex_data.head())

# Load the sentiment data (ensure you have 'daily_sentiment.csv' file)
sentiment_data = pd.read_csv('daily_sentiment.csv', parse_dates=['date'])

# Check the first few rows of sentiment data
print("\nFirst few rows of Sentiment data:")
print(sentiment_data.head())

# Merge Forex data with sentiment data on the 'Date' column
merged_data = pd.merge(forex_data, sentiment_data, left_on='Date', right_on='date', how='inner')

# Display the merged data to ensure it's correct
print("\nMerged Data:")
print(merged_data.head())

# Calculate daily returns in Forex price (percentage change)
merged_data['return'] = merged_data['Close'].pct_change() * 100  # Calculating returns

# Calculate the correlation between sentiment and returns
correlation = merged_data[['sentiment_numeric', 'return']].corr()

print("\nCorrelation between sentiment and returns:")
print(correlation)

# Optionally save the merged data if you'd like to review or export it
merged_data.to_csv('merged_forex_sentiment.csv', index=False)
