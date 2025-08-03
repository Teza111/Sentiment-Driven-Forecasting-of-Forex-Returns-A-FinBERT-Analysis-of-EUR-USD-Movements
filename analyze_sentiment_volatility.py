import pandas as pd
import matplotlib.pyplot as plt

# Load the merged Forex and Sentiment data
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/merged_forex_sentiment.csv"
merged_data = pd.read_csv(file_path, parse_dates=['Date'])

# Calculate Forex Volatility (Rolling Standard Deviation of Returns)
window_size = 7  # Use a 7-day rolling window for volatility
merged_data['volatility'] = merged_data['return'].rolling(window=window_size).std()

# Drop NA values caused by rolling calculation
merged_data = merged_data.dropna()

# Compute Correlation between Sentiment and Volatility
correlation_volatility = merged_data[['sentiment_numeric', 'volatility']].corr()

print("\nCorrelation between Sentiment and Forex Volatility:")
print(correlation_volatility)

# Save the results for further analysis
volatility_output_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/sentiment_volatility_correlation.csv"
correlation_volatility.to_csv(volatility_output_file, index=True)

print(f"\nVolatility analysis saved to: {volatility_output_file}")

# Visualization: Scatter Plot of Sentiment vs Volatility
plt.figure(figsize=(10, 6))
plt.scatter(merged_data['sentiment_numeric'], merged_data['volatility'], alpha=0.5)
plt.title("Sentiment vs. Forex Volatility")
plt.xlabel("Sentiment Score")
plt.ylabel("Forex Volatility (7-day Rolling Std Dev)")
plt.grid(True)
plt.show()
