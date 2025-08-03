import pandas as pd

# Load the final merged sentiment + return data
df = pd.read_csv("Merged_Forex_Sentiment_Data.csv", parse_dates=["date"])

# Create directional labels
df['actual_direction'] = df['return_5d'].apply(lambda x: 'positive' if x > 0.1 else 'negative' if x < -0.1 else 'neutral')
df['predicted_direction'] = df['sentiment'].apply(lambda x: 'positive' if x > 0.05 else 'negative' if x < -0.05 else 'neutral')

# Save to consistent file name used in your report
df.to_csv("final_sentiment_returns.csv", index=False)

print("✅ Exported: final_sentiment_returns.csv")
