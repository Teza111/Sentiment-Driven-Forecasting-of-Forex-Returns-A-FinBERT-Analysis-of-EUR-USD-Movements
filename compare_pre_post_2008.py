import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_forex.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Define crisis date (Lehman Brothers Collapse: Sep 15, 2008)
crisis_date = "2008-09-15"

# Split the dataset into pre- and post-2008 crisis
df_pre_2008 = df[df["Date"] < crisis_date]
df_post_2008 = df[df["Date"] >= crisis_date]

# Compute correlation matrices for both periods
correlation_pre_2008 = df_pre_2008[["sentiment_numeric", "return", "volatility"]].corr()
correlation_post_2008 = df_post_2008[["sentiment_numeric", "return", "volatility"]].corr()

# Save correlation results
correlation_pre_2008.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/pre_2008_correlation.csv")
correlation_post_2008.to_csv("C:/Users/tezav/Documents/Morteza/Thesis/Historical data/post_2008_correlation.csv")

# Print results
print("Correlation Before 2008 Financial Crisis:")
print(correlation_pre_2008)
print("\nCorrelation After 2008 Financial Crisis:")
print(correlation_post_2008)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(df_pre_2008["sentiment_numeric"], df_pre_2008["return"], alpha=0.5, color='blue')
axes[0].set_title("Pre-2008 Sentiment vs Forex Returns")
axes[0].set_xlabel("Sentiment Score")
axes[0].set_ylabel("Forex Returns (%)")

axes[1].scatter(df_post_2008["sentiment_numeric"], df_post_2008["return"], alpha=0.5, color='red')
axes[1].set_title("Post-2008 Sentiment vs Forex Returns")
axes[1].set_xlabel("Sentiment Score")
axes[1].set_ylabel("Forex Returns (%)")

plt.tight_layout()
plt.show()
