import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_forex.csv"
df = pd.read_csv(file_path)

# Scatter plot: Sentiment vs. Forex Returns
plt.figure(figsize=(10, 6))
plt.scatter(df["sentiment_numeric"], df["return"], alpha=0.5, color="blue")
plt.xlabel("Sentiment Score")
plt.ylabel("Forex Daily Returns (%)")
plt.title("Sentiment vs. Forex Returns")
plt.grid(True)
plt.show()

# Scatter plot: Sentiment vs. Forex Volatility
plt.figure(figsize=(10, 6))
plt.scatter(df["sentiment_numeric"], df["volatility"], alpha=0.5, color="red")
plt.xlabel("Sentiment Score")
plt.ylabel("Forex Volatility (7-day Rolling Std Dev)")
plt.title("Sentiment vs. Forex Volatility")
plt.grid(True)
plt.show()
