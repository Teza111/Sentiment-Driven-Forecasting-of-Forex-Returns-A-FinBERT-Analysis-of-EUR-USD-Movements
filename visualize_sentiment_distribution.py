import pandas as pd
import matplotlib.pyplot as plt

# Load the predictions CSV
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/US_economic_news_predictions.csv"
df = pd.read_csv(file_path)

# Count the occurrences of each sentiment label
sentiment_counts = df['predicted_sentiment'].value_counts()

# Plot the sentiment distribution
plt.figure(figsize=(8, 6))
sentiment_counts.plot(kind='bar', color=['red', 'gray', 'green'])
plt.title('Sentiment Distribution in US Economic News')
plt.xlabel('Sentiment')
plt.ylabel('Frequency')
plt.xticks(rotation=0)
plt.show()
