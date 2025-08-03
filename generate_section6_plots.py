import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load and rename columns to standard format
df = pd.read_csv("final_sentiment_returns.csv", parse_dates=["Date"])
df.rename(columns={"Date": "date", "Sentiment_Score": "sentiment"}, inplace=True)

# 6.1 Sentiment vs. 5-Day Return Line Plot
plt.figure(figsize=(12, 6))
plt.plot(df['date'], df['sentiment'], label='Sentiment (Thursday)', color='blue')
plt.plot(df['date'], df['return_5d'], label='5-Day Return (%)', color='orange')
plt.title('Sentiment vs. 5-Day EUR/USD Returns')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 6.2 Confusion Matrix
y_true = df['actual_direction']
y_pred = df['predicted_direction']
cm = confusion_matrix(y_true, y_pred, labels=['positive', 'neutral', 'negative'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Positive', 'Neutral', 'Negative'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix: Sentiment vs. 5-Day Market Direction')
plt.grid(False)
plt.tight_layout()
plt.show()

# 6.5 Sentiment Coverage by Strategy (static example)
methods = ['Thursday', 'Fixed 6-Day', 'Mon+Thu', 'Strong Only', 'Dynamic']
coverage = [152, 210, 172, 89, 105]
plt.figure(figsize=(8, 5))
plt.bar(methods, coverage, color='purple')
plt.ylabel('Matched Data Points')
plt.title('Sentiment Coverage by Strategy')
plt.grid(axis='y')
plt.tight_layout()
plt.show()

# 6.6 Rolling Accuracy Over Time
df['correct_prediction'] = (df['predicted_direction'] == df['actual_direction']).astype(int)
df['rolling_accuracy'] = df['correct_prediction'].rolling(window=30).mean()
plt.figure(figsize=(12, 6))
plt.plot(df['date'], df['rolling_accuracy'], label='30-Day Rolling Accuracy', color='teal')
plt.axhline(y=df['correct_prediction'].mean(), color='gray', linestyle='--', label='Overall Accuracy')
plt.title('Rolling Prediction Accuracy Over Time')
plt.xlabel('Date')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 6.7 Scatter Plot: Sentiment vs. Return
sns.lmplot(data=df.dropna(subset=['sentiment', 'return_5d']), x='sentiment', y='return_5d',
           aspect=1.5, scatter_kws={'alpha': 0.6})
plt.title('Sentiment vs. 5-Day EUR/USD Return with Trendline')
plt.grid(True)
plt.tight_layout()
plt.show()

# 6.8 Correlation Bar Chart
methods = ['Thursday', 'Fixed 6-Day', 'Mon+Thu']
correlations = [0.3775, 0.2965, 0.3390]
plt.figure(figsize=(8, 5))
plt.bar(methods, correlations, color='green')
plt.ylabel('Correlation with 5-Day Return')
plt.title('Correlation by Sentiment Aggregation Method')
plt.ylim(0, 0.45)
plt.grid(axis='y')
plt.tight_layout()
plt.show()
