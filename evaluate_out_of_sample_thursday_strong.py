import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, accuracy_score, precision_score
import numpy as np

# Load data
df = pd.read_csv("Filtered___Aggregated_Forex_Sentiment.csv", parse_dates=['Date'])

# Define columns
RETURN_COLUMN = 'Return'
SENTIMENT_COLUMN = 'Sentiment_Score'

# Filter: Thursday-only, strong sentiment (|score| ≥ 0.3), 2011–2014 only
df = df[df['Date'].dt.year >= 2011]
df = df[df['Date'].dt.year <= 2014]
df = df[df['Date'].dt.dayofweek == 3]  # Thursday = 3
#df = df[df[SENTIMENT_COLUMN].abs() >= 0.3]
df = df.dropna(subset=[RETURN_COLUMN])

# Features and target
X = df[[SENTIMENT_COLUMN]]
y = df[RETURN_COLUMN]

# Fit regression model
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)

# Classify predicted and actual return direction
def label_direction(x): return 'positive' if x > 0.001 else 'negative' if x < -0.001 else 'neutral'
y_true = y.apply(label_direction)
y_pred = pd.Series(predictions).apply(label_direction)

# Calculate metrics
mae = mean_absolute_error(y, predictions)
r_squared = model.score(X, y)
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
correlation = np.corrcoef(df[SENTIMENT_COLUMN], df[RETURN_COLUMN])[0, 1]

# Print results
print(f"Out-of-Sample Evaluation (2011–2014):")
print(f"Number of Signals: {len(df)}")
print(f"Correlation with 5-Day Return: {correlation:.4f}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"MAE: {mae:.2f}")
print(f"R²: {r_squared:.4f}")
