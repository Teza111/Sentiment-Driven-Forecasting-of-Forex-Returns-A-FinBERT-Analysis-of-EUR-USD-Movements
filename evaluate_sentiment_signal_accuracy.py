import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

# Load Thursday sentiment vs 5d forward return
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/thursday_sentiment_with_5d_return.csv"
df = pd.read_csv(file_path, parse_dates=["Date"])

# Label: 1 = positive return, 0 = negative or zero
df["return_direction"] = (df["5d_forward_return"] > 0).astype(int)

# Predicted label: 1 = positive sentiment, 0 = neutral/negative
df["predicted_direction"] = (df["Sentiment_Score"] > 0).astype(int)

# Accuracy
accuracy = accuracy_score(df["return_direction"], df["predicted_direction"])
conf_matrix = confusion_matrix(df["return_direction"], df["predicted_direction"])

# Output
print(f"✅ Accuracy: {accuracy * 100:.2f}%")
print("📉 Confusion Matrix:")
print(conf_matrix)
