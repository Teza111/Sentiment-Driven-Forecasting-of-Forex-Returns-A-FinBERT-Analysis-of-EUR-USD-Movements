import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load the filtered EUR/USD news dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_related_news.csv"
df = pd.read_csv(file_path)

# Load the fine-tuned FinBERT model and tokenizer
model_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/finbert_finetuned"
model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained(model_path)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Tokenize the news text
text_column = df["text"].tolist()
batch_size = 4  # Lower batch size to avoid memory issues

predicted_sentiments = []

# Process text in batches
for i in range(0, len(text_column), batch_size):
    batch_texts = text_column[i:i + batch_size]
    inputs = tokenizer(batch_texts, truncation=True, padding=True, max_length=512, return_tensors="pt")

    # Move inputs to device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # Get predicted sentiment labels
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)

    # Map predictions back to sentiment labels (0: negative, 1: neutral, 2: positive)
    sentiment_labels = {0: "negative", 1: "neutral", 2: "positive"}
    predicted_sentiments.extend([sentiment_labels[pred.item()] for pred in predictions])

# Add sentiment predictions to DataFrame
df["predicted_sentiment"] = predicted_sentiments

# Save the results
output_file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/eurusd_sentiment_predictions.csv"
df.to_csv(output_file_path, index=False)

print(f"Sentiment analysis completed. Results saved to: {output_file_path}")
