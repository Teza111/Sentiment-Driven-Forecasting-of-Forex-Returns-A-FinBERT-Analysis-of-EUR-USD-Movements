import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# Load the annotated Forex sentiment dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/sentiment_annotated_with_texts.csv"
df = pd.read_csv(file_path)

# Check dataset structure
print("📊 Dataset Structure:")
print(df.head())

# Ensure correct column names (Adjusting based on observed structure)
df = df.rename(columns={"finbert_sentiment": "sentiment", "finbert_sent_score": "sentiment_score", "text": "sentence"})

# Convert sentiment labels to numerical values (ensure they match FinBERT format)
sentiment_mapping = {"Negative": 0, "Neutral": 1, "Positive": 2}
df["label"] = df["sentiment"].map(sentiment_mapping)

# Convert to Hugging Face Dataset format
dataset = Dataset.from_pandas(df)

# Load FinBERT tokenizer
tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")

def tokenize_function(examples):
    return tokenizer(examples["sentence"], truncation=True, padding=True, max_length=512)

# Tokenize dataset
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Split dataset into training and validation sets
train_test_split = tokenized_datasets.train_test_split(test_size=0.1)
train_dataset = train_test_split["train"]
val_dataset = train_test_split["test"]

# Load pre-trained FinBERT model
model = BertForSequenceClassification.from_pretrained("ProsusAI/finbert", num_labels=3)

# Define training arguments
training_args = TrainingArguments(
    output_dir="./finbert_finetuned_forex",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    num_train_epochs=4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_steps=10,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
)

# Fine-tune FinBERT on Forex sentiment dataset
trainer.train()

# Save the fine-tuned model
model.save_pretrained("./finbert_finetuned_forex")
tokenizer.save_pretrained("./finbert_finetuned_forex")

print("✅ Fine-tuning complete! Model saved to './finbert_finetuned_forex'")
