import pandas as pd

# Correct the file path here
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/US_economic_news_predictions.csv"  # Adjust this path if needed

# Load the predictions CSV
df = pd.read_csv(file_path)

# Display basic analysis
print("First few rows of the predictions data:")
print(df.head())

# Count the occurrences of each sentiment label
sentiment_counts = df['predicted_sentiment'].value_counts()
print("\nSentiment Distribution:")
print(sentiment_counts)

# Check for missing values
missing_values = df.isnull().sum()
print("\nMissing Values in the Dataset:")
print(missing_values)
