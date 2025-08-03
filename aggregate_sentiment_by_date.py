import pandas as pd

# Load the dataset
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/US_economic_news_predictions.csv"
df = pd.read_csv(file_path, encoding="ISO-8859-1")  # Adjust encoding if necessary

# Check the first few rows to confirm structure
print("First few rows of the dataset:")
print(df.head())

# Ensure that the dataset contains the 'date' column (adjust if the column name is different)
if 'date' not in df.columns:
    print("Error: 'date' column not found in the dataset.")
else:
    # Convert 'date' to datetime
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Convert sentiments to numeric values
    sentiment_mapping = {'negative': -1, 'neutral': 0, 'positive': 1}
    df['sentiment_numeric'] = df['predicted_sentiment'].map(sentiment_mapping)

    # Daily sentiment aggregation
    daily_sentiment = df.groupby(df['date'].dt.date)['sentiment_numeric'].mean()

    # For weekly aggregation (group by week)
    weekly_sentiment = df.groupby(df['date'].dt.to_period('W'))['sentiment_numeric'].mean()

    # Display the results for verification
    print("\nDaily Average Sentiment:")
    print(daily_sentiment.head())

    print("\nWeekly Average Sentiment:")
    print(weekly_sentiment.head())

    # Save the results to CSV files
    daily_sentiment.to_csv('daily_sentiment.csv')
    weekly_sentiment.to_csv('weekly_sentiment.csv')

    print("Daily and Weekly sentiment aggregation saved to 'daily_sentiment.csv' and 'weekly_sentiment.csv'")
