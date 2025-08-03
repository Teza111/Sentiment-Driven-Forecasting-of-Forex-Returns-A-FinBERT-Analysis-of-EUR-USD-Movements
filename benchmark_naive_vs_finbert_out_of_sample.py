import pandas as pd
from sklearn.metrics import mean_absolute_error, accuracy_score

# Load your test set
df = pd.read_csv("out_of_sample_predictions_strong.csv")

# Add naive benchmarks
df['Naive_RW'] = df['Actual_Return_5D'].shift(1)
df['Naive_Mean'] = df['Actual_Return_5D'].mean()
df = df.dropna(subset=['Naive_RW'])

# Define direction label function
def classify(x):
    if x > 0.001:
        return 1
    elif x < -0.001:
        return -1
    else:
        return 0

# Apply directional labels
df['Actual_Label'] = df['Actual_Return_5D'].apply(classify)
df['Model_Label'] = df['Predicted_Return_5D'].apply(classify)
df['RW_Label'] = df['Naive_RW'].apply(classify)
df['Mean_Label'] = df['Naive_Mean'].apply(classify)

# Compute metrics
acc_model = accuracy_score(df['Actual_Label'], df['Model_Label'])
acc_rw = accuracy_score(df['Actual_Label'], df['RW_Label'])
acc_mean = accuracy_score(df['Actual_Label'], df['Mean_Label'])

mae_model = mean_absolute_error(df['Actual_Return_5D'], df['Predicted_Return_5D'])
mae_rw = mean_absolute_error(df['Actual_Return_5D'], df['Naive_RW'])
mae_mean = mean_absolute_error(df['Actual_Return_5D'], df['Naive_Mean'])

# Print results
print("Model: FinBERT Regression")
print(f"  Accuracy: {acc_model:.2f}")
print(f"  MAE: {mae_model:.4f}")
print("Model: Naive - Random Walk")
print(f"  Accuracy: {acc_rw:.2f}")
print(f"  MAE: {mae_rw:.4f}")
print("Model: Naive - Historical Average")
print(f"  Accuracy: {acc_mean:.2f}")
print(f"  MAE: {mae_mean:.4f}")
