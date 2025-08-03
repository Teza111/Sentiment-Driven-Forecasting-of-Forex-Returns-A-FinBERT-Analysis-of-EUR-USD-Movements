import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# === Load CSVs ===
# Replace with your actual saved output paths
strong_df = pd.read_csv("out_of_sample_predictions_strong.csv")
unfiltered_df = pd.read_csv("out_of_sample_predictions_unfiltered.csv")

# Add label for comparison
strong_df = strong_df.rename(columns={
    'Predicted_Return_5D': 'Predicted',
    'Actual_Return_5D': 'Actual'
})
strong_df['Set'] = 'Strong Only'

unfiltered_df = unfiltered_df.rename(columns={
    'Predicted_Return_5D': 'Predicted',
    'Actual_Return_5D': 'Actual'
})
unfiltered_df['Set'] = 'Unfiltered'

# Combine both datasets
combined_df = pd.concat([strong_df, unfiltered_df], ignore_index=True)

# === Plot ===
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=combined_df,
    x='Predicted',
    y='Actual',
    hue='Set',
    style='Set',
    s=80,
    alpha=0.8
)

# Add perfect prediction line (y = x)
min_val = combined_df[['Predicted', 'Actual']].min().min()
max_val = combined_df[['Predicted', 'Actual']].max().max()
plt.plot([min_val, max_val], [min_val, max_val], '--', color='gray', label='Perfect prediction (y = x)')

plt.xlabel('Predicted 5-Day Return (%)')
plt.ylabel('Actual 5-Day Return (%)')
plt.title('Figure 5.5 - Predicted vs. Actual 5-Day Returns (Out-of-Sample)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
