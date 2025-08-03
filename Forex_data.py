import pandas as pd

# Load the Forex data from the CSV file
file_path = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data_checked.csv"

# Load the CSV with the correct header row
forex_data = pd.read_csv(file_path, header=0)  # Try using header=0 to correctly read the column names

# Display the first few rows
print("First few rows of the Forex data:")
print(forex_data.head())

# If column names are still 'Unnamed', rename them manually
if forex_data.columns[1].startswith("Unnamed"):
    new_column_names = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']  # Adjust based on actual columns
    forex_data.columns = new_column_names

# Ensure 'Date' is in datetime format
forex_data['Date'] = pd.to_datetime(forex_data['Date'], errors='coerce')

# Save the corrected version
output_file = "C:/Users/tezav/Documents/Morteza/Thesis/Historical data/forex_data_fixed.csv"
forex_data.to_csv(output_file, index=False)

print(f"\nForex data has been saved to '{output_file}' for manual inspection.")
