import pandas as pd

# Load the datasets
nasa_data = pd.read_csv('NASA_C-MAPSS.csv')  # Replace with actual file path
tennessee_data = pd.read_csv('Tennessee_Eastman_Process.csv')  # Replace with actual file path
phm2009_data = pd.read_csv('PHM_2009.csv')  # Replace with actual file path

# Display first few rows to understand the structure of the datasets
print("NASA C-MAPSS Data Preview:")
print(nasa_data.head())
print("\nTennessee Eastman Process Data Preview:")
print(tennessee_data.head())
print("\nPHM 2009 Data Preview:")
print(phm2009_data.head())
