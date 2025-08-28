# Example: Extracting rolling features (mean, std, etc.) for time-series data
def extract_rolling_features(df, window_size=5):
    # Rolling mean and standard deviation as features
    df['rolling_mean'] = df['Temperature'].rolling(window=window_size).mean()
    df['rolling_std'] = df['Temperature'].rolling(window=window_size).std()
    
    # Fill missing values created by rolling window
    df.fillna(method='bfill', inplace=True)
    
    return df

# Applying rolling feature extraction to the NASA C-MAPSS dataset
nasa_data_features = extract_rolling_features(nasa_data_scaled)

# Display the new features
print("NASA C-MAPSS Data with Rolling Features:")
print(nasa_data_features.head())
