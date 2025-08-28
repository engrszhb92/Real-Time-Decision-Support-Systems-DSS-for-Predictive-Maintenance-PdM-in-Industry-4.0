# Full preprocessing pipeline: Cleaning, Scaling, Feature Engineering, and Augmentation
def preprocess_data(df):
    # Handle missing data
    imputer = SimpleImputer(strategy='median')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    
    # Scaling
    scaler = MinMaxScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_imputed), columns=df.columns)
    
    # Feature Engineering (Extracting rolling features for time-series data)
    df_features = extract_rolling_features(df_scaled)
    
    return df_features

# Example: Preprocess NASA C-MAPSS data
nasa_data_processed = preprocess_data(nasa_data)

# Handle class imbalance using SMOTE
X = nasa_data_processed.drop(columns=['Failure'])
y = nasa_data_processed['Failure']
X_resampled, y_resampled = smote.fit_resample(X, y)

print("Final Resampled Data:")
print(X_resampled.head())
print(f"Resampled class distribution:\n{y_resampled.value_counts()}")
