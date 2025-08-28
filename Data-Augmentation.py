from imblearn.over_sampling import SMOTE

# Assume 'Failure' is the target column in the dataset
X = nasa_data_features.drop(columns=['Failure'])
y = nasa_data_features['Failure']

# Handle class imbalance using SMOTE (Synthetic Minority Over-sampling Technique)
smote = SMOTE(sampling_strategy='auto', random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Show the resampled data distribution
print("Resampled Class Distribution (SMOTE Applied):")
print(y_resampled.value_counts())
