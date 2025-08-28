from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer

# Cleaning: Handle missing values by replacing with the median
imputer = SimpleImputer(strategy='median')

# Apply the imputer to all numerical columns
nasa_data_imputed = pd.DataFrame(imputer.fit_transform(nasa_data), columns=nasa_data.columns)
tennessee_data_imputed = pd.DataFrame(imputer.fit_transform(tennessee_data), columns=tennessee_data.columns)
phm2009_data_imputed = pd.DataFrame(imputer.fit_transform(phm2009_data), columns=phm2009_data.columns)

# Scaling: Normalize the features (temperature, pressure, etc.) using MinMaxScaler
scaler = MinMaxScaler()

# Normalize the numerical columns
nasa_data_scaled = pd.DataFrame(scaler.fit_transform(nasa_data_imputed), columns=nasa_data.columns)
tennessee_data_scaled = pd.DataFrame(scaler.fit_transform(tennessee_data_imputed), columns=tennessee_data.columns)
phm2009_data_scaled = pd.DataFrame(scaler.fit_transform(phm2009_data_imputed), columns=phm2009_data.columns)

# Display the transformed data
print("Transformed NASA C-MAPSS Data:")
print(nasa_data_scaled.head())
