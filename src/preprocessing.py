import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from src.utils import load_config

def preprocess_data(df):
    """
    Preprocesses the data: handling missing values, encoding, scaling, splitting,
    and currency conversion.
    """
    config = load_config()
    target_col = config['data']['target']
    rates = config['data']['exchange_rates']
    
    print(f"Target column: {target_col}")
    
    # 1. Currency Conversion
    if 'amount' in df.columns and 'currency' in df.columns:
        print("Converting amounts to INR...")
        # Create a map for conversion
        # Use apply or map. Map is faster if all keys exist.
        # Fallback to 1.0 if currency not found to avoid errors (or handle explicitly)
        df['amount_inr'] = df.apply(lambda row: row['amount'] * rates.get(row['currency'], 1.0), axis=1)
        # We KEEP the currency column as requested, but maybe dropping original amount is good?
        # User didn't say drop original amount, but typically we use the standardized one.
        # Let's keep original amount for now or just replace it. 
        # Plan said "Convert amount", implying replacement or new feature. 
        # Let's use 'amount_inr' as the numerical feature for amount.
        df['amount'] = df['amount_inr'] # Replace in place or use new column. Let's replace.
        df.drop(columns=['amount_inr'], inplace=True)
    
    # Drop high cardinality IDs and timestamp if not engineering features from it
    # IDs usually don't help in generalization for simple RF unless using specific techniques
    drop_cols = ['transaction_id', 'customer_id', 'merchant_id', 'device_id', 'timestamp']
    # Filter only those that exist
    drop_cols = [c for c in drop_cols if c in df.columns]
    if drop_cols:
        print(f"Dropping ID columns: {drop_cols}")
        df = df.drop(columns=drop_cols)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Identify features
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object', 'category']).columns
    
    # Define transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')) # Revert to sparse default
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Split data
    test_size = config['base']['test_size']
    random_state = config['base']['random_state']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Fit and transform
    print("Preprocessing training data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    
    print("Preprocessing test data...")
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names after one-hot encoding for SHAP
    # Numeric features keep names
    # Categorical features get expanded names
    
    new_cat_features = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)
    all_feature_names = [str(f) for f in list(numeric_features) + list(new_cat_features)]
    
    return {
        'X_train': X_train_processed,
        'X_test': X_test_processed,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'feature_names': all_feature_names,
        'X_test_df': X_test # Return original X_test df for SHAP reference/debugging if needed
    }
