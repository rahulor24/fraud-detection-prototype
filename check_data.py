from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.utils import load_config
import pandas as pd
import numpy as np

try:
    print("Loading data...")
    df = load_data()
    config = load_config()
    target_col = config['data']['target']
    
    print(f"Target column: {target_col}")
    print(f"Target dtype: {df[target_col].dtype}")
    print(f"Target unique values: {df[target_col].unique()}")
    
    print("Preprocessing...")
    data_dict = preprocess_data(df)
    X_train = data_dict['X_train']
    y_train = data_dict['y_train']
    
    print(f"X_train type: {type(X_train)}")
    if hasattr(X_train, 'dtype'):
        print(f"X_train dtype: {X_train.dtype}")
    elif hasattr(X_train, 'dtypes'): # DataFrame
        print("X_train is DataFrame")
    elif isinstance(X_train, np.ndarray):
         print(f"X_train is numpy array with dtype {X_train.dtype}")
    else: # Sparse
         print(f"X_train is {type(X_train)}")
         if hasattr(X_train, 'dtype'):
              print(f"Sparse matrix dtype: {X_train.dtype}")

    print(f"y_train dtype: {y_train.dtype}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
