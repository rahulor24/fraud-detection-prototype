import pandas as pd
import os
from src.utils import load_config

def load_data():
    """
    Loads data from the CSV file defined in config.
    """
    config = load_config()
    filepath = config['data']['filepath']
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"The data file {filepath} was not found.")
    
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df
