import yaml
import os

def load_config(config_path='config/params.yaml'):
    """
    Loads configuration from a YAML file.
    """
    # Adjust path if running from root
    if not os.path.exists(config_path):
        # Try finding it relative to the script execution if needed, 
        # but standardizing on running from root is better.
        raise FileNotFoundError(f"Config file not found at {config_path}")
        
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config
