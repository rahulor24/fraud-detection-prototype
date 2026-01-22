import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_FILE = os.path.join(DATA_DIR, 'fraud_transactions.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')  # Optional: for saving models

# Data hyperparameters
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Random Forest Hyperparameter Grid for Tuning
# We will use RandomizedSearchCV or GridSearchCV instructions in model.py
PARAM_GRID = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False],
    'class_weight': ['balanced', None]  # Important for fraud detection (imbalanced data)
}
