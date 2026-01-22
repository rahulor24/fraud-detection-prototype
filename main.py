from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import FraudClassifier
from src.evaluation import evaluate_model, explain_with_shap
import sys

def main():
    print("Starting Fraud Detection System (Refined)...")
    
    # 1. Load Data
    try:
        df = load_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)
        
    # 2. Preprocess Data
    print("Preprocessing data...")
    # This step now handles 'fraud_flag' and uses 'params.yaml'
    data_dict = preprocess_data(df)
    
    X_train = data_dict['X_train']
    X_test = data_dict['X_test']
    y_train = data_dict['y_train']
    y_test = data_dict['y_test']
    feature_names = data_dict['feature_names']
    
    print(f"\nTraining set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    
    # 3. Model Training & Tuning
    model = FraudClassifier()
    
    # Using RandomizedSearchCV with StratifiedKFold
    print("Tuning model hyperparameters...")
    # tune_model updates the internal self.model
    model.tune_model(X_train, y_train) 
    
    # 4. Optimize Threshold
    # Optimize on training set (or validation set if we had one separate). 
    # Using training set here as proxy for "available labeled data".
    print("Optimizing threshold on training data...")
    model.optimize_threshold(X_train, y_train)
    
    # 5. Evaluation
    print("Evaluating on Training Set...")
    evaluate_model(model, X_train, y_train, dataset_name="Train")
    
    print("Evaluating on Test Set (using optimized threshold)...")
    evaluate_model(model, X_test, y_test, dataset_name="Test")
    
    # 6. SHAP Explainability
    print("Generating explanations...")
    # explain_with_shap expects the wrapper model to access the underlying sklearn model
    explain_with_shap(model, X_test, feature_names=feature_names)
    
    print("\nProcess completed successfully.")

if __name__ == "__main__":
    main()
