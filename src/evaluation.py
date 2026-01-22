from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import pandas as pd # missing import added

def evaluate_model(model, X, y, dataset_name="Test"):
    """
    Evaluates the model on the given dataset and prints metrics.
    Uses the model's predict method which should already respect the optimized threshold.
    """
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
    
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    auc = roc_auc_score(y, y_prob) if y_prob is not None else None
    
    print(f"\n--- {dataset_name} Performance ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    if auc:
        print(f"ROC AUC:   {auc:.4f}")
        
    print("\nClassification Report:")
    print(classification_report(y, y_pred))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    # Simple print of CM, plotting can be done if GUI/Notebook enviroment, 
    # but for script execution print is safer.
    print(cm)
    
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'roc_auc': auc
    }

def explain_with_shap(model_wrapper, X_test, feature_names=None):
    """
    Generates SHAP summary plot for the model.
    """
    print("\n--- Generating SHAP Explanations ---")
    try:
        # For TreeExplainer we need the underlying sklearn model, not our wrapper class
        if hasattr(model_wrapper, 'model'):
            model = model_wrapper.model
        else:
            model = model_wrapper
        
        # Use TreeExplainer for Random Forest (fast and exact)
        explainer = shap.TreeExplainer(model)
        
        # Calculate Shap values - using a subset of test data to speed up if large
        # MAX_SHAP_SAMPLES = 500
        if X_test.shape[0] > 500:
            X_shap = X_test[:500] 
        else:
            X_shap = X_test
            
        print(f"Calculating SHAP values for {X_shap.shape[0]} samples...")
        shap_values = explainer.shap_values(X_shap)
        
        # For binary classification, shap_values is a list of arrays [class0, class1]
        # We are interested in class 1 (Fraud)
        if isinstance(shap_values, list):
             shap_values_fraud = shap_values[1]
        else:
             shap_values_fraud = shap_values

        print("SHAP Summary Plot generated (saved to 'shap_summary.png').")
        plt.figure()
        # Debug info
        print(f"shap_values shape: {shap_values_fraud.shape}")
        print(f"X_shap shape: {X_shap.shape}")
        
        if feature_names:
            print(f"feature_names length: {len(feature_names)}")
            print(f"First 5 feature names: {feature_names[:5]}")
        
        shap.summary_plot(shap_values_fraud, X_shap, feature_names=feature_names, show=False)
        plt.savefig('shap_summary.png', bbox_inches='tight')
        plt.close()
        
        # Local interpretation example (first instance in the subset)
        print("Feature importance for the first sample in test set:")
        print(" (See 'shap_summary.png' for global feature importance)")
        
        # We can print top features for the first sample
        # simple text representation
        import numpy as np
        # Ensure dense for mean calculation if needed, though numpy handles sparse mostly
        vals = np.abs(shap_values_fraud).mean(0)
        
        if feature_names:
            feature_importance = pd.DataFrame(list(zip(feature_names, vals)),
                                              columns=['col_name','feature_importance_vals'])
            feature_importance.sort_values(by=['feature_importance_vals'],
                                           ascending=False, inplace=True)
            print(feature_importance.head(10))
        else:
            print("Feature names not provided, cannot print detailed list.")

    except Exception as e:
        print(f"SHAP Error: {e}")
        import traceback
        traceback.print_exc()
