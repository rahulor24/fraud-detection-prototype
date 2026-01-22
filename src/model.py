from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score, precision_recall_curve
from src.utils import load_config
import numpy as np

class FraudClassifier:
    def __init__(self):
        self.model = None
        self.best_params = None
        self.best_threshold = 0.5
        config = load_config()
        self.random_state = config['base']['random_state']
        self.param_grid = config['model']['param_grid']
        self.n_iter = config['model']['tuning_iterations']
        self.n_splits = config['base']['stratified_cv_splits']

    def tune_model(self, X_train, y_train):
        """
        Tunes the Random Forest model hyperparameters using RandomizedSearchCV with StratifiedKFold.
        """
        rf = RandomForestClassifier(random_state=self.random_state)
        scorer = make_scorer(f1_score)
        
        cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        print(f"Starting hyperparameter tuning (RandomizedSearchCV with {self.n_splits}-fold StratifiedCV)...")
        
        search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=self.param_grid,
            n_iter=self.n_iter,
            scoring=scorer,
            cv=cv,
            n_jobs=-1,
            verbose=1,
            random_state=self.random_state
        )
            
        search.fit(X_train, y_train)
        
        self.best_params = search.best_params_
        self.model = search.best_estimator_
        
        print(f"Best parameters found: {self.best_params}")
        print(f"Best F1 score from CV: {search.best_score_:.4f}")
        
        return self.model

    def optimize_threshold(self, X, y):
        """
        Finds the optimal threshold that maximizes the F1 score on the provided set (usually validation or train).
        """
        print("Optimizing decision threshold...")
        y_probs = self.model.predict_proba(X)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y, y_probs)
        
        # Calculate F1 for each threshold
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
        
        # Handle NaN values usually at the edges
        f1_scores = np.nan_to_num(f1_scores)
        
        # Find index of max F1
        best_idx = np.argmax(f1_scores)
        self.best_threshold = thresholds[best_idx]
        best_f1 = f1_scores[best_idx]
        
        print(f"Optimal Threshold: {self.best_threshold:.4f}, Best F1 at Threshold: {best_f1:.4f}")
        return self.best_threshold

    def train(self, X_train, y_train, params=None):
        """
        Trains the model with specific parameters or defaults.
        """
        if params:
            self.model = RandomForestClassifier(**params, random_state=self.random_state)
        elif self.model is None:
             self.model = RandomForestClassifier(random_state=self.random_state)
             
        self.model.fit(X_train, y_train)
        return self.model
    
    def predict(self, X):
        """
        Predicts using the optimized threshold.
        """
        y_probs = self.model.predict_proba(X)[:, 1]
        return (y_probs >= self.best_threshold).astype(int)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)
