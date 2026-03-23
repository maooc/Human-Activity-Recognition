"""
Ensemble model module with sklearn Pipeline consistency.

Key improvements for sklearn flow consistency:
1. Preserves complete pipelines (including preprocessing like StandardScaler)
2. No parameter prefix stripping - maintains sklearn's native behavior
3. Ensures training/prediction consistency across the entire pipeline
"""
import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config.config import ModelConfig


class ModelFactory:
    """
    Factory class for creating and configuring machine learning models.
    
    Creates complete sklearn Pipelines that include all necessary preprocessing steps.
    This ensures that preprocessing (like scaling) is consistently applied
    during both training and prediction phases.
    """
    
    @staticmethod
    def create_xgboost(random_state: int = 42) -> xgb.XGBClassifier:
        """Create XGBoost classifier."""
        return xgb.XGBClassifier(
            objective='multi:softmax', 
            num_class=6, 
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
    
    @staticmethod
    def create_svc(random_state: int = 42) -> SVC:
        """Create SVM classifier."""
        return SVC(probability=True, random_state=random_state)
    
    @staticmethod
    def create_logistic_regression(random_state: int = 42, max_iter: int = 1000) -> LogisticRegression:
        """Create Logistic Regression classifier with increased iteration limit."""
        return LogisticRegression(
            multi_class='auto', 
            random_state=random_state,
            max_iter=max_iter
        )
    
    @staticmethod
    def create_random_forest(random_state: int = 42) -> RandomForestClassifier:
        """Create Random Forest classifier."""
        return RandomForestClassifier(random_state=random_state)
    
    @staticmethod
    def create_pipeline(model, needs_scaling: bool = False) -> Pipeline:
        """
        Create sklearn pipeline with optional scaling.
        
        IMPORTANT: The pipeline structure is preserved throughout the entire workflow.
        This ensures that any preprocessing steps (like StandardScaler) are correctly
        applied during both training AND prediction, preventing train/serving skew.
        
        Args:
            model: The classifier to wrap
            needs_scaling (bool): Whether to add StandardScaler
            
        Returns:
            Pipeline: Configured pipeline with all necessary steps
        """
        if needs_scaling:
            return Pipeline([
                ('scaler', StandardScaler()), 
                ('classifier', model)
            ])
        else:
            return Pipeline([
                ('classifier', model)
            ])
    
    @staticmethod
    def create_base_estimator(name: str, random_state: int = 42) -> Tuple[Pipeline, bool]:
        """
        Create a base estimator pipeline with its parameter grid.
        
        Args:
            name (str): Name of the model ('xgb', 'svc', 'lr', 'rf')
            random_state (int): Random state for reproducibility
            
        Returns:
            Tuple[Pipeline, bool]: (pipeline, needs_scaling)
        """
        model_creators = {
            'xgb': (ModelFactory.create_xgboost(random_state), False),
            'svc': (ModelFactory.create_svc(random_state), True),
            'lr': (ModelFactory.create_logistic_regression(random_state), True),
            'rf': (ModelFactory.create_random_forest(random_state), False)
        }
        
        if name not in model_creators:
            raise ValueError(f"Unknown model: {name}. Available models: {list(model_creators.keys())}")
        
        model, needs_scaling = model_creators[name]
        return ModelFactory.create_pipeline(model, needs_scaling), needs_scaling


class HyperparameterOptimizer:
    """
    Handles hyperparameter optimization while preserving complete pipelines.
    
    CRITICAL: Maintains sklearn's native behavior: the complete pipeline structure,
    including all preprocessing steps, to ensure training/prediction consistency.
    No parameter prefix stripping - sklearn handles this natively.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize optimizer with configuration.
        
        Args:
            config (ModelConfig): Model configuration with parameter grids
        """
        self.config = config
        self._optimized_searches: Dict[str, RandomizedSearchCV] = {}
        self._best_pipelines: Dict[str, Pipeline] = {}
        self._best_scores: Dict[str, float] = {}
        self._best_params: Dict[str, Dict[str, Any]] = {}
    
    @property
    def best_scores(self) -> Dict[str, float]:
        """Get the best cross-validation scores for each model."""
        return self._best_scores.copy()
    
    @property
    def best_params(self) -> Dict[str, Dict[str, Any]]:
        """Get the best parameters (including pipeline prefixes)."""
        return self._best_params.copy()
    
    @property
    def best_pipelines(self) -> Dict[str, Pipeline]:
        """
        Get the complete best pipelines (including all preprocessing steps)."""
        return self._best_pipelines.copy()
    
    def optimize_model(self, name: str, pipeline: Pipeline, param_grid: Dict) -> RandomizedSearchCV:
        """
        Optimize hyperparameters for a single model.
        
        Args:
            name (str): Model name for logging
            pipeline (Pipeline): Complete model pipeline to optimize
            param_grid (Dict): Parameter grid (should include proper sklearn parameter names with prefixes)
            
        Returns:
            RandomizedSearchCV: Fitted search object
        """
        print(f"Optimizing {name}...")
        
        random_search = RandomizedSearchCV(
            pipeline, 
            param_grid,
            n_iter=self.config.n_iter,
            cv=self.config.cv_folds,
            scoring=self.config.scoring,
            n_jobs=self.config.n_jobs,
            verbose=self.config.verbose,
            random_state=self.config.search_random_state
        )
        
        return random_search
    
    def optimize_all_models(self, X_train: pd.DataFrame, y_train: np.ndarray) -> Dict[str, RandomizedSearchCV]:
        """
        Optimize hyperparameters for all models while preserving pipelines.
        
        IMPORTANT: Stores the COMPLETE pipeline, including preprocessing steps.
        This is CRITICAL for consistency - the same pipeline structure is used for training
        and prediction, ensuring no train/serving skew.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (np.ndarray): Training labels
            
        Returns:
            Dict[str, RandomizedSearchCV]: Dictionary containing search objects
        """
        model_configs = {
            'xgb': self.config.xgb_param_grid,
            'svc': self.config.svc_param_grid,
            'lr': self.config.lr_param_grid,
            'rf': self.config.rf_param_grid
        }
        
        # Optimize each model
        for name, param_grid in model_configs.items():
            pipeline, _ = ModelFactory.create_base_estimator(name)
            search = self.optimize_model(name, pipeline, param_grid)
            search.fit(X_train, y_train)
            
            # Store COMPLETE pipelines and results
            self._optimized_searches[name] = search
            self._best_pipelines[name] = search.best_estimator_
            self._best_scores[name] = search.best_score_
            self._best_params[name] = search.best_params_
            
            print(f"{name.upper()} Best Score: {search.best_score_:.4f}")
            print(f"{name.upper()} Best Params keys: {list(search.best_params_.keys())}")
        
        return self._optimized_searches
    
    def get_best_pipeline(self, name: str) -> Pipeline:
        """
        Get the fitted pipeline for a specific model.
        
        Args:
            name (str): Model name
            
        Returns:
            Pipeline: Complete fitted pipeline (including preprocessing)
        """
        if name not in self._best_pipelines:
            raise ValueError(f"Model {name} has not been optimized")
        return self._best_pipelines[name]


class EnsembleModel:
    """
    Ensemble model using sklearn's native behavior.
    
    Key fix: Uses COMPLETE pipelines in VotingClassifier to ensure
    consistent preprocessing during both training and prediction.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize ensemble model.
        
        Args:
            config (ModelConfig): Model configuration
        """
        self.config = config
        self.optimizer = HyperparameterOptimizer(config)
        self.voting_classifier: VotingClassifier = None
        self._is_fitted = False
        self._estimator_names = ['xgb', 'svc', 'lr', 'rf']
    
    def train(self, X_train: pd.DataFrame, y_train: np.ndarray) -> 'EnsembleModel':
        """
        Train the ensemble model with pipeline-preserving behavior.
        
        CRITICAL: Uses the COMPLETE pipelines from optimization,
        ensuring preprocessing steps like scaling are applied consistently.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (np.ndarray): Training labels
            
        Returns:
            EnsembleModel: Fitted ensemble model
        """
        print("Starting ensemble model training with pipeline consistency...")
        
        # Optimize hyperparameters for all models
        self.optimizer.optimize_all_models(X_train, y_train)
        
        # Get COMPLETE pipelines (including preprocessing steps preserved!)
        best_pipelines = self.optimizer.best_pipelines
        
        # Create estimators with COMPLETE pipelines in VotingClassifier
        estimators = [
            ('xgb', best_pipelines['xgb']),
            ('svc', best_pipelines['svc']),
            ('lr', best_pipelines['lr']),
            ('rf', best_pipelines['rf'])
        ]
        
        print("Creating VotingClassifier with complete pipelines...")
        self.voting_classifier = VotingClassifier(
            estimators=estimators,
            voting=self.config.voting_type,
            weights=self.config.voting_weights
        )
        
        # Fit the ensemble
        print("Training voting classifier (ensemble)...")
        self.voting_classifier.fit(X_train, y_train)
        
        self._is_fitted = True
        print("Ensemble model training completed with pipeline consistency!")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the ensemble model.
        
        Uses sklearn's native predict method, ensuring all preprocessing
        is applied consistently.
        
        Args:
            X (pd.DataFrame): Features to predict
            
        Returns:
            np.ndarray: Predictions
        """
        if not self._is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.voting_classifier.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities for X.
        
        Args:
            X (pd.DataFrame): Features to predict
            
        Returns:
            np.ndarray: Class probabilities
        """
        if not self._is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.voting_classifier.predict_proba(X)
    
    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the ensemble model.
        
        Args:
            X_test (pd.DataFrame): Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            Dict: Evaluation results
        """
        y_pred = self.predict(X_test)
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'predictions': y_pred,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        return results
    
    def get_model_scores(self) -> Dict[str, float]:
        """Get the best cross-validation scores for each model."""
        return self.optimizer.best_scores
    
    def get_model_params(self) -> Dict[str, Dict[str, Any]]:
        """Get the best parameters for each model (full pipeline parameters)."""
        return self.optimizer.best_params
    
    @property
    def is_fitted(self) -> bool:
        """Check if model is fitted."""
        return self._is_fitted