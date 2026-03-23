"""
Unified HAR Classifier with sklearn-compatible interface.

This module provides a unified classifier that encapsulates the entire
Human Activity Recognition pipeline (feature selection + ensemble model)
into a single sklearn-compatible interface. This ensures:
1. End-to-end sklearn compatibility with sklearn ecosystem
2. Consistent fit/predict consistency
3. Easy serialization and deployment
4. Compatibility with GridSearchCV/RandomizedSearchCV
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.pipeline import Pipeline

from config.config import Config, get_config
from src.features.feature_transformers import create_feature_selection_pipeline
from src.models.ensemble_model import EnsembleModel


class HARClassifier(BaseEstimator, ClassifierMixin):
    """
    Unified Human Activity Recognition Classifier.
    
    Encapsulates feature selection and ensemble model into a single
    sklearn-compatible classifier. This is the primary interface
    for training and prediction, prediction, prediction, prediction,
    and deployment.
    
    Follows sklearn conventions:
    - Inherits from BaseEstimator and ClassifierMixin
    - Implements fit/predict/predict_proba interface
    - Supports get_params/set_params for hyperparameter tuning
    - Proper attribute naming with trailing underscores for fitted attributes
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize HAR Classifier.
        
        Args:
            config (Optional[Config]): Configuration object. If None, uses default config.
        """
        self.config = config or get_config()
        self._feature_pipeline = None
        self._ensemble_model = None
        self.classes_ = None
        self._is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'HARClassifier':
        """
        Fit the entire HAR pipeline.
        
        Args:
            X (pd.DataFrame): Training features
            y (np.ndarray): Training labels
            
        Returns:
            HARClassifier: Fitted classifier
        """
        # Validate inputs
        X, y = check_X_y(X, y, accept_sparse=False, dtype=None, ensure_2d=True)
        
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        
        # Store classes
        self.classes_ = np.unique(y)
        
        print("=" * 60)
        print("Fitting HAR Classifier (End-to-End Pipeline)")
        print("=" * 60)
        
        # Feature selection pipeline
        print("\n[Step 1/2] Feature Selection Pipeline")
        self._feature_pipeline = create_feature_selection_pipeline(self.config.feature_selection)
        X_selected = self._feature_pipeline.fit_transform(X, y)
        
        # Ensemble model
        print("\n[Step 2/2] Ensemble Model Training")
        self._ensemble_model = EnsembleModel(self.config.model)
        self._ensemble_model.train(X_selected, y)
        
        self._is_fitted = True
        
        print("\n" + "=" * 60)
        print("HAR Classifier fitted successfully!")
        print("=" * 60)
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict activity labels for given features.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Predicted activity labels
        """
        check_is_fitted(self, '_is_fitted')
        X = check_array(X, accept_sparse=False, dtype=None, ensure_2d=True)
        
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        
        # Transform features using fitted pipeline
        X_selected = self._feature_pipeline.transform(X)
        
        # Predict with ensemble model
        return self._ensemble_model.predict(X_selected)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities for X.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Class probabilities
        """
        check_is_fitted(self, '_is_fitted')
        X = check_array(X, accept_sparse=False, dtype=None, ensure_2d=True)
        
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        
        X_selected = self._feature_pipeline.transform(X)
        return self._ensemble_model.predict_proba(X_selected)
    
    def get_feature_names_out(self) -> np.ndarray:
        """
        Get names of selected features.
        
        Returns:
            np.ndarray: Names of selected features
        """
        check_is_fitted(self, '_is_fitted')
        return self._feature_pipeline[-1].get_feature_names_out()
    
    def get_model_scores(self) -> Dict[str, float]:
        """
        Get cross-validation scores from individual models.
        
        Returns:
            Dict[str, float]: Dictionary of model scores
        """
        check_is_fitted(self, '_is_fitted')
        return self._ensemble_model.get_model_scores()
    
    @property
    def feature_pipeline(self) -> Pipeline:
        """Get the fitted feature selection pipeline."""
        check_is_fitted(self, '_is_fitted')
        return self._feature_pipeline
    
    @property
    def ensemble_model(self) -> EnsembleModel:
        """Get the fitted ensemble model."""
        check_is_fitted(self, '_is_fitted')
        return self._ensemble_model
    
    @property
    def is_fitted(self) -> bool:
        """Check if classifier is fitted."""
        return self._is_fitted


def create_har_pipeline(config: Optional[Config] = None) -> Pipeline:
    """
    Create a complete sklearn Pipeline for HAR.
    
    This function creates a Pipeline that combines feature selection and classification.
    However, due to the two-step nature of our ensemble training (needs to optimize
    hyperparameters first), this is a simplified version. For full functionality,
    use HARClassifier directly.
    
    Args:
        config (Optional[Config]): Configuration object.
    
    Returns:
        Pipeline: sklearn Pipeline for HAR
    """
    config = config or get_config()
    
    # Note: This is a simplified pipeline. The full ensemble training
    # with hyperparameter optimization is handled by HARClassifier.
    
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    
    return Pipeline([
        ('feature_selection', create_feature_selection_pipeline(config.feature_selection)),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(multi_class='auto', random_state=42))
    ])


class HARClassifierCV(BaseEstimator, ClassifierMixin):
    """
    HAR Classifier with simplified interface for sklearn model selection.
    
    This class is specifically designed to work with GridSearchCV and
    RandomizedSearchCV by providing a simpler interface that
    """
    
    def __init__(
        self,
        correlation_threshold: float = 0.8,
        variance_threshold: float = 0.04,
        rfe_n_features: int = 50,
        voting_type: str = 'soft',
        random_state: int = 42
    ):
        """
        Initialize CV-compatible HAR Classifier.
        
        Args:
            correlation_threshold (float): Correlation threshold for feature selection
            variance_threshold (float): Variance threshold for feature selection
            rfe_n_features (int): Number of features for RFE
            voting_type (str): Voting type for ensemble
            random_state (int): Random state
        """
        self.correlation_threshold = correlation_threshold
        self.variance_threshold = variance_threshold
        self.rfe_n_features = rfe_n_features
        self.voting_type = voting_type
        self.random_state = random_state
        
        self._classifier = None
        self.classes_ = None
    
    def fit(self, X, y):
        """Fit the classifier."""
        from config.config import Config, FeatureSelectionConfig, ModelConfig
        
        config = Config(
            feature_selection=FeatureSelectionConfig(
                correlation_threshold=self.correlation_threshold,
                variance_threshold=self.variance_threshold,
                rfe_n_features=self.rfe_n_features,
                rfe_random_state=self.random_state
            ),
            model=ModelConfig(
                voting_type=self.voting_type
            )
        )
        
        self._classifier = HARClassifier(config)
        self._classifier.fit(X, y)
        self.classes_ = self._classifier.classes_
        return self
    
    def predict(self, X):
        """Predict using the fitted classifier."""
        return self._classifier.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities using the fitted classifier."""
        return self._classifier.predict_proba(X)
