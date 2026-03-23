"""
Feature selection module for Human Activity Recognition.

Now using sklearn-compatible transformers from feature_transformers.py
to ensure consistency in training/prediction pipelines and proper serialization.
"""
import pandas as pd
import numpy as np
from typing import Dict
from sklearn.pipeline import Pipeline

from config.config import FeatureSelectionConfig
from src.features.feature_transformers import (
    CorrelationThreshold,
    VarianceThresholdDF,
    RFEFeatureSelector,
    create_feature_selection_pipeline
)


class FeatureSelectionPipeline:
    """
    Sklearn Pipeline wrapper for feature selection.
    
    Maintains backward compatibility while using standard sklearn Pipeline
    under the hood. This ensures:
    1. Proper serialization for model deployment
    2. Consistent behavior between fit/transform and predict
    3. Compatibility with sklearn ecosystem
    
    Follows Adapter Pattern: adapts sklearn Pipeline to existing interface.
    """
    
    def __init__(self, config: FeatureSelectionConfig):
        """
        Initialize feature selection pipeline with configuration.
        
        Args:
            config (FeatureSelectionConfig): Feature selection configuration
        """
        self.config = config
        
        # Create standard sklearn Pipeline
        self.pipeline = create_feature_selection_pipeline(config)
        
        self._is_fitted = False
    
    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> 'FeatureSelectionPipeline':
        """
        Fit all feature selectors in sequence.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (np.ndarray): Training labels
            
        Returns:
            FeatureSelectionPipeline: Fitted pipeline
        """
        print("Starting feature selection pipeline (sklearn compatible)...")
        print(f"Initial feature shape: {X_train.shape}")
        
        self.pipeline.fit(X_train, y_train)
        self._is_fitted = True
        
        print("Feature selection pipeline fitted successfully!")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data through all fitted selectors.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: Transformed features
        """
        if not self._is_fitted:
            raise ValueError("Pipeline must be fitted before transform")
        
        X_transformed = self.pipeline.transform(X)
        
        if isinstance(X, pd.DataFrame) and not isinstance(X_transformed, pd.DataFrame):
            feature_names = self.get_feature_names_out()
            X_transformed = pd.DataFrame(X_transformed, columns=feature_names, index=X.index)
        
        print(f"Final feature shape after selection: {X_transformed.shape}")
        return X_transformed
    
    def fit_transform(self, X_train: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
        """
        Fit pipeline and transform training data.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (np.ndarray): Training labels
            
        Returns:
            pd.DataFrame: Transformed training features
        """
        self.fit(X_train, y_train)
        return self.transform(X_train)
    
    def get_feature_names_out(self) -> np.ndarray:
        """
        Get output feature names after selection.
        
        Returns:
            np.ndarray: Names of selected features
        """
        if not self._is_fitted:
            raise ValueError("Pipeline must be fitted before getting feature names")
        
        return self.pipeline[-1].get_feature_names_out()
    
    def get_feature_counts(self) -> Dict[str, int]:
        """
        Get summary of features at each selection step.
        
        Returns:
            dict: Feature counts at each step
        """
        if not self._is_fitted:
            return {
                'correlated_features_removed': 0,
                'variance_features_selected': 0,
                'rfe_features_selected': 0
            }
        
        correlation_step = self.pipeline.named_steps['correlation_threshold']
        variance_step = self.pipeline.named_steps['variance_threshold']
        rfe_step = self.pipeline.named_steps['rfe_selector']
        
        return {
            'correlated_features_removed': len(correlation_step.correlated_features_),
            'variance_features_selected': len(variance_step.feature_names_out_),
            'rfe_features_selected': len(rfe_step.feature_names_out_)
        }
    
    @property
    def is_fitted(self) -> bool:
        """Check if pipeline is fitted."""
        return self._is_fitted