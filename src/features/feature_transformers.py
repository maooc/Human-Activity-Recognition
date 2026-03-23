"""
Sklearn-compatible feature transformers for Human Activity Recognition.

Implements sklearn BaseEstimator/TransformerMixin interface to ensure
consistency in training/prediction pipelines and proper serialization.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Set, List
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold, RFE
from sklearn.ensemble import RandomForestClassifier

from config.config import FeatureSelectionConfig


class CorrelationThreshold(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that removes highly correlated features.
    
    Follows sklearn API conventions: inherits from BaseEstimator and TransformerMixin.
    Ensures consistent behavior between fit/transform and proper serialization.
    """
    
    def __init__(self, threshold: float = 0.8):
        """
        Initialize correlation threshold transformer.
        
        Args:
            threshold (float): Correlation threshold above which features are removed
        """
        self.threshold = threshold
        self.correlated_features_: Set[str] = set()
        self.feature_names_in_: np.ndarray = None
        
    def fit(self, X: pd.DataFrame, y: np.ndarray = None) -> 'CorrelationThreshold':
        """
        Identify highly correlated features in training data.
        
        Args:
            X (pd.DataFrame): Training features
            y (np.ndarray): Not used, included for sklearn compatibility
            
        Returns:
            CorrelationThreshold: Fitted transformer
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(X.columns)
            correlation_matrix = X.corr()
        else:
            self.feature_names_in_ = np.arange(X.shape[1])
            correlation_matrix = pd.DataFrame(X).corr()
        
        self.correlated_features_ = set()
        for i in range(len(correlation_matrix.columns)):
            for j in range(i):
                if abs(correlation_matrix.iloc[i, j]) > self.threshold:
                    colname = correlation_matrix.columns[i]
                    self.correlated_features_.add(str(colname))
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Remove highly correlated features from data.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: Features with correlated features removed
        """
        if isinstance(X, pd.DataFrame):
            cols_to_drop = [col for col in X.columns if col in self.correlated_features_]
            X_transformed = X.drop(columns=cols_to_drop)
        else:
            indices_to_keep = [i for i, name in enumerate(self.feature_names_in_) 
                             if str(name) not in self.correlated_features_]
            X_transformed = X[:, indices_to_keep]
        
        return X_transformed
    
    def get_feature_names_out(self, input_features: List[str] = None) -> np.ndarray:
        """
        Get output feature names for transformation.
        
        Args:
            input_features (List[str]): Input feature names
            
        Returns:
            np.ndarray: Output feature names
        """
        if input_features is None:
            input_features = self.feature_names_in_
        
        return np.array([name for name in input_features 
                        if str(name) not in self.correlated_features_])


class VarianceThresholdDF(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that removes low-variance features.
    
    Wraps sklearn's VarianceThreshold while preserving DataFrame structure.
    """
    
    def __init__(self, threshold: float = 0.04):
        """
        Initialize variance threshold transformer.
        
        Args:
            threshold (float): Variance threshold below which features are removed
        """
        self.threshold = threshold
        self.selector = VarianceThreshold(threshold=threshold)
        self.feature_names_in_: np.ndarray = None
        self.feature_names_out_: np.ndarray = None
        
    def fit(self, X: pd.DataFrame, y: np.ndarray = None) -> 'VarianceThresholdDF':
        """
        Fit variance selector on training data.
        
        Args:
            X (pd.DataFrame): Training features
            y (np.ndarray): Not used, included for sklearn compatibility
            
        Returns:
            VarianceThresholdDF: Fitted transformer
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(X.columns)
        else:
            self.feature_names_in_ = np.arange(X.shape[1])
        
        self.selector.fit(X)
        self.feature_names_out_ = self.feature_names_in_[self.selector.get_support()]
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by removing low-variance features.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: Features with low-variance features removed
        """
        X_transformed = self.selector.transform(X)
        
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(X_transformed, columns=self.feature_names_out_, index=X.index)
        return X_transformed
    
    def get_feature_names_out(self, input_features: List[str] = None) -> np.ndarray:
        """
        Get output feature names for transformation.
        
        Args:
            input_features (List[str]): Input feature names
            
        Returns:
            np.ndarray: Output feature names
        """
        return self.feature_names_out_


class RFEFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible RFE feature selector using RandomForest estimator.
    
    Properly handles DataFrame input/output and follows sklearn conventions.
    """
    
    def __init__(self, n_features: int = 50, random_state: int = 42):
        """
        Initialize RFE feature selector.
        
        Args:
            n_features (int): Number of features to select
            random_state (int): Random state for reproducibility
        """
        self.n_features = n_features
        self.random_state = random_state
        self.estimator = RandomForestClassifier(random_state=random_state, n_jobs=-1)
        self.selector = RFE(self.estimator, n_features_to_select=n_features)
        self.feature_names_in_: np.ndarray = None
        self.feature_names_out_: np.ndarray = None
        
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'RFEFeatureSelector':
        """
        Fit RFE selector on training data.
        
        Args:
            X (pd.DataFrame): Training features
            y (np.ndarray): Training labels
            
        Returns:
            RFEFeatureSelector: Fitted transformer
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(X.columns)
        else:
            self.feature_names_in_ = np.arange(X.shape[1])
        
        self.selector.fit(X, y)
        self.feature_names_out_ = self.feature_names_in_[self.selector.get_support()]
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using RFE selection.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: RFE-selected features
        """
        X_transformed = self.selector.transform(X)
        
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(X_transformed, columns=self.feature_names_out_, index=X.index)
        return X_transformed
    
    def get_feature_names_out(self, input_features: List[str] = None) -> np.ndarray:
        """
        Get output feature names for transformation.
        
        Args:
            input_features (List[str]): Input feature names
            
        Returns:
            np.ndarray: Output feature names
        """
        return self.feature_names_out_


def create_feature_selection_pipeline(config: FeatureSelectionConfig) -> 'Pipeline':
    """
    Create a standard sklearn Pipeline for feature selection.
    
    This ensures the entire feature selection process is:
    1. Serializable with pickle/joblib
    2. Consistent between fit/transform and predict
    3. Compatible with sklearn GridSearchCV/RandomizedSearchCV
    
    Args:
        config (FeatureSelectionConfig): Feature selection configuration
        
    Returns:
        Pipeline: Sklearn pipeline containing all feature selection steps
    """
    from sklearn.pipeline import Pipeline
    
    return Pipeline([
        ('correlation_threshold', CorrelationThreshold(
            threshold=config.correlation_threshold
        )),
        ('variance_threshold', VarianceThresholdDF(
            threshold=config.variance_threshold
        )),
        ('rfe_selector', RFEFeatureSelector(
            n_features=config.rfe_n_features,
            random_state=config.rfe_random_state
        ))
    ])
