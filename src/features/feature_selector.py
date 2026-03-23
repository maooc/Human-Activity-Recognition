import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Set, List, Optional, Union
from scipy import sparse
from scipy.sparse import issparse, csr_matrix, csc_matrix

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import VarianceThreshold, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from config.config import FeatureSelectionConfig


def _is_sparse(X) -> bool:
    """Check if input is a sparse matrix."""
    return issparse(X)


def _ensure_sparse_format(X, format: str = 'csr') -> Union[csr_matrix, csc_matrix]:
    """
    Ensure sparse matrix is in specified format.
    
    Args:
        X: Input sparse matrix
        format: 'csr' for row-based, 'csc' for column-based
        
    Returns:
        Sparse matrix in specified format
    """
    if not issparse(X):
        X = csr_matrix(X)
    
    if format == 'csr':
        return X.tocsr() if not isinstance(X, csr_matrix) else X
    elif format == 'csc':
        return X.tocsc() if not isinstance(X, csc_matrix) else X
    return X


def _select_columns_sparse(X, columns_mask: np.ndarray) -> Union[csr_matrix, np.ndarray]:
    """
    Select columns from sparse matrix efficiently without converting to dense.
    
    Args:
        X: Input sparse matrix
        columns_mask: Boolean mask for columns to select
        
    Returns:
        Sparse matrix with selected columns
    """
    if not issparse(X):
        return X[:, columns_mask]
    
    X_csc = _ensure_sparse_format(X, 'csc')
    return X_csc[:, columns_mask]


class BaseFeatureSelector(BaseEstimator, TransformerMixin, ABC):
    """
    Abstract base class for feature selection strategies.
    
    Fully compatible with sklearn's TransformerMixin and BaseEstimator.
    Supports both dense (DataFrame/ndarray) and sparse matrix inputs.
    
    Key improvements for sparse matrix support:
    - Accepts both sparse and dense inputs
    - Preserves sparsity through transformations
    - Uses efficient column selection for sparse matrices
    """
    
    @abstractmethod
    def _fit(self, X, y: Optional[np.ndarray] = None, feature_names: Optional[List[str]] = None) -> 'BaseFeatureSelector':
        """Internal fit method to be implemented by subclasses."""
        pass
    
    @abstractmethod
    def _get_selected_features(self) -> List[str]:
        """Return list of selected feature names."""
        pass
    
    @abstractmethod
    def _get_selected_mask(self) -> np.ndarray:
        """Return boolean mask for selected features."""
        pass
    
    def fit(self, X, y: Optional[np.ndarray] = None) -> 'BaseFeatureSelector':
        """
        Fit the feature selector on training data.
        
        Args:
            X: Training features (DataFrame, ndarray, or sparse matrix)
            y: Training labels (optional for some selectors)
            
        Returns:
            BaseFeatureSelector: Fitted selector
        """
        self._validate_input(X)
        self._n_features_in_ = X.shape[1]
        self._is_sparse_input = _is_sparse(X)
        
        if hasattr(X, 'columns'):
            self._feature_names_in_ = np.array(X.columns.tolist())
            feature_names = X.columns.tolist()
        else:
            self._feature_names_in_ = np.array([f'feature_{i}' for i in range(X.shape[1])])
            feature_names = self._feature_names_in_.tolist()
        
        return self._fit(X, y, feature_names)
    
    def transform(self, X):
        """
        Transform data using fitted selector.
        
        Preserves sparsity: if input is sparse, output is sparse.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features (same type as input)
        """
        check_is_fitted(self, '_n_features_in_')
        self._validate_transform_input(X)
        
        selected_mask = self._get_selected_mask()
        
        if _is_sparse(X):
            return _select_columns_sparse(X, selected_mask)
        elif hasattr(X, 'columns'):
            selected_features = self._get_selected_features()
            return X[selected_features].copy()
        else:
            return X[:, selected_mask]
    
    def fit_transform(self, X, y: Optional[np.ndarray] = None):
        """Fit and transform training data in one step."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        """Get output feature names for transformation."""
        check_is_fitted(self, '_n_features_in_')
        return np.array(self._get_selected_features())
    
    def _validate_input(self, X) -> None:
        """Validate input data."""
        if not (hasattr(X, 'shape') or hasattr(X, 'iloc')):
            raise TypeError("Input must be a pandas DataFrame, numpy array, or sparse matrix")
        
        if hasattr(X, 'isnull') and hasattr(X, 'any'):
            if X.isnull().any().any():
                raise ValueError("Input contains missing values")
    
    def _validate_transform_input(self, X) -> None:
        """Validate transform input matches training data."""
        if X.shape[1] != self._n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {self.__class__.__name__} "
                f"is expecting {self._n_features_in_} features as input."
            )


class CorrelationSelector(BaseFeatureSelector):
    """
    Removes highly correlated features using correlation matrix analysis.
    
    Note: Correlation analysis requires dense data. For sparse inputs,
    the selector will convert to dense for correlation computation only,
    but will preserve sparsity in transform().
    
    For very high-dimensional sparse data, consider skipping this selector
    or using skip_if_sparse=True to avoid memory issues.
    """
    
    def __init__(self, threshold: float = 0.8, skip_if_sparse: bool = False):
        """
        Initialize correlation selector.
        
        Args:
            threshold (float): Correlation threshold above which features are considered correlated
            skip_if_sparse (bool): If True, skip correlation analysis for sparse inputs
        """
        self.threshold = threshold
        self.skip_if_sparse = skip_if_sparse
        self.correlated_features_: Set[str] = set()
        self._selected_features: List[str] = []
        self._selected_mask: np.ndarray = None
    
    def _fit(self, X, y: Optional[np.ndarray] = None, feature_names: Optional[List[str]] = None) -> 'CorrelationSelector':
        """
        Identify highly correlated features in training data.
        
        Args:
            X: Training features
            y: Not used for correlation analysis
            feature_names: List of feature names
            
        Returns:
            CorrelationSelector: Fitted selector
        """
        self._selected_features = list(feature_names)
        self._selected_mask = np.ones(len(feature_names), dtype=bool)
        
        if self.skip_if_sparse and _is_sparse(X):
            print("CorrelationSelector: Skipping correlation analysis for sparse input")
            return self
        
        X_dense = X.toarray() if _is_sparse(X) else X
        if hasattr(X_dense, 'values'):
            X_dense = X_dense.values
        
        if X_dense.shape[1] > 1000:
            print(f"CorrelationSelector: Warning - computing correlation for {X_dense.shape[1]} features may be memory-intensive")
        
        correlation_matrix = np.corrcoef(X_dense, rowvar=False)
        
        self.correlated_features_ = set()
        for i in range(len(feature_names)):
            for j in range(i):
                if abs(correlation_matrix[i, j]) > self.threshold:
                    self.correlated_features_.add(feature_names[i])
                    break
        
        self._selected_features = [
            col for col in feature_names if col not in self.correlated_features_
        ]
        self._selected_mask = np.array([col not in self.correlated_features_ for col in feature_names])
        
        print(f"CorrelationSelector: Identified {len(self.correlated_features_)} highly correlated features")
        return self
    
    def _get_selected_features(self) -> List[str]:
        """Return list of selected feature names."""
        return self._selected_features
    
    def _get_selected_mask(self) -> np.ndarray:
        """Return boolean mask for selected features."""
        return self._selected_mask
    
    def get_correlated_features(self) -> Set[str]:
        """Get the set of correlated features that were removed."""
        check_is_fitted(self, '_selected_features')
        return self.correlated_features_.copy()


class VarianceSelector(BaseFeatureSelector):
    """
    Removes low-variance features using VarianceThreshold.
    
    Fully supports sparse matrices - uses sklearn's VarianceThreshold
    which natively handles sparse inputs.
    """
    
    def __init__(self, threshold: float = 0.04):
        """
        Initialize variance selector.
        
        Args:
            threshold (float): Variance threshold below which features are removed
        """
        self.threshold = threshold
        self._selector = None
        self._selected_features: List[str] = []
        self._selected_mask: np.ndarray = None
    
    def _fit(self, X, y: Optional[np.ndarray] = None, feature_names: Optional[List[str]] = None) -> 'VarianceSelector':
        """
        Fit variance selector on training data.
        
        Args:
            X: Training features
            y: Not used for variance analysis
            feature_names: List of feature names
            
        Returns:
            VarianceSelector: Fitted selector
        """
        self._selector = VarianceThreshold(threshold=self.threshold)
        
        if _is_sparse(X):
            self._selector.fit(X)
        elif hasattr(X, 'values'):
            self._selector.fit(X.values)
        else:
            self._selector.fit(X)
        
        self._selected_mask = self._selector.get_support()
        self._selected_features = [feature_names[i] for i in range(len(feature_names)) if self._selected_mask[i]]
        
        n_selected = len(self._selected_features)
        n_total = len(feature_names)
        print(f"VarianceSelector: Selected {n_selected} features out of {n_total}")
        
        return self
    
    def _get_selected_features(self) -> List[str]:
        """Return list of selected feature names."""
        return self._selected_features
    
    def _get_selected_mask(self) -> np.ndarray:
        """Return boolean mask for selected features."""
        return self._selected_mask
    
    def transform(self, X):
        """
        Transform data by removing low-variance features.
        
        Preserves sparsity through sklearn's VarianceThreshold.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features (same sparsity as input)
        """
        check_is_fitted(self, '_selector')
        self._validate_transform_input(X)
        
        if _is_sparse(X):
            X_transformed = self._selector.transform(X)
            return X_transformed
        elif hasattr(X, 'columns'):
            X_transformed = self._selector.transform(X.values if hasattr(X, 'values') else X)
            return pd.DataFrame(X_transformed, columns=self._selected_features, index=X.index)
        else:
            return self._selector.transform(X)


class RFESelector(BaseFeatureSelector):
    """
    Recursive Feature Elimination using RandomForest estimator.
    
    Supports sparse matrices - RandomForestClassifier can handle sparse inputs.
    """
    
    def __init__(self, n_features: int = 50, random_state: int = 42, 
                 estimator: Optional[object] = None):
        """
        Initialize RFE selector.
        
        Args:
            n_features (int): Number of features to select
            random_state (int): Random state for reproducibility
            estimator: Custom estimator for RFE (default: RandomForestClassifier)
        """
        self.n_features = n_features
        self.random_state = random_state
        self.estimator = estimator
        
        self._rfe = None
        self._selected_features: List[str] = []
        self._selected_mask: np.ndarray = None
    
    def _fit(self, X, y: Optional[np.ndarray] = None, feature_names: Optional[List[str]] = None) -> 'RFESelector':
        """
        Fit RFE selector on training data.
        
        Args:
            X: Training features
            y: Training labels (required for RFE)
            feature_names: List of feature names
            
        Returns:
            RFESelector: Fitted selector
        """
        if y is None:
            raise ValueError("RFESelector requires y (labels) for fitting")
        
        if self.estimator is None:
            base_estimator = RandomForestClassifier(
                random_state=self.random_state, 
                n_jobs=-1
            )
        else:
            base_estimator = clone(self.estimator)
        
        self._rfe = RFE(base_estimator, n_features_to_select=self.n_features)
        
        if _is_sparse(X):
            self._rfe.fit(X, y)
        elif hasattr(X, 'values'):
            self._rfe.fit(X.values, y)
        else:
            self._rfe.fit(X, y)
        
        self._selected_mask = self._rfe.get_support()
        self._selected_features = [feature_names[i] for i in range(len(feature_names)) if self._selected_mask[i]]
        
        print(f"RFESelector: Selected {len(self._selected_features)} features using RFE")
        return self
    
    def _get_selected_features(self) -> List[str]:
        """Return list of selected feature names."""
        return self._selected_features
    
    def _get_selected_mask(self) -> np.ndarray:
        """Return boolean mask for selected features."""
        return self._selected_mask
    
    def transform(self, X):
        """
        Transform data using RFE selection.
        
        Preserves sparsity through sklearn's RFE.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features (same sparsity as input)
        """
        check_is_fitted(self, '_rfe')
        self._validate_transform_input(X)
        
        if _is_sparse(X):
            return self._rfe.transform(X)
        elif hasattr(X, 'columns'):
            X_transformed = self._rfe.transform(X.values if hasattr(X, 'values') else X)
            return pd.DataFrame(X_transformed, columns=self._selected_features, index=X.index)
        else:
            return self._rfe.transform(X)
    
    def get_ranking(self) -> np.ndarray:
        """Get feature ranking (1 = best)."""
        check_is_fitted(self, '_rfe')
        return self._rfe.ranking_


class FeatureSelectionPipeline(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible Pipeline that chains multiple feature selectors together.
    
    This is a fully sklearn-compatible transformer that can be used within
    sklearn Pipelines and hyperparameter tuning workflows.
    
    Key features:
    - Implements fit/transform interface
    - Supports get_feature_names_out()
    - Can be cloned with sklearn.clone()
    - Works with sklearn's Pipeline and GridSearchCV
    - Preserves sparsity through all transformations
    """
    
    def __init__(self, 
                 correlation_threshold: float = 0.8,
                 variance_threshold: float = 0.04,
                 rfe_n_features: int = 50,
                 rfe_random_state: int = 42,
                 skip_correlation_if_sparse: bool = True):
        """
        Initialize feature selection pipeline.
        
        Args:
            correlation_threshold (float): Threshold for correlation-based removal
            variance_threshold (float): Threshold for variance-based removal
            rfe_n_features (int): Number of features to select with RFE
            rfe_random_state (int): Random state for RFE estimator
            skip_correlation_if_sparse (bool): Skip correlation analysis for sparse inputs
        """
        self.correlation_threshold = correlation_threshold
        self.variance_threshold = variance_threshold
        self.rfe_n_features = rfe_n_features
        self.rfe_random_state = rfe_random_state
        self.skip_correlation_if_sparse = skip_correlation_if_sparse
        
        self._selectors: List[BaseFeatureSelector] = []
        self._n_features_in_: int = 0
        self._feature_names_in_: np.ndarray = None
        self._is_sparse_input: bool = False
    
    @classmethod
    def from_config(cls, config: FeatureSelectionConfig, sparse_mode: bool = False) -> 'FeatureSelectionPipeline':
        """
        Create pipeline from configuration object.
        
        Args:
            config (FeatureSelectionConfig): Configuration object
            sparse_mode (bool): If True, optimize for sparse data
            
        Returns:
            FeatureSelectionPipeline: Configured pipeline
        """
        return cls(
            correlation_threshold=config.correlation_threshold,
            variance_threshold=config.variance_threshold,
            rfe_n_features=config.rfe_n_features,
            rfe_random_state=config.rfe_random_state,
            skip_correlation_if_sparse=sparse_mode
        )
    
    def fit(self, X, y: Optional[np.ndarray] = None) -> 'FeatureSelectionPipeline':
        """
        Fit all feature selectors in sequence.
        
        Args:
            X: Training features (DataFrame, ndarray, or sparse matrix)
            y: Training labels
            
        Returns:
            FeatureSelectionPipeline: Fitted pipeline
        """
        print("Starting feature selection pipeline...")
        print(f"Initial feature shape: {X.shape}")
        
        self._n_features_in_ = X.shape[1]
        self._is_sparse_input = _is_sparse(X)
        
        if hasattr(X, 'columns'):
            self._feature_names_in_ = np.array(X.columns.tolist())
        else:
            self._feature_names_in_ = np.array([f'feature_{i}' for i in range(X.shape[1])])
        
        self._selectors = [
            CorrelationSelector(
                threshold=self.correlation_threshold,
                skip_if_sparse=self.skip_correlation_if_sparse
            ),
            VarianceSelector(threshold=self.variance_threshold),
            RFESelector(n_features=self.rfe_n_features, random_state=self.rfe_random_state)
        ]
        
        X_temp = X
        for selector in self._selectors:
            if isinstance(selector, RFESelector):
                X_temp = selector.fit_transform(X_temp, y)
            else:
                X_temp = selector.fit_transform(X_temp)
        
        print("Feature selection pipeline fitted successfully!")
        return self
    
    def transform(self, X):
        """
        Transform data through all fitted selectors.
        
        Preserves sparsity: if input is sparse, output is sparse.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features
        """
        check_is_fitted(self, '_selectors')
        
        X_transformed = X
        for selector in self._selectors:
            X_transformed = selector.transform(X_transformed)
        
        return X_transformed
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        """Get output feature names for transformation."""
        check_is_fitted(self, '_selectors')
        if len(self._selectors) > 0:
            return self._selectors[-1].get_feature_names_out()
        return self._feature_names_in_
    
    def get_feature_counts(self) -> dict:
        """
        Get summary of features at each selection step.
        
        Returns:
            dict: Feature counts at each step
        """
        check_is_fitted(self, '_selectors')
        
        if len(self._selectors) < 3:
            return {
                'correlated_features_removed': 0,
                'variance_features_selected': 0,
                'rfe_features_selected': 0
            }
        
        return {
            'correlated_features_removed': len(self._selectors[0].correlated_features_),
            'variance_features_selected': len(self._selectors[1]._selected_features),
            'rfe_features_selected': len(self._selectors[2]._selected_features)
        }
    
    def get_selected_features(self) -> List[str]:
        """Get the final list of selected features."""
        check_is_fitted(self, '_selectors')
        return self._selectors[-1]._selected_features.copy() if self._selectors else []
