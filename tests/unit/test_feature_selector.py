"""
Unit tests for feature engineering and selection module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.features.feature_selector import (
    CorrelationSelector,
    VarianceSelector,
    RFESelector,
    FeatureSelectionPipeline
)
from config.config import FeatureSelectionConfig
from tests.fixtures.dummy_data import (
    create_high_correlation_data,
    create_low_variance_data,
    create_synthetic_features_and_labels,
)


class TestCorrelationSelector:
    """Test cases for CorrelationSelector."""
    
    @pytest.fixture
    def selector(self):
        """Create a CorrelationSelector instance."""
        return CorrelationSelector(threshold=0.8)
    
    def test_fit_identifies_correlated_features(self, selector):
        """Test that fit correctly identifies highly correlated features."""
        # Create data with correlated features
        df = create_high_correlation_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)  # Dummy labels
        
        # Fit selector
        selector.fit(X, y)
        
        # Verify correlated features are identified
        assert len(selector.correlated_features) > 0
        # feature_1 and feature_2 should be identified as correlated with feature_0
        assert 'feature_1' in selector.correlated_features or 'feature_2' in selector.correlated_features
    
    def test_transform_removes_correlated_features(self, selector):
        """Test that transform removes correlated features."""
        # Create data with correlated features
        df = create_high_correlation_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        # Fit and transform
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        # Verify correlated features are removed
        assert X_transformed.shape[1] < X.shape[1]
        # Verify no correlated features remain
        for col in selector.correlated_features:
            assert col not in X_transformed.columns
    
    def test_transform_returns_dataframe(self, selector):
        """Test that transform returns a DataFrame."""
        df = create_high_correlation_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        assert isinstance(X_transformed, pd.DataFrame)
    
    def test_fit_transform_combined(self, selector):
        """Test fit_transform method."""
        df = create_high_correlation_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        X_transformed = selector.fit_transform(X, y)
        
        assert isinstance(X_transformed, pd.DataFrame)
        assert X_transformed.shape[1] <= X.shape[1]
    
    def test_no_correlated_features_below_threshold(self, selector):
        """Test that features below threshold are not removed."""
        # Create data with independent features
        np.random.seed(42)
        X = pd.DataFrame({
            'feat_0': np.random.randn(50),
            'feat_1': np.random.randn(50),
            'feat_2': np.random.randn(50),
        })
        y = np.zeros(50)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        # All features should remain (no high correlations)
        assert X_transformed.shape[1] == X.shape[1]


class TestVarianceSelector:
    """Test cases for VarianceSelector."""
    
    @pytest.fixture
    def selector(self):
        """Create a VarianceSelector instance."""
        return VarianceSelector(threshold=0.04)
    
    def test_fit_identifies_low_variance_features(self, selector):
        """Test that fit correctly identifies low variance features."""
        # Create data with low variance features
        df = create_low_variance_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        # Fit selector
        selector.fit(X, y)
        
        # Verify low variance features are identified
        assert len(selector.feature_names) < X.shape[1]
        # low_var features should be removed
        assert 'low_var_0' not in selector.feature_names
        assert 'low_var_1' not in selector.feature_names
    
    def test_transform_removes_low_variance_features(self, selector):
        """Test that transform removes low variance features."""
        df = create_low_variance_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        # Verify low variance features are removed
        assert 'low_var_0' not in X_transformed.columns
        assert 'low_var_1' not in X_transformed.columns
        # High variance features should remain
        assert 'high_var_0' in X_transformed.columns
    
    def test_transform_returns_dataframe_with_correct_columns(self, selector):
        """Test that transform returns DataFrame with correct column names."""
        df = create_low_variance_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        assert isinstance(X_transformed, pd.DataFrame)
        assert list(X_transformed.columns) == selector.feature_names
    
    def test_transform_no_nan_values(self, selector):
        """Test that transformed data contains no NaN values."""
        df = create_low_variance_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        assert not X_transformed.isnull().any().any()
    
    def test_fit_transform_combined(self, selector):
        """Test fit_transform method."""
        df = create_low_variance_data(n_samples=50)
        X = df.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(50)
        
        X_transformed = selector.fit_transform(X, y)
        
        assert isinstance(X_transformed, pd.DataFrame)
        assert X_transformed.shape[1] <= X.shape[1]


class TestRFESelector:
    """Test cases for RFESelector."""
    
    @pytest.fixture
    def selector(self):
        """Create an RFESelector instance."""
        return RFESelector(n_features=10, random_state=42)
    
    def test_fit_selects_correct_number_of_features(self, selector):
        """Test that fit selects exactly n_features."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=50, n_classes=6)
        
        selector.fit(X, y)
        
        assert len(selector.feature_names) == 10
    
    def test_transform_returns_correct_shape(self, selector):
        """Test that transform returns data with correct shape."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=50, n_classes=6)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        assert X_transformed.shape == (100, 10)
    
    def test_transform_returns_dataframe(self, selector):
        """Test that transform returns a DataFrame."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=30, n_classes=3)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        assert isinstance(X_transformed, pd.DataFrame)
    
    def test_transform_no_nan_values(self, selector):
        """Test that transformed data contains no NaN values."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=30, n_classes=3)
        
        selector.fit(X, y)
        X_transformed = selector.transform(X)
        
        assert not X_transformed.isnull().any().any()
    
    def test_selected_features_are_from_original(self, selector):
        """Test that selected features are from the original feature set."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=30, n_classes=3)
        original_cols = set(X.columns)
        
        selector.fit(X, y)
        selected_cols = set(selector.feature_names)
        
        assert selected_cols.issubset(original_cols)
    
    def test_fit_transform_combined(self, selector):
        """Test fit_transform method."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=30, n_classes=3)
        
        X_transformed = selector.fit_transform(X, y)
        
        assert isinstance(X_transformed, pd.DataFrame)
        assert X_transformed.shape == (50, 10)


class TestFeatureSelectionPipeline:
    """Test cases for FeatureSelectionPipeline."""
    
    @pytest.fixture
    def pipeline(self):
        """Create a FeatureSelectionPipeline instance."""
        config = FeatureSelectionConfig(
            correlation_threshold=0.8,
            variance_threshold=0.04,
            rfe_n_features=10,
            rfe_random_state=42
        )
        return FeatureSelectionPipeline(config)
    
    def test_fit_sets_is_fitted_flag(self, pipeline):
        """Test that fit sets the is_fitted flag."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=50, n_classes=6)
        
        assert not pipeline.is_fitted
        pipeline.fit(X, y)
        assert pipeline.is_fitted
    
    def test_transform_before_fit_raises_error(self, pipeline):
        """Test that transform raises error if not fitted."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=20, n_classes=3)
        
        with pytest.raises(ValueError, match="fitted"):
            pipeline.transform(X)
    
    def test_fit_transform_returns_correct_shape(self, pipeline):
        """Test that fit_transform returns data with correct shape."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=50, n_classes=6)
        
        X_transformed = pipeline.fit_transform(X, y)
        
        # Should have exactly rfe_n_features columns
        assert X_transformed.shape[1] == 10
        assert X_transformed.shape[0] == 100
    
    def test_transform_after_fit(self, pipeline):
        """Test that transform works after fit."""
        X_train, y_train = create_synthetic_features_and_labels(n_samples=100, n_features=50, n_classes=6)
        X_test, _ = create_synthetic_features_and_labels(n_samples=30, n_features=50, n_classes=6, random_state=999)
        
        pipeline.fit(X_train, y_train)
        X_test_transformed = pipeline.transform(X_test)
        
        assert X_test_transformed.shape == (30, 10)
    
    def test_transformed_data_no_nan(self, pipeline):
        """Test that transformed data has no NaN values."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=30, n_classes=3)
        
        X_transformed = pipeline.fit_transform(X, y)
        
        assert not X_transformed.isnull().any().any()
    
    def test_get_feature_counts(self, pipeline):
        """Test get_feature_counts method."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=50, n_classes=6)
        
        pipeline.fit(X, y)
        counts = pipeline.get_feature_counts()
        
        assert 'correlated_features_removed' in counts
        assert 'variance_features_selected' in counts
        assert 'rfe_features_selected' in counts
        assert counts['rfe_features_selected'] == 10
    
    def test_pipeline_consistency(self, pipeline):
        """Test that pipeline produces consistent results."""
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=30, n_classes=3, random_state=42)
        
        # Fit twice with same data
        X_t1 = pipeline.fit_transform(X, y)
        
        pipeline2 = FeatureSelectionPipeline(FeatureSelectionConfig(
            correlation_threshold=0.8,
            variance_threshold=0.04,
            rfe_n_features=10,
            rfe_random_state=42
        ))
        X_t2 = pipeline2.fit_transform(X, y)
        
        # Results should be identical
        assert X_t1.shape == X_t2.shape
        assert list(X_t1.columns) == list(X_t2.columns)
