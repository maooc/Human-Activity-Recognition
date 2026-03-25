"""
Unit tests for feature_selector module.
"""
import pytest
import pandas as pd
import numpy as np

from src.features.feature_selector import (
    CorrelationSelector,
    VarianceSelector,
    RFESelector,
    FeatureSelectionPipeline
)
from config.config import FeatureSelectionConfig
from tests.fixtures.dummy_data import (
    generate_data_with_correlated_features,
    generate_data_with_low_variance_features
)


class TestCorrelationSelector:
    """Test suite for CorrelationSelector class."""
    
    def test_fit_identifies_correlated_features(self, data_with_correlated_features):
        """Test that fit identifies highly correlated features."""
        selector = CorrelationSelector(threshold=0.9)
        
        X = data_with_correlated_features.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        selector.fit(X, y)
        
        assert len(selector.correlated_features) > 0
        assert isinstance(selector.correlated_features, set)
    
    def test_transform_removes_correlated_features(self, data_with_correlated_features):
        """Test that transform removes correlated features."""
        selector = CorrelationSelector(threshold=0.9)
        
        X = data_with_correlated_features.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        X_transformed = selector.fit_transform(X, y)
        
        assert X_transformed.shape[1] < X.shape[1]
        assert X_transformed.shape[0] == X.shape[0]
    
    def test_fit_transform_returns_dataframe(self, data_with_correlated_features):
        """Test that fit_transform returns a DataFrame."""
        selector = CorrelationSelector(threshold=0.9)
        
        X = data_with_correlated_features.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        result = selector.fit_transform(X, y)
        
        assert isinstance(result, pd.DataFrame)
    
    def test_no_nan_in_output(self, data_with_correlated_features):
        """Test that output has no NaN values."""
        selector = CorrelationSelector(threshold=0.9)
        
        X = data_with_correlated_features.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        X_transformed = selector.fit_transform(X, y)
        
        assert not X_transformed.isnull().any().any()
    
    def test_threshold_parameter(self):
        """Test that threshold parameter is correctly set."""
        selector = CorrelationSelector(threshold=0.75)
        
        assert selector.threshold == 0.75
    
    def test_transform_without_fit_returns_same_data(self):
        """Test that transform without fit returns data unchanged (empty correlated_features set)."""
        selector = CorrelationSelector(threshold=0.9)
        X = pd.DataFrame(np.random.randn(10, 5))
        
        X_transformed = selector.transform(X)
        
        assert X_transformed.shape == X.shape
    
    def test_low_threshold_removes_more_features(self, data_with_correlated_features):
        """Test that lower threshold removes more features."""
        X = data_with_correlated_features.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        selector_high = CorrelationSelector(threshold=0.99)
        selector_low = CorrelationSelector(threshold=0.5)
        
        X_high = selector_high.fit_transform(X, y)
        X_low = selector_low.fit_transform(X, y)
        
        assert X_low.shape[1] <= X_high.shape[1]


class TestVarianceSelector:
    """Test suite for VarianceSelector class."""
    
    def test_fit_identifies_low_variance_features(self, data_with_low_variance):
        """Test that fit identifies low variance features."""
        selector = VarianceSelector(threshold=0.01)
        
        X = data_with_low_variance.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        selector.fit(X, y)
        
        assert selector.feature_names is not None
        assert len(selector.feature_names) > 0
    
    def test_transform_removes_low_variance_features(self, data_with_low_variance):
        """Test that transform removes low variance features."""
        selector = VarianceSelector(threshold=0.01)
        
        X = data_with_low_variance.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        X_transformed = selector.fit_transform(X, y)
        
        assert X_transformed.shape[1] < X.shape[1]
        assert X_transformed.shape[0] == X.shape[0]
    
    def test_fit_transform_returns_dataframe(self, data_with_low_variance):
        """Test that fit_transform returns a DataFrame."""
        selector = VarianceSelector(threshold=0.01)
        
        X = data_with_low_variance.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        result = selector.fit_transform(X, y)
        
        assert isinstance(result, pd.DataFrame)
    
    def test_no_nan_in_output(self, data_with_low_variance):
        """Test that output has no NaN values."""
        selector = VarianceSelector(threshold=0.01)
        
        X = data_with_low_variance.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        X_transformed = selector.fit_transform(X, y)
        
        assert not X_transformed.isnull().any().any()
    
    def test_threshold_parameter(self):
        """Test that threshold parameter is correctly set."""
        selector = VarianceSelector(threshold=0.05)
        
        assert selector.threshold == 0.05
    
    def test_feature_names_preserved(self, data_with_low_variance):
        """Test that feature names are preserved after transformation."""
        selector = VarianceSelector(threshold=0.01)
        
        X = data_with_low_variance.drop(['subject', 'Activity'], axis=1)
        y = np.zeros(len(X))
        
        X_transformed = selector.fit_transform(X, y)
        
        assert all(col in X.columns for col in X_transformed.columns)
    
    def test_transform_without_fit_raises_error(self):
        """Test that transform without fit raises appropriate error."""
        selector = VarianceSelector(threshold=0.01)
        X = pd.DataFrame(np.random.randn(10, 5))
        
        with pytest.raises(AttributeError):
            selector.transform(X)


class TestRFESelector:
    """Test suite for RFESelector class."""
    
    def test_fit_selects_specified_number_of_features(self, synthetic_features_labels):
        """Test that RFE selects the specified number of features."""
        X, y = synthetic_features_labels
        n_features = 5
        
        selector = RFESelector(n_features=n_features, random_state=42)
        selector.fit(X, y)
        
        assert len(selector.feature_names) == n_features
    
    def test_transform_returns_correct_shape(self, synthetic_features_labels):
        """Test that transform returns correct shape."""
        X, y = synthetic_features_labels
        n_features = 5
        
        selector = RFESelector(n_features=n_features, random_state=42)
        X_transformed = selector.fit_transform(X, y)
        
        assert X_transformed.shape == (X.shape[0], n_features)
    
    def test_fit_transform_returns_dataframe(self, synthetic_features_labels):
        """Test that fit_transform returns a DataFrame."""
        X, y = synthetic_features_labels
        
        selector = RFESelector(n_features=5, random_state=42)
        result = selector.fit_transform(X, y)
        
        assert isinstance(result, pd.DataFrame)
    
    def test_no_nan_in_output(self, synthetic_features_labels):
        """Test that output has no NaN values."""
        X, y = synthetic_features_labels
        
        selector = RFESelector(n_features=5, random_state=42)
        X_transformed = selector.fit_transform(X, y)
        
        assert not X_transformed.isnull().any().any()
    
    def test_n_features_parameter(self):
        """Test that n_features parameter is correctly set."""
        selector = RFESelector(n_features=10, random_state=42)
        
        assert selector.n_features == 10
    
    def test_random_state_parameter(self):
        """Test that random_state parameter is correctly set."""
        selector = RFESelector(n_features=5, random_state=123)
        
        assert selector.random_state == 123
    
    def test_transform_without_fit_raises_error(self):
        """Test that transform without fit raises appropriate error."""
        selector = RFESelector(n_features=5)
        X = pd.DataFrame(np.random.randn(10, 5))
        
        with pytest.raises(AttributeError):
            selector.transform(X)
    
    def test_feature_names_are_from_original(self, synthetic_features_labels):
        """Test that selected feature names are from original features."""
        X, y = synthetic_features_labels
        
        selector = RFESelector(n_features=5, random_state=42)
        selector.fit(X, y)
        
        assert all(feat in X.columns for feat in selector.feature_names)
    
    def test_reproducibility(self, synthetic_features_labels):
        """Test that results are reproducible with same random state."""
        X, y = synthetic_features_labels
        
        selector1 = RFESelector(n_features=5, random_state=42)
        selector2 = RFESelector(n_features=5, random_state=42)
        
        result1 = selector1.fit_transform(X, y)
        result2 = selector2.fit_transform(X, y)
        
        assert list(selector1.feature_names) == list(selector2.feature_names)


class TestFeatureSelectionPipeline:
    """Test suite for FeatureSelectionPipeline class."""
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization with config."""
        config = FeatureSelectionConfig(
            correlation_threshold=0.8,
            variance_threshold=0.04,
            rfe_n_features=10
        )
        
        pipeline = FeatureSelectionPipeline(config)
        
        assert pipeline.config == config
        assert pipeline.correlation_selector is not None
        assert pipeline.variance_selector is not None
        assert pipeline.rfe_selector is not None
    
    def test_fit_transform_returns_correct_shape(self, synthetic_features_labels):
        """Test that fit_transform returns correct shape."""
        X, y = synthetic_features_labels
        
        config = FeatureSelectionConfig(
            correlation_threshold=0.9,
            variance_threshold=0.01,
            rfe_n_features=5
        )
        pipeline = FeatureSelectionPipeline(config)
        
        X_transformed = pipeline.fit_transform(X, y)
        
        assert X_transformed.shape[0] == X.shape[0]
        assert X_transformed.shape[1] == 5
    
    def test_transform_returns_correct_shape(self, synthetic_features_labels):
        """Test that transform returns correct shape."""
        X, y = synthetic_features_labels
        
        config = FeatureSelectionConfig(
            correlation_threshold=0.9,
            variance_threshold=0.01,
            rfe_n_features=5
        )
        pipeline = FeatureSelectionPipeline(config)
        
        pipeline.fit_transform(X, y)
        X_transformed = pipeline.transform(X)
        
        assert X_transformed.shape[0] == X.shape[0]
        assert X_transformed.shape[1] == 5
    
    def test_fit_transform_returns_dataframe(self, synthetic_features_labels):
        """Test that fit_transform returns a DataFrame."""
        X, y = synthetic_features_labels
        
        config = FeatureSelectionConfig(rfe_n_features=5)
        pipeline = FeatureSelectionPipeline(config)
        
        result = pipeline.fit_transform(X, y)
        
        assert isinstance(result, pd.DataFrame)
    
    def test_no_nan_in_output(self, synthetic_features_labels):
        """Test that output has no NaN values."""
        X, y = synthetic_features_labels
        
        config = FeatureSelectionConfig(rfe_n_features=5)
        pipeline = FeatureSelectionPipeline(config)
        
        X_transformed = pipeline.fit_transform(X, y)
        
        assert not X_transformed.isnull().any().any()
    
    def test_get_feature_counts(self, synthetic_features_labels):
        """Test that get_feature_counts returns correct counts."""
        X, y = synthetic_features_labels
        
        config = FeatureSelectionConfig(rfe_n_features=5)
        pipeline = FeatureSelectionPipeline(config)
        
        pipeline.fit_transform(X, y)
        counts = pipeline.get_feature_counts()
        
        assert isinstance(counts, dict)
        assert 'correlated_features_removed' in counts
        assert 'variance_features_selected' in counts
        assert 'rfe_features_selected' in counts
    
    def test_transform_without_fit_raises_error(self):
        """Test that transform without fit raises error."""
        config = FeatureSelectionConfig(rfe_n_features=5)
        pipeline = FeatureSelectionPipeline(config)
        X = pd.DataFrame(np.random.randn(10, 5))
        
        with pytest.raises(ValueError):
            pipeline.transform(X)
    
    def test_pipeline_with_synthetic_data(self):
        """Test pipeline behavior with synthetic input."""
        np.random.seed(42)
        n_samples = 50
        n_features = 20
        
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        y = np.random.randint(0, 6, n_samples)
        
        config = FeatureSelectionConfig(
            correlation_threshold=0.8,
            variance_threshold=0.01,
            rfe_n_features=10
        )
        pipeline = FeatureSelectionPipeline(config)
        
        X_train_selected = pipeline.fit_transform(X, y)
        X_test_selected = pipeline.transform(X)
        
        assert X_train_selected.shape[1] == 10
        assert X_test_selected.shape[1] == 10
        assert X_train_selected.shape[0] == n_samples
        assert X_test_selected.shape[0] == n_samples
    
    def test_feature_count_preserved_across_transforms(self, synthetic_features_labels):
        """Test that feature count is preserved across multiple transforms."""
        X, y = synthetic_features_labels
        
        config = FeatureSelectionConfig(rfe_n_features=5)
        pipeline = FeatureSelectionPipeline(config)
        
        pipeline.fit_transform(X, y)
        
        X1 = pipeline.transform(X)
        X2 = pipeline.transform(X)
        
        assert X1.shape == X2.shape
        assert list(X1.columns) == list(X2.columns)
