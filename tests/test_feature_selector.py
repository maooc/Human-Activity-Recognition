"""
Unit tests for the feature_selector module.

This module contains tests for the feature selection classes, covering:
- Correlation-based feature selection
- Variance-based feature selection
- RFE-based feature selection
- Feature selection pipeline
"""
import pytest
import pandas as pd
import numpy as np
from typing import Tuple

from src.features.feature_selector import (
    CorrelationSelector,
    VarianceSelector,
    RFESelector,
    FeatureSelectionPipeline,
)


class TestCorrelationSelector:
    """Test suite for CorrelationSelector class."""

    def test_initialization(self):
        """
        Test CorrelationSelector initialization.

        Ensures the selector is properly initialized with default
        or custom parameters.
        """
        # Test with default parameters
        selector = CorrelationSelector()
        assert selector.threshold == 0.8
        assert selector.correlated_features == set()

        # Test with custom threshold
        custom_threshold = 0.7
        selector = CorrelationSelector(threshold=custom_threshold)
        assert selector.threshold == custom_threshold

    def test_fit_identifies_correlated_features(
        self,
        highly_correlated_data: pd.DataFrame
    ):
        """
        Test that CorrelationSelector correctly identifies correlated features.

        Ensures the fit method properly identifies features with correlation
        above the specified threshold.
        """
        X = highly_correlated_data.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(X.shape[0])  # y not used for correlation

        selector = CorrelationSelector(threshold=0.7)
        selector.fit(X, y)

        # Should identify some correlated features
        assert isinstance(selector.correlated_features, set)
        # With highly correlated data, should find correlations
        assert len(selector.correlated_features) > 0
        # All identified features should be in the DataFrame
        assert all(col in X.columns for col in selector.correlated_features)

    def test_transform_removes_correlated_features(
        self,
        highly_correlated_data: pd.DataFrame
    ):
        """
        Test that CorrelationSelector removes correlated features during transform.

        Ensures the transform method correctly removes the identified
        correlated features from the input DataFrame.
        """
        X = highly_correlated_data.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(X.shape[0])

        selector = CorrelationSelector(threshold=0.7)
        selector.fit(X, y)

        X_transformed = selector.transform(X)

        # Should have fewer features after transform
        assert X_transformed.shape[1] <= X.shape[1]
        # Correlated features should not be in transformed data
        for col in selector.correlated_features:
            assert col not in X_transformed.columns

    def test_fit_transform_correlation(
        self,
        highly_correlated_data: pd.DataFrame
    ):
        """
        Test fit_transform method for CorrelationSelector.

        Ensures fit_transform correctly fits and transforms data
        in a single step.
        """
        X = highly_correlated_data.drop(['Activity', 'subject'], axis=1)
        y = np.zeros(X.shape[0])

        selector = CorrelationSelector(threshold=0.7)
        X_transformed = selector.fit_transform(X, y)

        assert isinstance(X_transformed, pd.DataFrame)
        assert X_transformed.shape[1] < X.shape[1]


class TestVarianceSelector:
    """Test suite for VarianceSelector class."""

    def test_initialization(self):
        """
        Test VarianceSelector initialization.

        Ensures the selector is properly initialized with parameters.
        """
        selector = VarianceSelector()
        assert selector.threshold == 0.04
        assert selector.selector is not None

        # Test with custom threshold
        custom_threshold = 0.01
        selector = VarianceSelector(threshold=custom_threshold)
        assert selector.threshold == custom_threshold

    def test_fit_with_low_variance_features(self):
        """
        Test that VarianceSelector removes low-variance features.

        Creates synthetic data with low-variance features and ensures
        they are properly identified and removed.
        """
        # Create data with some low-variance features
        np.random.seed(42)
        n_samples = 100
        X_dict = {
            'high_var_1': np.random.randn(n_samples),
            'high_var_2': np.random.randn(n_samples) * 2,
            'low_var_1': np.ones(n_samples) + np.random.randn(n_samples) * 0.001,
            'low_var_2': np.zeros(n_samples) + np.random.randn(n_samples) * 0.0001,
        }
        X = pd.DataFrame(X_dict)
        y = np.zeros(n_samples)

        # With threshold 0.01, should remove low_var features
        selector = VarianceSelector(threshold=0.01)
        selector.fit(X, y)

        # Should have feature names stored
        assert selector.feature_names is not None
        # Should only keep high variance features
        assert len(selector.feature_names) == 2
        assert all('high_var' in name for name in selector.feature_names)

    def test_transform_variance(self):
        """
        Test transform method for VarianceSelector.

        Ensures transform correctly applies variance-based feature
        selection and maintains DataFrame structure.
        """
        np.random.seed(42)
        n_samples = 100
        X_dict = {
            'high_var': np.random.randn(n_samples),
            'low_var': np.ones(n_samples),
        }
        X = pd.DataFrame(X_dict)
        y = np.zeros(n_samples)

        selector = VarianceSelector(threshold=0.01)
        selector.fit(X, y)
        X_transformed = selector.transform(X)

        assert isinstance(X_transformed, pd.DataFrame)
        # Should only have high variance feature
        assert X_transformed.shape[1] == 1
        assert 'high_var' in X_transformed.columns

    def test_transform_preserves_index(self):
        """
        Test that transform preserves DataFrame index.

        Ensures the original index is maintained through the
        transformation process.
        """
        np.random.seed(42)
        X = pd.DataFrame({
            'feat1': np.random.randn(50),
            'feat2': np.random.randn(50) * 2,
            'feat3': np.ones(50) * 0.001,
        })

        selector = VarianceSelector(threshold=0.01)
        selector.fit(X, np.zeros(50))
        X_transformed = selector.transform(X)

        # Index should be preserved
        assert list(X_transformed.index) == list(X.index)


class TestRFESelector:
    """Test suite for RFESelector class."""

    def test_initialization(self):
        """
        Test RFESelector initialization.

        Ensures the selector is properly initialized with parameters.
        """
        selector = RFESelector(n_features=10, random_state=42)
        assert selector.n_features == 10
        assert selector.random_state == 42
        assert selector.estimator is not None
        assert selector.selector is not None

    def test_fit_with_synthetic_data(
        self,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test RFE fitting with synthetic data.

        Ensures the RFE selector can be fitted on synthetic data
        and correctly identifies features to keep.
        """
        X_train, _, y_train, _ = sample_features_labels

        # Use a small number of features for testing
        n_features_to_select = 5
        selector = RFESelector(n_features=n_features_to_select, random_state=42)

        # Fit should work without errors
        selector.fit(X_train, y_train)

        # Should have stored feature names
        assert selector.feature_names is not None
        # Should have selected the requested number of features
        assert len(selector.feature_names) == n_features_to_select

    def test_transform_rfe(
        self,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test transform method for RFESelector.

        Ensures transform correctly applies RFE-based feature selection
        and returns a DataFrame with the selected features.
        """
        X_train, X_test, y_train, _ = sample_features_labels

        n_features_to_select = 5
        selector = RFESelector(n_features=n_features_to_select, random_state=42)
        selector.fit(X_train, y_train)

        # Transform training data
        X_transformed = selector.transform(X_train)

        assert isinstance(X_transformed, pd.DataFrame)
        assert X_transformed.shape[1] == n_features_to_select
        # Columns should match the selected feature names
        assert list(X_transformed.columns) == selector.feature_names

        # Transform test data
        X_test_transformed = selector.transform(X_test)
        assert X_test_transformed.shape[1] == n_features_to_select
        assert list(X_test_transformed.columns) == selector.feature_names

    def test_feature_names_consistency(
        self,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that feature names are consistent between fit and transform.

        Ensures that the feature names stored during fit match
        the columns returned during transform.
        """
        X_train, _, y_train, _ = sample_features_labels

        selector = RFESelector(n_features=5, random_state=42)
        selector.fit(X_train, y_train)
        X_transformed = selector.transform(X_train)

        # Feature names should match between fitted selector and transformed data
        assert set(selector.feature_names) == set(X_transformed.columns)


class TestFeatureSelectionPipeline:
    """Test suite for FeatureSelectionPipeline class."""

    def test_initialization(self, feature_pipeline: FeatureSelectionPipeline):
        """
        Test FeatureSelectionPipeline initialization.

        Ensures the pipeline is properly initialized with all
        component selectors.
        """
        assert feature_pipeline.correlation_selector is not None
        assert feature_pipeline.variance_selector is not None
        assert feature_pipeline.rfe_selector is not None
        assert not feature_pipeline.is_fitted

    def test_fit_pipeline(
        self,
        feature_pipeline: FeatureSelectionPipeline,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test fitting the complete feature selection pipeline.

        Ensures the pipeline can be fitted on training data and
        marks itself as fitted.
        """
        X_train, _, y_train, _ = sample_features_labels

        feature_pipeline.fit(X_train, y_train)

        assert feature_pipeline.is_fitted

    def test_transform_requires_fitted(
        self,
        feature_pipeline: FeatureSelectionPipeline,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that transform raises error if pipeline not fitted.

        Ensures proper error handling when transform is called
        before fit.
        """
        X_train, _, _, _ = sample_features_labels

        with pytest.raises(ValueError, match="Pipeline must be fitted before transform"):
            feature_pipeline.transform(X_train)

    def test_fit_transform_pipeline(
        self,
        feature_pipeline: FeatureSelectionPipeline,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test fit_transform for the complete pipeline.

        Ensures fit_transform correctly fits and transforms data
        in a single step, reducing feature dimensionality.
        """
        X_train, X_test, y_train, _ = sample_features_labels
        initial_n_features = X_train.shape[1]

        # Fit and transform training data
        X_transformed = feature_pipeline.fit_transform(X_train, y_train)

        assert isinstance(X_transformed, pd.DataFrame)
        assert feature_pipeline.is_fitted
        # Should have fewer features after selection
        assert X_transformed.shape[1] < initial_n_features
        # Should have no NaN values
        assert not X_transformed.isna().any().any()

        # Transform test data
        X_test_transformed = feature_pipeline.transform(X_test)
        assert isinstance(X_test_transformed, pd.DataFrame)
        assert X_test_transformed.shape[1] == X_transformed.shape[1]
        assert not X_test_transformed.isna().any().any()
        # Columns should match between train and test
        assert set(X_transformed.columns) == set(X_test_transformed.columns)

    def test_get_feature_counts(
        self,
        feature_pipeline: FeatureSelectionPipeline,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test feature count summary.

        Ensures the pipeline provides accurate counts of features
        at each selection stage.
        """
        X_train, _, y_train, _ = sample_features_labels

        feature_pipeline.fit(X_train, y_train)
        counts = feature_pipeline.get_feature_counts()

        assert isinstance(counts, dict)
        assert 'correlated_features_removed' in counts
        assert 'variance_features_selected' in counts
        assert 'rfe_features_selected' in counts
        # All counts should be non-negative
        assert counts['correlated_features_removed'] >= 0
        assert counts['variance_features_selected'] >= 0
        assert counts['rfe_features_selected'] >= 0

    def test_pipeline_output_validity(
        self,
        feature_pipeline: FeatureSelectionPipeline,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that pipeline output is valid and has no NaN values.

        Ensures the output from the pipeline is valid for subsequent
        modeling steps with no missing values.
        """
        X_train, X_test, y_train, _ = sample_features_labels

        feature_pipeline.fit(X_train, y_train)
        X_train_transformed = feature_pipeline.transform(X_train)
        X_test_transformed = feature_pipeline.transform(X_test)

        # No NaN values in output
        assert not X_train_transformed.isna().any().any()
        assert not X_test_transformed.isna().any().any()

        # Same number of features for train and test
        assert X_train_transformed.shape[1] == X_test_transformed.shape[1]

        # Same feature names for train and test
        assert list(X_train_transformed.columns) == list(X_test_transformed.columns)