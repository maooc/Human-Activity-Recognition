"""
Pytest configuration and shared fixtures.

This module provides shared fixtures that can be used across all test files.
"""
import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from pathlib import Path
from typing import Tuple, Generator

from config.config import get_config, Config, DataConfig
from src.data.data_loader import DataLoader
from src.features.feature_selector import FeatureSelectionPipeline
from src.models.ensemble_model import EnsembleModel
from tests.fixtures.dummy_data import (
    generate_dummy_data,
    generate_dummy_train_test,
    create_minimal_dataset,
    create_data_with_missing_values,
    create_data_with_duplicate_columns,
    create_highly_correlated_data,
    save_dummy_data,
)


@pytest.fixture(scope="session")
def test_config() -> Config:
    """
    Fixture providing a test configuration with modified paths.

    Returns:
        Config object with test-specific settings
    """
    config = get_config()
    # Reduce computation for testing
    config.model.n_iter = 2
    config.model.cv_folds = 2
    config.feature_selection.rfe_n_features = 10
    return config


@pytest.fixture(scope="session")
def dummy_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fixture providing a dummy train/test dataset.

    Returns:
        Tuple of (train_df, test_df)
    """
    return generate_dummy_train_test(n_train=100, n_test=50, n_features=30)


@pytest.fixture(scope="session")
def minimal_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fixture providing a minimal dataset for quick testing.

    Returns:
        Tuple of (train_df, test_df) with very small size
    """
    return create_minimal_dataset()


@pytest.fixture(scope="session")
def data_with_missing_values() -> pd.DataFrame:
    """
    Fixture providing a dataset with missing values.

    Returns:
        DataFrame with NaN values
    """
    return create_data_with_missing_values(missing_prob=0.1)


@pytest.fixture(scope="session")
def data_with_duplicate_columns() -> pd.DataFrame:
    """
    Fixture providing a dataset with duplicate columns.

    Returns:
        DataFrame with duplicate columns
    """
    return create_data_with_duplicate_columns(n_duplicates=5)


@pytest.fixture(scope="session")
def highly_correlated_data() -> pd.DataFrame:
    """
    Fixture providing a dataset with highly correlated features.

    Returns:
        DataFrame with correlated features
    """
    return create_highly_correlated_data(n_features=20, n_correlated_groups=5)


@pytest.fixture(scope="session")
def temp_data_dir() -> Generator[Path, None, None]:
    """
    Fixture providing a temporary directory with saved dummy data.

    Yields:
        Path to temporary directory containing train.csv and test.csv
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        save_dummy_data(tmp_path, n_train=50, n_test=25, n_features=20)
        yield tmp_path


@pytest.fixture(scope="function")
def data_loader(test_config: Config) -> DataLoader:
    """
    Fixture providing a DataLoader instance.

    Args:
        test_config: Test configuration

    Returns:
        DataLoader instance
    """
    return DataLoader(test_config.data)


@pytest.fixture(scope="function")
def feature_pipeline(test_config: Config) -> FeatureSelectionPipeline:
    """
    Fixture providing a FeatureSelectionPipeline instance.

    Args:
        test_config: Test configuration

    Returns:
        FeatureSelectionPipeline instance
    """
    return FeatureSelectionPipeline(test_config.feature_selection)


@pytest.fixture(scope="function")
def ensemble_model(test_config: Config) -> EnsembleModel:
    """
    Fixture providing an EnsembleModel instance.

    Args:
        test_config: Test configuration

    Returns:
        EnsembleModel instance
    """
    return EnsembleModel(test_config.model)


@pytest.fixture(scope="session")
def sample_features_labels(
    dummy_dataset: Tuple[pd.DataFrame, pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Fixture providing features and labels separated.

    Args:
        dummy_dataset: Train/test DataFrames

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    train_df, test_df = dummy_dataset

    X_train = train_df.drop(['Activity', 'subject'], axis=1)
    y_train = train_df['Activity'].values

    X_test = test_df.drop(['Activity', 'subject'], axis=1)
    y_test = test_df['Activity'].values

    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)

    return X_train, X_test, y_train_encoded, y_test_encoded


@pytest.fixture(scope="session")
def small_synthetic_batch() -> pd.DataFrame:
    """
    Fixture providing a small batch of synthetic data for prediction testing.

    Returns:
        DataFrame with synthetic features
    """
    np.random.seed(42)
    n_samples = 5
    n_features = 30
    feature_names = [f'feature_{i}' for i in range(n_features)]
    X = np.random.randn(n_samples, n_features)
    return pd.DataFrame(X, columns=feature_names)