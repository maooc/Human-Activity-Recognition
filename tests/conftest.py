"""
Pytest configuration and shared fixtures.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import Config, DataConfig, FeatureSelectionConfig, ModelConfig
from tests.fixtures.dummy_data import (
    generate_dummy_train_data,
    generate_dummy_test_data,
    generate_data_with_missing_values,
    generate_data_with_duplicates,
    generate_data_with_correlated_features,
    generate_data_with_low_variance_features,
    save_dummy_datasets
)


@pytest.fixture
def sample_train_data():
    """Generate sample training data for testing."""
    return generate_dummy_train_data(n_samples=100, n_features=20)


@pytest.fixture
def sample_test_data():
    """Generate sample test data for testing."""
    return generate_dummy_test_data(n_samples=30, n_features=20)


@pytest.fixture
def data_with_missing():
    """Generate data with missing values."""
    return generate_data_with_missing_values(n_samples=50, n_features=10)


@pytest.fixture
def data_with_duplicates():
    """Generate data with duplicate rows."""
    return generate_data_with_duplicates(n_samples=50, n_features=10)


@pytest.fixture
def data_with_correlated_features():
    """Generate data with correlated features."""
    return generate_data_with_correlated_features(
        n_samples=100, n_base_features=10, n_correlated=5
    )


@pytest.fixture
def data_with_low_variance():
    """Generate data with low variance features."""
    return generate_data_with_low_variance_features(
        n_samples=100, n_features=10, n_low_variance=3
    )


@pytest.fixture
def synthetic_features_labels():
    """Generate synthetic features and labels for model testing."""
    np.random.seed(42)
    n_samples = 50
    n_features = 10
    
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    y = np.random.randint(0, 6, n_samples)
    
    return X, y


@pytest.fixture
def test_config():
    """Create a test configuration with minimal settings."""
    return Config(
        data=DataConfig(
            train_data_path='tests/fixtures/train.csv',
            test_data_path='tests/fixtures/test.csv',
            target_column='Activity',
            subject_column='subject',
            test_size=0.2,
            random_state=42
        ),
        feature_selection=FeatureSelectionConfig(
            correlation_threshold=0.8,
            variance_threshold=0.04,
            rfe_n_features=5,
            rfe_random_state=42
        ),
        model=ModelConfig(
            n_iter=2,
            cv_folds=2,
            scoring='accuracy',
            n_jobs=1,
            verbose=0,
            search_random_state=42,
            voting_weights=[1.0, 1.0, 1.0, 1.0],
            voting_type='soft'
        )
    )


@pytest.fixture
def minimal_model_config():
    """Create minimal model config for fast testing."""
    return ModelConfig(
        xgb_param_grid={
            'classifier__learning_rate': [0.3],
            'classifier__n_estimators': [10]
        },
        svc_param_grid={
            'classifier__C': [1.0],
            'classifier__gamma': [0.1]
        },
        lr_param_grid={
            'classifier__C': [1.0]
        },
        rf_param_grid={
            'classifier__n_estimators': [10],
            'classifier__min_samples_split': [2]
        },
        n_iter=1,
        cv_folds=2,
        scoring='accuracy',
        n_jobs=1,
        verbose=0,
        search_random_state=42,
        voting_weights=[1.0, 1.0, 1.0, 1.0],
        voting_type='soft'
    )


@pytest.fixture
def temp_data_dir():
    """Create a temporary directory with dummy datasets."""
    temp_dir = tempfile.mkdtemp()
    
    train_df = generate_dummy_train_data(n_samples=100, n_features=20)
    test_df = generate_dummy_test_data(n_samples=30, n_features=20)
    
    train_path = Path(temp_dir) / 'train.csv'
    test_path = Path(temp_dir) / 'test.csv'
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    yield temp_dir
    
    shutil.rmtree(temp_dir)


@pytest.fixture
def temp_output_dir():
    """Create a temporary output directory."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)
