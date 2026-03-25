"""
Fixture utilities for generating synthetic test data.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple


def generate_dummy_train_data(
    n_samples: int = 100,
    n_features: int = 20,
    n_subjects: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate a minimal dummy training dataset for testing.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of features
        n_subjects: Number of subjects
        random_state: Random seed for reproducibility
        
    Returns:
        pd.DataFrame: Dummy dataset with features, Activity, and subject columns
    """
    np.random.seed(random_state)
    
    activities = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 
                  'SITTING', 'STANDING', 'LAYING']
    
    feature_names = [f'feature_{i}' for i in range(n_features)]
    
    data = {
        'subject': np.random.choice([f'subject_{i}' for i in range(n_subjects)], n_samples),
        'Activity': np.random.choice(activities, n_samples)
    }
    
    for feat in feature_names:
        data[feat] = np.random.randn(n_samples)
    
    df = pd.DataFrame(data)
    
    return df


def generate_dummy_test_data(
    n_samples: int = 30,
    n_features: int = 20,
    n_subjects: int = 3,
    random_state: int = 123
) -> pd.DataFrame:
    """
    Generate a minimal dummy test dataset for testing.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of features
        n_subjects: Number of subjects
        random_state: Random seed for reproducibility
        
    Returns:
        pd.DataFrame: Dummy test dataset
    """
    return generate_dummy_train_data(n_samples, n_features, n_subjects, random_state)


def generate_data_with_missing_values(
    n_samples: int = 50,
    n_features: int = 10,
    missing_fraction: float = 0.1,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with missing values for testing missing value handling.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        missing_fraction: Fraction of values to set as NaN
        random_state: Random seed
        
    Returns:
        pd.DataFrame: Dataset with missing values
    """
    np.random.seed(random_state)
    
    df = generate_dummy_train_data(n_samples, n_features, random_state=random_state)
    
    feature_cols = [c for c in df.columns if c not in ['subject', 'Activity']]
    
    n_missing = int(n_samples * len(feature_cols) * missing_fraction)
    
    for _ in range(n_missing):
        row_idx = np.random.randint(0, n_samples)
        col_idx = np.random.choice(feature_cols)
        df.loc[df.index[row_idx], col_idx] = np.nan
    
    return df


def generate_data_with_duplicates(
    n_samples: int = 50,
    n_features: int = 10,
    duplicate_fraction: float = 0.2,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with duplicate rows for testing duplicate handling.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        duplicate_fraction: Fraction of rows to duplicate
        random_state: Random seed
        
    Returns:
        pd.DataFrame: Dataset with duplicate rows
    """
    np.random.seed(random_state)
    
    df = generate_dummy_train_data(n_samples, n_features, random_state=random_state)
    
    n_duplicates = int(n_samples * duplicate_fraction)
    duplicate_rows = df.sample(n=n_duplicates, random_state=random_state)
    
    df = pd.concat([df, duplicate_rows], ignore_index=True)
    
    return df


def generate_data_with_correlated_features(
    n_samples: int = 100,
    n_base_features: int = 10,
    n_correlated: int = 5,
    correlation: float = 0.95,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with highly correlated features for testing correlation filter.
    
    Args:
        n_samples: Number of samples
        n_base_features: Number of base features
        n_correlated: Number of correlated features to add
        correlation: Correlation coefficient for correlated features
        random_state: Random seed
        
    Returns:
        pd.DataFrame: Dataset with correlated features
    """
    np.random.seed(random_state)
    
    df = generate_dummy_train_data(n_samples, n_base_features, random_state=random_state)
    
    base_cols = [c for c in df.columns if c not in ['subject', 'Activity']]
    
    for i in range(n_correlated):
        base_col = np.random.choice(base_cols)
        noise = np.random.randn(n_samples) * np.sqrt(1 - correlation**2)
        new_col = correlation * df[base_col].values + noise
        df[f'correlated_{i}'] = new_col
    
    return df


def generate_data_with_low_variance_features(
    n_samples: int = 100,
    n_features: int = 10,
    n_low_variance: int = 3,
    low_var_value: float = 0.001,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with low variance features for testing variance filter.
    
    Args:
        n_samples: Number of samples
        n_features: Number of base features
        n_low_variance: Number of low variance features to add
        low_var_value: Variance of low variance features
        random_state: Random seed
        
    Returns:
        pd.DataFrame: Dataset with low variance features
    """
    np.random.seed(random_state)
    
    df = generate_dummy_train_data(n_samples, n_features, random_state=random_state)
    
    for i in range(n_low_variance):
        df[f'low_var_{i}'] = np.ones(n_samples) + np.random.randn(n_samples) * np.sqrt(low_var_value)
    
    return df


def save_dummy_datasets(output_dir: Path) -> Tuple[Path, Path]:
    """
    Save dummy train and test datasets to files.
    
    Args:
        output_dir: Directory to save files
        
    Returns:
        Tuple of (train_path, test_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df = generate_dummy_train_data(n_samples=100, n_features=20)
    test_df = generate_dummy_test_data(n_samples=30, n_features=20)
    
    train_path = output_dir / 'train.csv'
    test_path = output_dir / 'test.csv'
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    return train_path, test_path
