"""
Dummy data generators for testing Human Activity Recognition pipeline.
"""
import pandas as pd
import numpy as np
from typing import Tuple


# Activity labels used in the dataset
ACTIVITY_LABELS = ['LAYING', 'SITTING', 'STANDING', 'WALKING', 'WALKING_DOWNSTAIRS', 'WALKING_UPSTAIRS']


def create_dummy_train_data(n_samples: int = 100, n_features: int = 50, random_state: int = 42) -> pd.DataFrame:
    """
    Create dummy training data for testing.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of feature columns
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with features, subject, and Activity columns
    """
    np.random.seed(random_state)
    
    # Generate feature columns
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    data = {
        col: np.random.randn(n_samples) for col in feature_cols
    }
    
    # Add subject column (multiple subjects)
    n_subjects = max(3, n_samples // 20)
    data['subject'] = np.random.randint(1, n_subjects + 1, n_samples)
    
    # Add target column (Activity)
    data['Activity'] = np.random.choice(ACTIVITY_LABELS, n_samples)
    
    return pd.DataFrame(data)


def create_dummy_test_data(n_samples: int = 50, n_features: int = 50, random_state: int = 42) -> pd.DataFrame:
    """
    Create dummy test data for testing.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of feature columns
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with features, subject, and Activity columns
    """
    return create_dummy_train_data(n_samples, n_features, random_state + 1)


def create_data_with_missing_values(n_samples: int = 50, n_features: int = 20, 
                                    missing_ratio: float = 0.1, random_state: int = 42) -> pd.DataFrame:
    """
    Create data with missing values for testing missing value handling.
    
    Args:
        n_samples: Number of samples
        n_features: Number of feature columns
        missing_ratio: Ratio of values to set as NaN
        random_state: Random seed
        
    Returns:
        DataFrame with some missing values
    """
    np.random.seed(random_state)
    df = create_dummy_train_data(n_samples, n_features, random_state)
    
    # Introduce missing values randomly
    n_missing = int(n_samples * n_features * missing_ratio)
    for _ in range(n_missing):
        row_idx = np.random.randint(0, n_samples)
        col_idx = np.random.randint(0, n_features)
        col_name = f'feature_{col_idx}'
        df.loc[row_idx, col_name] = np.nan
    
    return df


def create_data_with_duplicated_rows(n_samples: int = 50, n_features: int = 20,
                                     n_duplicates: int = 5, random_state: int = 42) -> pd.DataFrame:
    """
    Create data with duplicated rows for testing duplicate handling.
    
    Args:
        n_samples: Number of unique samples
        n_features: Number of feature columns
        n_duplicates: Number of duplicate rows to add
        random_state: Random seed
        
    Returns:
        DataFrame with duplicated rows
    """
    df = create_dummy_train_data(n_samples, n_features, random_state)
    
    # Duplicate some rows
    duplicates = df.head(n_duplicates).copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    return df


def create_data_with_duplicated_columns(n_samples: int = 50, n_features: int = 20,
                                        n_duplicated_cols: int = 3, random_state: int = 42) -> pd.DataFrame:
    """
    Create data with duplicated columns for testing column duplicate handling.
    
    Args:
        n_samples: Number of samples
        n_features: Number of unique feature columns
        n_duplicated_cols: Number of columns to duplicate
        random_state: Random seed
        
    Returns:
        DataFrame with duplicated columns
    """
    np.random.seed(random_state)
    
    # Create base data
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    data = {col: np.random.randn(n_samples) for col in feature_cols}
    data['subject'] = np.random.randint(1, 5, n_samples)
    data['Activity'] = np.random.choice(ACTIVITY_LABELS, n_samples)
    
    df = pd.DataFrame(data)
    
    # Add duplicated columns with different names
    for i in range(n_duplicated_cols):
        dup_col_name = f'duplicated_feature_{i}'
        df[dup_col_name] = df[f'feature_{i}']
    
    return df


def create_high_correlation_data(n_samples: int = 50, random_state: int = 42) -> pd.DataFrame:
    """
    Create data with highly correlated features for testing correlation filter.
    
    Args:
        n_samples: Number of samples
        random_state: Random seed
        
    Returns:
        DataFrame with correlated features
    """
    np.random.seed(random_state)
    
    # Create base feature
    base_feature = np.random.randn(n_samples)
    
    # Create correlated features
    data = {
        'feature_0': base_feature,
        'feature_1': base_feature + np.random.randn(n_samples) * 0.01,  # Highly correlated
        'feature_2': base_feature * 2 + np.random.randn(n_samples) * 0.01,  # Highly correlated
        'feature_3': np.random.randn(n_samples),  # Independent
        'feature_4': np.random.randn(n_samples),  # Independent
    }
    
    data['subject'] = np.random.randint(1, 5, n_samples)
    data['Activity'] = np.random.choice(ACTIVITY_LABELS, n_samples)
    
    return pd.DataFrame(data)


def create_low_variance_data(n_samples: int = 50, random_state: int = 42) -> pd.DataFrame:
    """
    Create data with low variance features for testing variance filter.
    
    Args:
        n_samples: Number of samples
        random_state: Random seed
        
    Returns:
        DataFrame with low variance features
    """
    np.random.seed(random_state)
    
    data = {
        'high_var_0': np.random.randn(n_samples),
        'high_var_1': np.random.randn(n_samples) * 10,
        'high_var_2': np.random.randn(n_samples) * 5,
        'low_var_0': np.ones(n_samples) * 0.001,  # Very low variance
        'low_var_1': np.ones(n_samples) + np.random.randn(n_samples) * 0.001,  # Very low variance
    }
    
    data['subject'] = np.random.randint(1, 5, n_samples)
    data['Activity'] = np.random.choice(ACTIVITY_LABELS, n_samples)
    
    return pd.DataFrame(data)


def create_synthetic_features_and_labels(n_samples: int = 100, n_features: int = 50, 
                                         n_classes: int = 6, random_state: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Create synthetic feature matrix and label array for model training tests.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_classes: Number of classes
        random_state: Random seed
        
    Returns:
        Tuple of (features DataFrame, labels array)
    """
    np.random.seed(random_state)
    
    # Create features
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=feature_cols
    )
    
    # Create labels
    y = np.random.randint(0, n_classes, n_samples)
    
    return X, y


def save_dummy_datasets(output_dir: str = "tests/fixtures/data") -> Tuple[str, str]:
    """
    Save dummy datasets to CSV files for integration testing.
    
    Args:
        output_dir: Directory to save the files
        
    Returns:
        Tuple of (train_path, test_path)
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Create and save train data
    train_df = create_dummy_train_data(n_samples=200, n_features=60, random_state=42)
    train_path = os.path.join(output_dir, "train.csv")
    train_df.to_csv(train_path, index=False)
    
    # Create and save test data (same feature structure)
    test_df = create_dummy_test_data(n_samples=100, n_features=60, random_state=43)
    test_path = os.path.join(output_dir, "test.csv")
    test_df.to_csv(test_path, index=False)
    
    return train_path, test_path
