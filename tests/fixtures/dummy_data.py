"""
Dummy data generators for testing.

This module provides functions to generate synthetic datasets for testing
the Human Activity Recognition pipeline.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List
from pathlib import Path

# Activity classes matching the project's 6 activities
ACTIVITY_CLASSES = [
    'LAYING',
    'SITTING',
    'STANDING',
    'WALKING',
    'WALKING_DOWNSTAIRS',
    'WALKING_UPSTAIRS'
]

# Feature names mimicking the original dataset structure
FEATURE_TYPES = [
    'tBodyAcc',
    'tGravityAcc',
    'tBodyAccJerk',
    'tBodyGyro',
    'tBodyGyroJerk',
    'tBodyAccMag',
    'tGravityAccMag',
    'tBodyAccJerkMag',
    'tBodyGyroMag',
    'tBodyGyroJerkMag',
    'fBodyAcc',
    'fBodyAccJerk',
    'fBodyGyro',
    'fBodyAccMag',
    'fBodyAccJerkMag',
    'fBodyGyroMag',
    'fBodyGyroJerkMag'
]

AXES = ['X', 'Y', 'Z']
STATS = ['mean()', 'std()', 'mad()', 'max()', 'min()', 'sma()', 'energy()', 'iqr()']


def generate_feature_names(n_features: int = 50) -> List[str]:
    """
    Generate feature names similar to the HAR dataset.

    Args:
        n_features: Number of feature names to generate

    Returns:
        List of feature names
    """
    feature_names = []
    for feat_type in FEATURE_TYPES:
        for axis in AXES:
            for stat in STATS:
                if len(feature_names) < n_features:
                    feature_names.append(f'{feat_type}-{axis}-{stat}')
        if len(feature_names) >= n_features:
            break
    # Add more if needed
    while len(feature_names) < n_features:
        feature_names.append(f'angle({len(feature_names)})')
    return feature_names[:n_features]


def generate_dummy_data(
    n_samples: int = 100,
    n_features: int = 50,
    n_subjects: int = 5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Generate dummy HAR-like dataset.

    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_subjects: Number of subjects
        random_state: Random seed for reproducibility

    Returns:
        DataFrame with synthetic data and list of activity classes
    """
    np.random.seed(random_state)

    # Generate feature names
    feature_names = generate_feature_names(n_features)

    # Generate features (normalized between -1 and 1)
    X = np.random.randn(n_samples, n_features)

    # Generate subject IDs
    subjects = np.random.randint(1, n_subjects + 1, size=n_samples)

    # Generate activities (balanced distribution)
    n_per_class = n_samples // len(ACTIVITY_CLASSES)
    y = []
    for i, activity in enumerate(ACTIVITY_CLASSES):
        y.extend([activity] * n_per_class)
    # Add remaining samples
    remaining = n_samples - len(y)
    y.extend(ACTIVITY_CLASSES[:remaining])
    np.random.shuffle(y)

    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['subject'] = subjects
    df['Activity'] = y

    return df, ACTIVITY_CLASSES


def generate_dummy_train_test(
    n_train: int = 200,
    n_test: int = 100,
    n_features: int = 50,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate dummy train and test datasets.

    Args:
        n_train: Number of training samples
        n_test: Number of test samples
        n_features: Number of features
        random_state: Random seed

    Returns:
        Train and test DataFrames
    """
    train_df, _ = generate_dummy_data(n_train, n_features, random_state=random_state)
    test_df, _ = generate_dummy_data(n_test, n_features, random_state=random_state + 1)
    return train_df, test_df


def save_dummy_data(
    output_dir: str,
    n_train: int = 200,
    n_test: int = 100,
    n_features: int = 50,
    random_state: int = 42
) -> Tuple[Path, Path]:
    """
    Save dummy data to CSV files.

    Args:
        output_dir: Directory to save files
        n_train: Number of training samples
        n_test: Number of test samples
        n_features: Number of features
        random_state: Random seed

    Returns:
        Paths to train and test CSV files
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    train_df, test_df = generate_dummy_train_test(n_train, n_test, n_features, random_state)

    train_path = output_path / 'train.csv'
    test_path = output_path / 'test.csv'

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_path, test_path


def create_minimal_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a minimal dataset for quick testing.

    Returns:
        Small train and test DataFrames (10 samples each, 10 features)
    """
    return generate_dummy_train_test(n_train=10, n_test=10, n_features=10)


def create_data_with_missing_values(
    n_samples: int = 50,
    n_features: int = 10,
    missing_prob: float = 0.1,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with missing values for testing missing value handling.

    Args:
        n_samples: Number of samples
        n_features: Number of features
        missing_prob: Probability of a value being missing
        random_state: Random seed

    Returns:
        DataFrame with missing values (NaNs)
    """
    np.random.seed(random_state)

    df, _ = generate_dummy_data(n_samples, n_features, random_state=random_state)

    # Create mask for missing values (excluding subject and Activity columns)
    feature_cols = df.columns.drop(['subject', 'Activity'])
    mask = np.random.choice(
        [True, False],
        size=df[feature_cols].shape,
        p=[missing_prob, 1 - missing_prob]
    )

    # Apply mask
    df.loc[:, feature_cols] = df[feature_cols].where(~mask, np.nan)

    return df


def create_data_with_duplicate_columns(
    n_samples: int = 50,
    n_features: int = 10,
    n_duplicates: int = 3,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with duplicate columns for testing duplicate removal.

    Args:
        n_samples: Number of samples
        n_features: Number of original features
        n_duplicates: Number of duplicate columns to add
        random_state: Random seed

    Returns:
        DataFrame with duplicate columns
    """
    df, _ = generate_dummy_data(n_samples, n_features, random_state=random_state)

    # Add duplicate columns
    feature_cols = df.columns.drop(['subject', 'Activity']).tolist()
    for i in range(n_duplicates):
        dup_col = feature_cols[i % len(feature_cols)]
        df[f'{dup_col}_dup_{i}'] = df[dup_col]

    return df


def create_highly_correlated_data(
    n_samples: int = 100,
    n_features: int = 20,
    n_correlated_groups: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate dataset with highly correlated features for testing correlation selector.

    Args:
        n_samples: Number of samples
        n_features: Total number of features
        n_correlated_groups: Number of correlated feature groups
        random_state: Random seed

    Returns:
        DataFrame with highly correlated features
    """
    np.random.seed(random_state)

    feature_names = generate_feature_names(n_features)
    X = np.zeros((n_samples, n_features))

    # Create correlated groups
    features_per_group = n_features // n_correlated_groups
    for group in range(n_correlated_groups):
        # Base signal
        base = np.random.randn(n_samples)
        # Create correlated features from base
        for i in range(features_per_group):
            idx = group * features_per_group + i
            if idx < n_features:
                noise = np.random.randn(n_samples) * 0.1
                X[:, idx] = base + noise

    # Add subject and activity columns
    df = pd.DataFrame(X, columns=feature_names)
    df['subject'] = np.random.randint(1, 6, size=n_samples)
    df['Activity'] = np.random.choice(ACTIVITY_CLASSES, size=n_samples)

    return df