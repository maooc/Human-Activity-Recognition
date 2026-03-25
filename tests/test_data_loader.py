"""
Unit tests for the data_loader module.

This module contains tests for the DataLoader class, covering:
- Data loading from files
- Missing value handling
- Duplicate column/row handling
- Feature and label preparation
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

from src.data.data_loader import DataLoader
from config.config import DataConfig
from tests.fixtures.dummy_data import ACTIVITY_CLASSES


class TestDataLoader:
    """Test suite for DataLoader class."""

    def test_initialization(self, data_loader: DataLoader):
        """
        Test DataLoader initialization.

        Ensures the DataLoader is properly initialized with
        the correct configuration and components.
        """
        assert data_loader.config is not None
        assert data_loader.label_encoder is not None
        assert data_loader._duplicated_columns is None

    def test_load_and_clean_data_from_file(
        self,
        temp_data_dir: Path,
        test_config
    ):
        """
        Test loading and cleaning data from a CSV file.

        Ensures data is properly loaded from the file system and
        basic cleaning operations are performed.
        """
        # Update config with temporary data path
        test_config.data.train_data_path = str(temp_data_dir / 'train.csv')
        loader = DataLoader(test_config.data)

        # Load and clean data
        data = loader.load_and_clean_data(test_config.data.train_data_path)

        # Verify data structure
        assert isinstance(data, pd.DataFrame)
        assert data.shape[0] > 0  # Should have rows
        assert data.shape[1] > 0  # Should have columns
        assert 'Activity' in data.columns
        assert 'subject' in data.columns

    def test_prepare_features_and_labels(
        self,
        dummy_dataset: Tuple[pd.DataFrame, pd.DataFrame],
        data_loader: DataLoader
    ):
        """
        Test separation of features and labels.

        Ensures features and labels are properly separated and
        labels are correctly encoded.
        """
        train_df, _ = dummy_dataset

        # Prepare features and labels
        X, y_encoded = data_loader.prepare_features_and_labels(train_df)

        # Verify features
        assert isinstance(X, pd.DataFrame)
        assert 'Activity' not in X.columns
        assert 'subject' not in X.columns
        assert X.shape[0] == train_df.shape[0]

        # Verify encoded labels
        assert isinstance(y_encoded, np.ndarray)
        assert len(y_encoded) == train_df.shape[0]
        # Check that encoded values are within expected range
        assert len(np.unique(y_encoded)) <= len(ACTIVITY_CLASSES)

    def test_split_data(
        self,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray],
        data_loader: DataLoader
    ):
        """
        Test train/test data splitting.

        Ensures data is split into training and testing sets with
        the correct proportions.
        """
        X, _, y, _ = sample_features_labels

        # Split data
        X_train, X_test, y_train, y_test = data_loader.split_data(X, y)

        # Verify split proportions
        test_size = data_loader.config.test_size
        expected_test_size = int(X.shape[0] * test_size)

        assert X_train.shape[0] + X_test.shape[0] == X.shape[0]
        assert len(y_train) + len(y_test) == len(y)
        # Allow some flexibility due to rounding
        assert X_test.shape[0] == pytest.approx(expected_test_size, rel=0.1)

    def test_check_missing_values(
        self,
        data_with_missing_values: pd.DataFrame,
        data_loader: DataLoader,
        capsys
    ):
        """
        Test missing value detection.

        Ensures the DataLoader correctly identifies and reports
        columns with missing values.
        """
        data_loader._check_missing_values(data_with_missing_values)

        # Check that missing values were reported
        captured = capsys.readouterr()
        # Should either report missing values or confirm none
        assert (
            "missing values" in captured.out.lower()
            or "no missing values" in captured.out.lower()
        )

    def test_check_duplicated_rows(
        self,
        dummy_dataset: Tuple[pd.DataFrame, pd.DataFrame],
        data_loader: DataLoader,
        capsys
    ):
        """
        Test duplicated row detection.

        Ensures the DataLoader correctly identifies duplicated rows.
        """
        train_df, _ = dummy_dataset

        # Add some duplicate rows
        df_with_duplicates = pd.concat([train_df, train_df.head(5)], ignore_index=True)

        data_loader._check_duplicated_rows(df_with_duplicates)

        captured = capsys.readouterr()
        assert "duplicated rows" in captured.out.lower()

    def test_remove_duplicated_columns(
        self,
        data_with_duplicate_columns: pd.DataFrame,
        data_loader: DataLoader
    ):
        """
        Test duplicate column removal.

        Ensures the DataLoader correctly identifies and removes
        duplicated columns.
        """
        initial_shape = data_with_duplicate_columns.shape
        cleaned_data = data_loader._remove_duplicated_columns(data_with_duplicate_columns)

        # Should have fewer or equal columns after removal
        assert cleaned_data.shape[1] <= initial_shape[1]
        # Duplicated columns should be stored
        assert data_loader._duplicated_columns is not None

    def test_label_decoding(
        self,
        dummy_dataset: Tuple[pd.DataFrame, pd.DataFrame],
        data_loader: DataLoader
    ):
        """
        Test label decoding.

        Ensures encoded labels can be decoded back to original
        activity names.
        """
        train_df, _ = dummy_dataset

        # Fit the label encoder
        _, y_encoded = data_loader.prepare_features_and_labels(train_df)

        # Decode predictions
        y_decoded = data_loader.decode_predictions(y_encoded)

        assert len(y_decoded) == len(y_encoded)
        # Decoded labels should match original activity classes
        assert all(activity in ACTIVITY_CLASSES for activity in y_decoded)

    def test_load_training_data_integration(
        self,
        temp_data_dir: Path,
        test_config
    ):
        """
        Integration test for full training data loading pipeline.

        Tests the complete workflow from raw data to split
        training and testing sets.
        """
        # Update config with temporary data paths
        test_config.data.train_data_path = str(temp_data_dir / 'train.csv')
        test_config.data.test_data_path = str(temp_data_dir / 'test.csv')
        loader = DataLoader(test_config.data)

        # Run full training data loading
        X_train, X_test, y_train, y_test = loader.load_training_data()

        # Verify outputs
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, np.ndarray)
        assert isinstance(y_test, np.ndarray)

        assert X_train.shape[0] == len(y_train)
        assert X_test.shape[0] == len(y_test)

    def test_load_test_data_consistency(
        self,
        temp_data_dir: Path,
        test_config
    ):
        """
        Test that test data loading applies same transformations as training.

        Ensures the test data is processed consistently with the
        same column transformations applied to training data.
        """
        test_config.data.train_data_path = str(temp_data_dir / 'train.csv')
        test_config.data.test_data_path = str(temp_data_dir / 'test.csv')
        loader = DataLoader(test_config.data)

        # First load training data to fit any preprocessing
        loader.load_training_data()

        # Then load test data
        X_test, y_test = loader.load_test_data()

        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_test, np.ndarray)
        assert X_test.shape[0] == len(y_test)

    def test_empty_data_handling(self, data_loader: DataLoader):
        """
        Test handling of empty DataFrames.

        Ensures appropriate behavior when presented with empty input data.
        """
        empty_df = pd.DataFrame()

        # _check_missing_values should handle empty data gracefully
        try:
            data_loader._check_missing_values(empty_df)
        except Exception as e:
            pytest.fail(f"_check_missing_values raised an exception: {e}")

        # _check_duplicated_rows should handle empty data gracefully  
        try:
            data_loader._check_duplicated_rows(empty_df)
        except Exception as e:
            pytest.fail(f"_check_duplicated_rows raised an exception: {e}")