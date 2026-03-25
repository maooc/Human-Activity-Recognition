"""
Unit tests for data loading and validation module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.data_loader import DataLoader
from config.config import DataConfig
from tests.fixtures.dummy_data import (
    create_dummy_train_data,
    create_data_with_missing_values,
    create_data_with_duplicated_rows,
    create_data_with_duplicated_columns,
)


class TestDataLoader:
    """Test cases for DataLoader class."""
    
    @pytest.fixture
    def temp_csv_file(self):
        """Create a temporary CSV file for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def data_config(self, temp_csv_file):
        """Create a DataConfig for testing."""
        return DataConfig(
            train_data_path=temp_csv_file,
            test_data_path=temp_csv_file,
            target_column='Activity',
            subject_column='subject',
            test_size=0.2,
            random_state=42
        )
    
    @pytest.fixture
    def data_loader(self, data_config):
        """Create a DataLoader instance."""
        return DataLoader(data_config)
    
    def test_load_and_clean_data_success(self, data_loader, temp_csv_file):
        """Test successful data loading and cleaning."""
        # Create dummy data
        df = create_dummy_train_data(n_samples=50, n_features=20)
        df.to_csv(temp_csv_file, index=False)
        
        # Load data
        loaded_df = data_loader.load_and_clean_data(temp_csv_file)
        
        # Verify
        assert isinstance(loaded_df, pd.DataFrame)
        assert loaded_df.shape[0] == 50
        assert 'Activity' in loaded_df.columns
        assert 'subject' in loaded_df.columns
    
    def test_load_and_clean_data_with_missing_values(self, data_loader, temp_csv_file):
        """Test data loading with missing values."""
        # Create data with missing values
        df = create_data_with_missing_values(n_samples=50, n_features=20, missing_ratio=0.1)
        df.to_csv(temp_csv_file, index=False)
        
        # Load data - should handle missing values gracefully
        loaded_df = data_loader.load_and_clean_data(temp_csv_file)
        
        # Verify data is loaded (missing values are reported but not removed by default)
        assert isinstance(loaded_df, pd.DataFrame)
        assert loaded_df.shape[0] == 50
    
    def test_load_and_clean_data_with_duplicated_rows(self, data_loader, temp_csv_file):
        """Test data loading with duplicated rows."""
        # Create data with duplicated rows
        df = create_data_with_duplicated_rows(n_samples=50, n_features=20, n_duplicates=5)
        df.to_csv(temp_csv_file, index=False)
        
        # Load data
        loaded_df = data_loader.load_and_clean_data(temp_csv_file)
        
        # Verify data is loaded (duplicated rows are reported but not removed)
        assert isinstance(loaded_df, pd.DataFrame)
        assert loaded_df.shape[0] == 55  # 50 + 5 duplicates
    
    def test_load_and_clean_data_with_duplicated_columns(self, data_loader, temp_csv_file):
        """Test data loading with duplicated columns."""
        # Create data with duplicated columns
        df = create_data_with_duplicated_columns(n_samples=50, n_features=10, n_duplicated_cols=3)
        df.to_csv(temp_csv_file, index=False)
        
        # Load data
        loaded_df = data_loader.load_and_clean_data(temp_csv_file)
        
        # Verify duplicated columns are removed
        assert isinstance(loaded_df, pd.DataFrame)
        # Original: 10 features + subject + Activity + 3 duplicated = 15 columns
        # After removing 3 duplicated = 12 columns
        assert loaded_df.shape[1] == 12
    
    def test_prepare_features_and_labels(self, data_loader):
        """Test feature and label preparation."""
        # Create dummy data
        df = create_dummy_train_data(n_samples=50, n_features=20)
        
        # Prepare features and labels
        X, y = data_loader.prepare_features_and_labels(df)
        
        # Verify
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, np.ndarray)
        assert X.shape[0] == 50
        assert y.shape[0] == 50
        assert 'Activity' not in X.columns
        assert 'subject' not in X.columns
        assert X.shape[1] == 20  # Only feature columns
    
    def test_prepare_features_and_labels_label_encoding(self, data_loader):
        """Test that labels are properly encoded."""
        # Create dummy data
        df = create_dummy_train_data(n_samples=60, n_features=10)
        
        # Prepare features and labels
        X, y = data_loader.prepare_features_and_labels(df)
        
        # Verify labels are encoded as integers
        assert y.dtype in [np.int32, np.int64]
        assert len(np.unique(y)) <= 6  # 6 activity classes
    
    def test_split_data(self, data_loader):
        """Test train/test split functionality."""
        # Create dummy data
        df = create_dummy_train_data(n_samples=100, n_features=20)
        X, y = data_loader.prepare_features_and_labels(df)
        
        # Split data
        X_train, X_test, y_train, y_test = data_loader.split_data(X, y)
        
        # Verify split sizes (80/20 split)
        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20
        assert y_train.shape[0] == 80
        assert y_test.shape[0] == 20
        
        # Verify feature columns are preserved
        assert X_train.shape[1] == X_test.shape[1] == 20
    
    def test_split_data_reproducibility(self, data_config, temp_csv_file):
        """Test that split is reproducible with same random state."""
        # Create data
        df = create_dummy_train_data(n_samples=100, n_features=10, random_state=123)
        df.to_csv(temp_csv_file, index=False)
        
        # Create two data loaders with same config
        loader1 = DataLoader(data_config)
        loader2 = DataLoader(data_config)
        
        # Load and split with first loader
        data1 = loader1.load_and_clean_data(temp_csv_file)
        X1, y1 = loader1.prepare_features_and_labels(data1)
        X1_train, X1_test, y1_train, y1_test = loader1.split_data(X1, y1)
        
        # Load and split with second loader
        data2 = loader2.load_and_clean_data(temp_csv_file)
        X2, y2 = loader2.prepare_features_and_labels(data2)
        X2_train, X2_test, y2_train, y2_test = loader2.split_data(X2, y2)
        
        # Verify splits are identical
        pd.testing.assert_frame_equal(X1_train, X2_train)
        pd.testing.assert_frame_equal(X1_test, X2_test)
        np.testing.assert_array_equal(y1_train, y2_train)
        np.testing.assert_array_equal(y1_test, y2_test)
    
    def test_decode_predictions(self, data_loader):
        """Test prediction decoding."""
        # Create dummy data and fit label encoder
        df = create_dummy_train_data(n_samples=50, n_features=10)
        data_loader.prepare_features_and_labels(df)
        
        # Decode some predictions
        encoded_preds = np.array([0, 1, 2, 3, 4, 5])
        decoded_preds = data_loader.decode_predictions(encoded_preds)
        
        # Verify
        assert isinstance(decoded_preds, np.ndarray)
        assert len(decoded_preds) == 6
        # Verify all decoded values are valid activity labels
        from tests.fixtures.dummy_data import ACTIVITY_LABELS
        for pred in decoded_preds:
            assert pred in ACTIVITY_LABELS
    
    def test_load_training_data_integration(self, data_loader, temp_csv_file):
        """Test the complete training data loading pipeline."""
        # Create dummy data
        df = create_dummy_train_data(n_samples=100, n_features=20)
        df.to_csv(temp_csv_file, index=False)
        
        # Update config path
        data_loader.config.train_data_path = temp_csv_file
        
        # Load training data
        X_train, X_test, y_train, y_test = data_loader.load_training_data()
        
        # Verify
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, np.ndarray)
        assert isinstance(y_test, np.ndarray)
        assert X_train.shape[0] == 80  # 80% of 100
        assert X_test.shape[0] == 20   # 20% of 100
    
    def test_load_test_data(self, data_loader, temp_csv_file):
        """Test loading of true holdout test data."""
        # Create training data first to fit label encoder
        train_df = create_dummy_train_data(n_samples=50, n_features=20, random_state=42)
        train_df.to_csv(temp_csv_file, index=False)
        data_loader.load_and_clean_data(temp_csv_file)
        data_loader.prepare_features_and_labels(train_df)
        
        # Create test data
        test_df = create_dummy_train_data(n_samples=30, n_features=20, random_state=43)
        test_path = temp_csv_file.replace('.csv', '_test.csv')
        test_df.to_csv(test_path, index=False)
        
        # Update config
        data_loader.config.test_data_path = test_path
        
        # Load test data
        X_test, y_test = data_loader.load_test_data()
        
        # Verify
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_test, np.ndarray)
        assert X_test.shape[0] == 30
        
        # Cleanup
        os.unlink(test_path)
    
    def test_check_missing_values(self, data_loader, temp_csv_file, capsys):
        """Test missing value checking reports correctly."""
        # Create data with missing values
        df = create_data_with_missing_values(n_samples=50, n_features=20, missing_ratio=0.1)
        df.to_csv(temp_csv_file, index=False)
        
        # Load data (this calls _check_missing_values)
        data_loader.load_and_clean_data(temp_csv_file)
        
        # Capture output
        captured = capsys.readouterr()
        
        # Verify missing values are reported
        assert "missing" in captured.out.lower() or "Columns with missing" in captured.out
    
    def test_check_duplicated_rows(self, data_loader, temp_csv_file, capsys):
        """Test duplicated row checking reports correctly."""
        # Create data with duplicated rows
        df = create_data_with_duplicated_rows(n_samples=50, n_features=20, n_duplicates=5)
        df.to_csv(temp_csv_file, index=False)
        
        # Load data
        data_loader.load_and_clean_data(temp_csv_file)
        
        # Capture output
        captured = capsys.readouterr()
        
        # Verify duplicates are reported
        assert "Duplicated rows: 5" in captured.out
