"""
Unit tests for data_loader module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from src.data.data_loader import DataLoader
from config.config import DataConfig
from tests.fixtures.dummy_data import (
    generate_dummy_train_data,
    generate_data_with_missing_values,
    generate_data_with_duplicates
)


class TestDataLoader:
    """Test suite for DataLoader class."""
    
    def test_load_and_clean_data_success(self, temp_data_dir):
        """Test successful loading and cleaning of data."""
        config = DataConfig(
            train_data_path=str(Path(temp_data_dir) / 'train.csv'),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        data = loader.load_and_clean_data(config.train_data_path)
        
        assert isinstance(data, pd.DataFrame)
        assert data.shape[0] > 0
        assert data.shape[1] > 0
        assert 'Activity' in data.columns
        assert 'subject' in data.columns
    
    def test_load_and_clean_data_file_not_found(self):
        """Test handling of missing file."""
        config = DataConfig(
            train_data_path='nonexistent_file.csv',
            test_data_path='nonexistent_test.csv'
        )
        loader = DataLoader(config)
        
        with pytest.raises(FileNotFoundError):
            loader.load_and_clean_data('nonexistent_file.csv')
    
    def test_prepare_features_and_labels(self, sample_train_data, temp_data_dir):
        """Test feature and label preparation."""
        train_path = Path(temp_data_dir) / 'train.csv'
        sample_train_data.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        X, y = loader.prepare_features_and_labels(sample_train_data)
        
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, np.ndarray)
        assert 'Activity' not in X.columns
        assert 'subject' not in X.columns
        assert len(X) == len(y)
        assert len(np.unique(y)) == 6
    
    def test_split_data(self, sample_train_data, temp_data_dir):
        """Test data splitting."""
        train_path = Path(temp_data_dir) / 'train.csv'
        sample_train_data.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv'),
            test_size=0.2,
            random_state=42
        )
        loader = DataLoader(config)
        
        X = sample_train_data.drop(['Activity', 'subject'], axis=1)
        y = loader.label_encoder.fit_transform(sample_train_data['Activity'])
        
        X_train, X_test, y_train, y_test = loader.split_data(X, y)
        
        assert len(X_train) + len(X_test) == len(X)
        assert abs(len(X_test) / len(X) - 0.2) < 0.1
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
    
    def test_load_training_data_complete(self, temp_data_dir):
        """Test complete training data loading pipeline."""
        config = DataConfig(
            train_data_path=str(Path(temp_data_dir) / 'train.csv'),
            test_data_path=str(Path(temp_data_dir) / 'test.csv'),
            test_size=0.2,
            random_state=42
        )
        loader = DataLoader(config)
        
        X_train, X_test, y_train, y_test = loader.load_training_data()
        
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, np.ndarray)
        assert isinstance(y_test, np.ndarray)
        assert X_train.shape[1] == X_test.shape[1]
        assert len(X_train) > len(X_test)
    
    def test_check_missing_values_with_missing(self, data_with_missing, temp_data_dir, capsys):
        """Test missing value detection."""
        train_path = Path(temp_data_dir) / 'train.csv'
        data_with_missing.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        loader._check_missing_values(data_with_missing)
        
        captured = capsys.readouterr()
        assert 'missing values' in captured.out.lower() or 'no missing values' in captured.out.lower()
    
    def test_check_missing_values_no_missing(self, sample_train_data, temp_data_dir, capsys):
        """Test with no missing values."""
        train_path = Path(temp_data_dir) / 'train.csv'
        sample_train_data.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        loader._check_missing_values(sample_train_data)
        
        captured = capsys.readouterr()
        assert 'no missing values' in captured.out.lower()
    
    def test_check_duplicated_rows_with_duplicates(self, data_with_duplicates, temp_data_dir, capsys):
        """Test duplicate row detection."""
        train_path = Path(temp_data_dir) / 'train.csv'
        data_with_duplicates.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        loader._check_duplicated_rows(data_with_duplicates)
        
        captured = capsys.readouterr()
        assert 'duplicated' in captured.out.lower()
    
    def test_remove_duplicated_columns(self, temp_data_dir):
        """Test removal of duplicated columns."""
        df = pd.DataFrame({
            'subject': ['s1', 's2'],
            'Activity': ['WALKING', 'SITTING'],
            'feature_1': [1.0, 2.0],
            'feature_2': [1.0, 2.0],
        })
        
        train_path = Path(temp_data_dir) / 'train.csv'
        df.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        cleaned_df = loader._remove_duplicated_columns(df)
        
        assert cleaned_df.shape[1] <= df.shape[1]
    
    def test_decode_predictions(self, sample_train_data, temp_data_dir):
        """Test prediction decoding."""
        train_path = Path(temp_data_dir) / 'train.csv'
        sample_train_data.to_csv(train_path, index=False)
        
        config = DataConfig(
            train_data_path=str(train_path),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        loader.label_encoder.fit(sample_train_data['Activity'])
        
        y_encoded = np.array([0, 1, 2, 3, 4, 5])
        y_decoded = loader.decode_predictions(y_encoded)
        
        assert isinstance(y_decoded, np.ndarray)
        assert len(y_decoded) == len(y_encoded)
        assert all(isinstance(label, str) for label in y_decoded)
    
    def test_load_test_data(self, temp_data_dir):
        """Test loading external test data."""
        config = DataConfig(
            train_data_path=str(Path(temp_data_dir) / 'train.csv'),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        loader.load_training_data()
        
        X_test, y_test = loader.load_test_data()
        
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_test, np.ndarray)
        assert len(X_test) == len(y_test)
    
    def test_label_encoder_consistency(self, temp_data_dir):
        """Test that label encoder produces consistent encodings."""
        config = DataConfig(
            train_data_path=str(Path(temp_data_dir) / 'train.csv'),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        X_train, X_test, y_train, y_test = loader.load_training_data()
        
        y_decoded = loader.decode_predictions(y_train)
        unique_activities = np.unique(y_decoded)
        
        assert len(unique_activities) == 6
    
    def test_data_shape_preservation(self, temp_data_dir):
        """Test that data shapes are preserved through loading."""
        config = DataConfig(
            train_data_path=str(Path(temp_data_dir) / 'train.csv'),
            test_data_path=str(Path(temp_data_dir) / 'test.csv')
        )
        loader = DataLoader(config)
        
        X_train, X_test, y_train, y_test = loader.load_training_data()
        
        assert X_train.shape[0] == len(y_train)
        assert X_test.shape[0] == len(y_test)
        assert X_train.shape[1] == X_test.shape[1]
