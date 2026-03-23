"""
Data loading and initial validation module for Human Activity Recognition
"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Union
from scipy.sparse import csr_matrix, issparse

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from config.config import DataConfig


class DataLoader:
    """
    Handles data loading and basic preprocessing operations.
    
    Follows Single Responsibility Principle: only responsible for loading and basic data operations.
    
    Supports both dense (DataFrame) and sparse matrix outputs for memory efficiency
    in high-dimensional feature scenarios.
    """
    
    def __init__(self, config: DataConfig, sparse_output: bool = False):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config (DataConfig): Data configuration parameters
            sparse_output (bool): If True, return sparse matrices for features
        """
        self.config = config
        self.sparse_output = sparse_output
        self.label_encoder = LabelEncoder()
        self._duplicated_columns = None
        self._feature_names = None
    
    def load_and_clean_data(self, data_path: str) -> pd.DataFrame:
        """
        Load data and perform initial cleaning operations.
        
        Args:
            data_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        data = pd.read_csv(data_path)
        
        print(f"Loaded data shape: {data.shape}")
        print(f"Data info:")
        print(data.info())
        
        self._check_missing_values(data)
        self._check_duplicated_rows(data)
        data = self._remove_duplicated_columns(data)
        
        return data
    
    def prepare_features_and_labels(self, data: pd.DataFrame) -> Tuple[Union[pd.DataFrame, csr_matrix], np.ndarray]:
        """
        Separate features and labels from the dataset.
        
        Args:
            data (pd.DataFrame): Input dataframe
            
        Returns:
            Tuple: Features (DataFrame or sparse matrix) and encoded labels
        """
        X = data.drop([self.config.target_column, self.config.subject_column], axis=1)
        
        y = data[self.config.target_column]
        y_encoded = self.label_encoder.fit_transform(y)
        
        self._feature_names = X.columns.tolist()
        
        if self.sparse_output:
            X_output = csr_matrix(X.values)
            print(f"Features shape: {X_output.shape} (sparse, nnz: {X_output.nnz})")
        else:
            X_output = X
            print(f"Features shape: {X_output.shape}")
        
        print(f"Unique activities: {self.label_encoder.classes_}")
        
        return X_output, y_encoded
    
    def split_data(self, X: Union[pd.DataFrame, csr_matrix], y: np.ndarray) -> Tuple[
        Union[pd.DataFrame, csr_matrix], Union[pd.DataFrame, csr_matrix], 
        np.ndarray, np.ndarray
    ]:
        """
        Split data into training and testing sets.
        
        Args:
            X: Features (DataFrame or sparse matrix)
            y (np.ndarray): Encoded labels
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        if issparse(X):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=self.config.test_size, 
                random_state=self.config.random_state
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=self.config.test_size, 
                random_state=self.config.random_state
            )
        
        return X_train, X_test, y_train, y_test
    
    def load_training_data(self) -> Tuple[
        Union[pd.DataFrame, csr_matrix], Union[pd.DataFrame, csr_matrix], 
        np.ndarray, np.ndarray
    ]:
        """
        Complete pipeline for loading and preparing training data.
        
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        data = self.load_and_clean_data(self.config.train_data_path)
        X, y = self.prepare_features_and_labels(data)
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        if issparse(X_train):
            print(f"Training set shape: {X_train.shape} (sparse)")
            print(f"Test set shape: {X_test.shape} (sparse)")
        else:
            print(f"Training set shape: {X_train.shape}")
            print(f"Test set shape: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def load_test_data(self) -> Tuple[Union[pd.DataFrame, csr_matrix], np.ndarray]:
        """
        Load and prepare the TRUE holdout test data from test.csv.
        This is the unseen data for final evaluation.
        
        Returns:
            Tuple: X_test_holdout, y_test_holdout
        """
        test_data = pd.read_csv(self.config.test_data_path)
        print(f"Loading TRUE test data from: {self.config.test_data_path}")
        
        if self._duplicated_columns is not None:
            test_data = test_data.drop(self._duplicated_columns, axis=1)
        
        X_test_holdout = test_data.drop([self.config.target_column, self.config.subject_column], axis=1)
        y_test_holdout = test_data[self.config.target_column]
        y_test_holdout_encoded = self.label_encoder.transform(y_test_holdout)
        
        if self.sparse_output:
            X_test_holdout = csr_matrix(X_test_holdout.values)
            print(f"True test data shape: {X_test_holdout.shape} (sparse)")
        else:
            print(f"True test data shape: {X_test_holdout.shape}")
        
        return X_test_holdout, y_test_holdout_encoded
    
    def decode_predictions(self, y_pred: np.ndarray) -> np.ndarray:
        """
        Decode numerical predictions back to original activity labels.
        
        Args:
            y_pred (np.ndarray): Numerical predictions
            
        Returns:
            np.ndarray: Decoded activity labels
        """
        return self.label_encoder.inverse_transform(y_pred)
    
    def get_feature_names(self) -> Optional[list]:
        """
        Get the list of feature names.
        
        Returns:
            list: Feature names if available
        """
        return self._feature_names
    
    def _check_missing_values(self, data: pd.DataFrame) -> None:
        """Check and report missing values."""
        missing_values = data.isnull().sum()
        columns_with_missing = missing_values[missing_values > 0]
        
        if len(columns_with_missing) > 0:
            print("Columns with missing values:")
            print(columns_with_missing)
        else:
            print("No missing values found.")
    
    def _check_duplicated_rows(self, data: pd.DataFrame) -> None:
        """Check and report duplicated rows."""
        duplicated_rows = data[data.duplicated()]
        print(f"Duplicated rows: {duplicated_rows.shape[0]}")
    
    def _remove_duplicated_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicated columns and store them for later use."""
        self._duplicated_columns = data.columns[data.T.duplicated()]
        
        if len(self._duplicated_columns) > 0:
            print(f"Removing {len(self._duplicated_columns)} duplicated columns")
            data = data.drop(self._duplicated_columns, axis=1)
            print(f"Data shape after removing duplicated columns: {data.shape}")
        
        return data


def to_sparse(X: Union[pd.DataFrame, np.ndarray, csr_matrix]) -> csr_matrix:
    """
    Convert input to sparse CSR matrix.
    
    Args:
        X: Input data (DataFrame, ndarray, or sparse matrix)
        
    Returns:
        csr_matrix: Sparse matrix in CSR format
    """
    if issparse(X):
        return X.tocsr() if not isinstance(X, csr_matrix) else X
    
    if hasattr(X, 'values'):
        return csr_matrix(X.values)
    
    return csr_matrix(X)


def to_dense(X: Union[pd.DataFrame, np.ndarray, csr_matrix]) -> np.ndarray:
    """
    Convert input to dense numpy array.
    
    Args:
        X: Input data (DataFrame, ndarray, or sparse matrix)
        
    Returns:
        np.ndarray: Dense numpy array
    """
    if issparse(X):
        return X.toarray()
    
    if hasattr(X, 'values'):
        return X.values
    
    return np.asarray(X)


def is_sparse(X) -> bool:
    """Check if input is a sparse matrix."""
    return issparse(X)
