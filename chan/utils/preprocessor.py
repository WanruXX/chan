"""Data preprocessing utilities for quantitative analysis."""

import numpy as np
import pandas as pd
import torch
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """
    Data preprocessing utilities for financial time series.
    
    Handles data cleaning, normalization, and preparation for PyTorch models.
    """
    
    def __init__(self, test_size: float = 0.2, validation_size: float = 0.1):
        """
        Initialize the data preprocessor.
        
        Args:
            test_size: Proportion of data to use for testing
            validation_size: Proportion of training data to use for validation
        """
        self.test_size = test_size
        self.validation_size = validation_size
    
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        method: str = "ffill"
    ) -> pd.DataFrame:
        """
        Handle missing values in the data.
        
        Args:
            df: Input DataFrame
            method: Method to handle missing values ('ffill', 'bfill', 'drop', 'interpolate')
            
        Returns:
            DataFrame with missing values handled
        """
        if method == "ffill":
            return df.fillna(method="ffill")
        elif method == "bfill":
            return df.fillna(method="bfill")
        elif method == "drop":
            return df.dropna()
        elif method == "interpolate":
            return df.interpolate(method="linear")
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def remove_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[list] = None,
        n_std: float = 3.0
    ) -> pd.DataFrame:
        """
        Remove outliers using standard deviation method.
        
        Args:
            df: Input DataFrame
            columns: Columns to check for outliers (None for all)
            n_std: Number of standard deviations for outlier threshold
            
        Returns:
            DataFrame with outliers removed
        """
        result = df.copy()
        
        if columns is None:
            columns = result.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            mean = result[col].mean()
            std = result[col].std()
            lower_bound = mean - n_std * std
            upper_bound = mean + n_std * std
            
            result = result[(result[col] >= lower_bound) & (result[col] <= upper_bound)]
        
        return result
    
    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        shuffle: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Feature array
            y: Target array
            shuffle: Whether to shuffle data before splitting
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Split into train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=self.test_size, shuffle=shuffle
        )
        
        # Split train into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=self.validation_size, shuffle=shuffle
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def to_torch_tensors(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert numpy arrays to PyTorch tensors.
        
        Args:
            X: Feature array
            y: Target array
            dtype: Data type for tensors
            
        Returns:
            Tuple of (X_tensor, y_tensor)
        """
        X_tensor = torch.tensor(X, dtype=dtype)
        y_tensor = torch.tensor(y, dtype=dtype)
        
        return X_tensor, y_tensor
    
    def create_dataloaders(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        batch_size: int = 32,
        shuffle_train: bool = True
    ) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        """
        Create PyTorch DataLoaders for train, validation, and test sets.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            X_test, y_test: Test data
            batch_size: Batch size for DataLoaders
            shuffle_train: Whether to shuffle training data
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Convert to tensors
        X_train_t, y_train_t = self.to_torch_tensors(X_train, y_train)
        X_val_t, y_val_t = self.to_torch_tensors(X_val, y_val)
        X_test_t, y_test_t = self.to_torch_tensors(X_test, y_test)
        
        # Create datasets
        train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
        val_dataset = torch.utils.data.TensorDataset(X_val_t, y_val_t)
        test_dataset = torch.utils.data.TensorDataset(X_test_t, y_test_t)
        
        # Create dataloaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=shuffle_train
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )
        
        return train_loader, val_loader, test_loader
    
    def normalize_prices(
        self,
        prices: np.ndarray,
        method: str = "log_return"
    ) -> np.ndarray:
        """
        Normalize price data.
        
        Args:
            prices: Array of prices
            method: Normalization method ('log_return' or 'pct_change')
            
        Returns:
            Normalized prices
        """
        if method == "log_return":
            return np.log(prices[1:] / prices[:-1])
        elif method == "pct_change":
            return (prices[1:] - prices[:-1]) / prices[:-1]
        else:
            raise ValueError(f"Unknown method: {method}")
