"""Tests for utility modules."""

import pytest
import numpy as np
import pandas as pd
import torch
from chan.utils import FeatureEngineer, DataPreprocessor


class TestFeatureEngineer:
    """Test cases for feature engineering."""
    
    def test_initialization(self):
        """Test initialization."""
        fe = FeatureEngineer(scaling_method="standard")
        assert fe.scaling_method == "standard"
        assert fe.scaler is not None
    
    def test_create_momentum_features(self):
        """Test momentum feature creation."""
        fe = FeatureEngineer()
        
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        df = pd.DataFrame({
            "Close": np.random.randn(100).cumsum() + 100
        }, index=dates)
        
        result = fe.create_momentum_features(df)
        
        assert "ROC_1" in result.columns
        assert "Momentum_5" in result.columns
    
    def test_create_volatility_features(self):
        """Test volatility feature creation."""
        fe = FeatureEngineer()
        
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        df = pd.DataFrame({
            "Close": np.random.randn(100).cumsum() + 100,
            "High": np.random.randn(100).cumsum() + 105,
            "Low": np.random.randn(100).cumsum() + 95,
        }, index=dates)
        
        result = fe.create_volatility_features(df)
        
        assert "Volatility_10" in result.columns
    
    def test_scale_features(self):
        """Test feature scaling."""
        fe = FeatureEngineer(scaling_method="standard")
        
        data = np.random.randn(100, 5)
        scaled = fe.scale_features(data, fit=True)
        
        assert scaled.shape == data.shape
        assert abs(scaled.mean()) < 0.1  # Should be close to 0


class TestDataPreprocessor:
    """Test cases for data preprocessing."""
    
    def test_initialization(self):
        """Test initialization."""
        dp = DataPreprocessor(test_size=0.2, validation_size=0.1)
        assert dp.test_size == 0.2
        assert dp.validation_size == 0.1
    
    def test_split_data(self):
        """Test data splitting."""
        dp = DataPreprocessor(test_size=0.2, validation_size=0.1)
        
        X = np.random.randn(100, 10, 5)
        y = np.random.randn(100)
        
        X_train, X_val, X_test, y_train, y_val, y_test = dp.split_data(X, y)
        
        assert len(X_train) > len(X_val)
        assert len(X_train) > len(X_test)
        assert len(X_train) + len(X_val) + len(X_test) == 100
    
    def test_to_torch_tensors(self):
        """Test conversion to PyTorch tensors."""
        dp = DataPreprocessor()
        
        X = np.random.randn(10, 5)
        y = np.random.randn(10)
        
        X_tensor, y_tensor = dp.to_torch_tensors(X, y)
        
        assert isinstance(X_tensor, torch.Tensor)
        assert isinstance(y_tensor, torch.Tensor)
        assert X_tensor.shape == (10, 5)
    
    def test_handle_missing_values(self):
        """Test missing value handling."""
        dp = DataPreprocessor()
        
        df = pd.DataFrame({
            "A": [1, np.nan, 3, 4],
            "B": [5, 6, np.nan, 8],
        })
        
        result = dp.handle_missing_values(df, method="ffill")
        
        assert result.isna().sum().sum() == 0
