"""Tests for data loading modules."""

import pytest
import pandas as pd
import numpy as np
from chan.data import StockDataLoader, EconomyDataLoader


class TestStockDataLoader:
    """Test cases for stock data loader."""
    
    def test_initialization(self):
        """Test loader initialization."""
        loader = StockDataLoader(
            symbols=["AAPL", "GOOGL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
        )
        assert len(loader.symbols) == 2
        assert loader.start_date == "2023-01-01"
        assert loader.end_date == "2023-12-31"
    
    def test_fetch_data(self):
        """Test data fetching (uses simulated data)."""
        loader = StockDataLoader(
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-01-31",
        )
        data = loader.fetch_data()
        
        assert "AAPL" in data
        assert isinstance(data["AAPL"], pd.DataFrame)
        assert "Close" in data["AAPL"].columns
    
    def test_calculate_technical_indicators(self):
        """Test technical indicator calculation."""
        loader = StockDataLoader(
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-06-30",
        )
        loader.fetch_data()
        df = loader.calculate_technical_indicators("AAPL")
        
        assert "SMA_20" in df.columns
        assert "RSI" in df.columns
        assert "MACD" in df.columns
    
    def test_prepare_sequences(self):
        """Test sequence preparation."""
        loader = StockDataLoader(
            symbols=["AAPL"],
            start_date="2023-01-01",
            end_date="2023-12-31",
        )
        loader.fetch_data()
        
        X, y = loader.prepare_sequences("AAPL", sequence_length=10)
        
        assert X.shape[1] == 10  # Sequence length
        assert X.shape[2] == 5   # Number of features
        assert len(X) == len(y)


class TestEconomyDataLoader:
    """Test cases for economy data loader."""
    
    def test_initialization(self):
        """Test loader initialization."""
        loader = EconomyDataLoader(
            indicators=["GDP", "UNRATE"],
            start_date="2023-01-01",
            end_date="2023-12-31",
        )
        assert len(loader.indicators) == 2
    
    def test_fetch_data(self):
        """Test data fetching (uses simulated data)."""
        loader = EconomyDataLoader(
            indicators=["GDP"],
            start_date="2023-01-01",
            end_date="2023-01-31",
        )
        data = loader.fetch_data()
        
        assert "GDP" in data
        assert isinstance(data["GDP"], pd.DataFrame)
    
    def test_merge_indicators(self):
        """Test indicator merging."""
        loader = EconomyDataLoader(
            indicators=["GDP", "UNRATE"],
            start_date="2023-01-01",
            end_date="2023-03-31",
        )
        loader.fetch_data()
        merged = loader.merge_indicators()
        
        assert isinstance(merged, pd.DataFrame)
        assert len(merged.columns) >= 2
