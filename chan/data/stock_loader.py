"""Stock data loader for fetching and processing stock market data."""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from datetime import datetime, timedelta


class StockDataLoader:
    """
    Load and preprocess stock market data for quantitative analysis.
    
    This class provides methods to fetch historical stock data, calculate
    technical indicators, and prepare data for model training.
    """
    
    def __init__(self, symbols: List[str], start_date: str, end_date: str):
        """
        Initialize the stock data loader.
        
        Args:
            symbols: List of stock ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        self.symbols = symbols
        self.start_date = start_date
        self.end_date = end_date
        self.data = {}
    
    def fetch_data(self) -> dict:
        """
        Fetch historical stock data for all symbols.
        
        Returns:
            Dictionary mapping symbols to their data DataFrames
        """
        try:
            import yfinance as yf
            
            for symbol in self.symbols:
                ticker = yf.Ticker(symbol)
                df = ticker.history(start=self.start_date, end=self.end_date)
                self.data[symbol] = df
                
            return self.data
        except ImportError:
            print("yfinance not installed. Using simulated data.")
            return self._generate_simulated_data()
    
    def _generate_simulated_data(self) -> dict:
        """
        Generate simulated stock data for testing purposes.
        
        Returns:
            Dictionary with simulated stock data
        """
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq="D")
        
        for symbol in self.symbols:
            np.random.seed(hash(symbol) % (2**32))
            
            # Generate realistic price data with trend and volatility
            n = len(dates)
            trend = np.linspace(100, 150, n)
            volatility = np.random.randn(n) * 5
            prices = trend + volatility
            prices = np.maximum(prices, 1)  # Ensure positive prices
            
            df = pd.DataFrame(
                {
                    "Open": prices * (1 + np.random.randn(n) * 0.01),
                    "High": prices * (1 + np.abs(np.random.randn(n)) * 0.02),
                    "Low": prices * (1 - np.abs(np.random.randn(n)) * 0.02),
                    "Close": prices,
                    "Volume": np.random.randint(1000000, 10000000, n),
                },
                index=dates,
            )
            
            self.data[symbol] = df
        
        return self.data
    
    def calculate_technical_indicators(self, symbol: str) -> pd.DataFrame:
        """
        Calculate technical indicators for a given symbol.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            DataFrame with technical indicators
        """
        if symbol not in self.data:
            raise ValueError(f"Data for {symbol} not loaded")
        
        df = self.data[symbol].copy()
        
        # Moving averages
        df["SMA_20"] = df["Close"].rolling(window=20).mean()
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
        
        # MACD
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()
        
        # RSI
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df["BB_Middle"] = df["Close"].rolling(window=20).mean()
        bb_std = df["Close"].rolling(window=20).std()
        df["BB_Upper"] = df["BB_Middle"] + (bb_std * 2)
        df["BB_Lower"] = df["BB_Middle"] - (bb_std * 2)
        
        # Volume indicators
        df["Volume_MA"] = df["Volume"].rolling(window=20).mean()
        
        return df
    
    def prepare_sequences(
        self,
        symbol: str,
        sequence_length: int = 60,
        features: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequential data for time series models.
        
        Args:
            symbol: Stock ticker symbol
            sequence_length: Length of input sequences
            features: List of feature column names to use
            
        Returns:
            Tuple of (X, y) arrays for model training
        """
        df = self.calculate_technical_indicators(symbol)
        df = df.dropna()
        
        if features is None:
            features = ["Open", "High", "Low", "Close", "Volume"]
        
        data = df[features].values
        
        X, y = [], []
        for i in range(len(data) - sequence_length):
            X.append(data[i : i + sequence_length])
            y.append(data[i + sequence_length, features.index("Close")])
        
        return np.array(X), np.array(y)
