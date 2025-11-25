"""Feature engineering utilities for quantitative analysis."""

import numpy as np
import pandas as pd
from typing import List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class FeatureEngineer:
    """
    Feature engineering utilities for financial data.
    
    Provides methods to create, transform, and select features for
    quantitative analysis models.
    """
    
    def __init__(self, scaling_method: str = "standard"):
        """
        Initialize the feature engineer.
        
        Args:
            scaling_method: Method for scaling features ('standard' or 'minmax')
        """
        self.scaling_method = scaling_method
        self.scaler = None
        
        if scaling_method == "standard":
            self.scaler = StandardScaler()
        elif scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("scaling_method must be 'standard' or 'minmax'")
    
    def create_momentum_features(self, df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
        """
        Create momentum-based features.
        
        Args:
            df: Input DataFrame
            price_col: Name of the price column
            
        Returns:
            DataFrame with momentum features
        """
        result = df.copy()
        
        # Rate of change
        for period in [1, 5, 10, 20]:
            result[f"ROC_{period}"] = result[price_col].pct_change(periods=period)
        
        # Momentum
        for period in [5, 10, 20]:
            result[f"Momentum_{period}"] = result[price_col] - result[price_col].shift(period)
        
        return result
    
    def create_volatility_features(self, df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
        """
        Create volatility-based features.
        
        Args:
            df: Input DataFrame
            price_col: Name of the price column
            
        Returns:
            DataFrame with volatility features
        """
        result = df.copy()
        
        # Historical volatility
        returns = result[price_col].pct_change()
        for window in [10, 20, 30]:
            result[f"Volatility_{window}"] = returns.rolling(window=window).std()
        
        # Parkinson's volatility (using High and Low)
        if "High" in result.columns and "Low" in result.columns:
            result["Parkinson_Volatility"] = np.sqrt(
                (1 / (4 * np.log(2))) * 
                (np.log(result["High"] / result["Low"]) ** 2)
            )
        
        return result
    
    def create_trend_features(self, df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
        """
        Create trend-based features.
        
        Args:
            df: Input DataFrame
            price_col: Name of the price column
            
        Returns:
            DataFrame with trend features
        """
        result = df.copy()
        
        # Price vs moving averages
        for window in [20, 50, 200]:
            ma = result[price_col].rolling(window=window).mean()
            result[f"Price_vs_MA{window}"] = (result[price_col] - ma) / ma
        
        # Trend strength
        for window in [10, 20]:
            result[f"Trend_{window}"] = result[price_col].rolling(window=window).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0]
            )
        
        return result
    
    def create_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create volume-based features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with volume features
        """
        result = df.copy()
        
        if "Volume" not in result.columns:
            return result
        
        # Volume change
        result["Volume_Change"] = result["Volume"].pct_change()
        
        # Volume moving average ratio
        for window in [10, 20]:
            vol_ma = result["Volume"].rolling(window=window).mean()
            result[f"Volume_vs_MA{window}"] = result["Volume"] / vol_ma
        
        # On-Balance Volume (OBV)
        if "Close" in result.columns:
            result["OBV"] = (
                np.sign(result["Close"].diff()) * result["Volume"]
            ).cumsum()
        
        return result
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all available features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with all features
        """
        result = df.copy()
        
        result = self.create_momentum_features(result)
        result = self.create_volatility_features(result)
        result = self.create_trend_features(result)
        result = self.create_volume_features(result)
        
        return result
    
    def scale_features(self, data: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Scale features using the specified scaling method.
        
        Args:
            data: Input data array
            fit: Whether to fit the scaler (True for training data)
            
        Returns:
            Scaled data array
        """
        if fit:
            return self.scaler.fit_transform(data)
        else:
            return self.scaler.transform(data)
    
    def select_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        threshold: float = 0.1
    ) -> List[str]:
        """
        Select features based on correlation with target.
        
        Args:
            df: Input DataFrame
            target_col: Name of the target column
            threshold: Minimum correlation threshold
            
        Returns:
            List of selected feature names
        """
        correlations = df.corr()[target_col].abs()
        selected = correlations[correlations > threshold].index.tolist()
        selected.remove(target_col)
        
        return selected
