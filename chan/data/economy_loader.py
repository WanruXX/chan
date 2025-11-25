"""Economy data loader for fetching and processing economic indicators."""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict
from datetime import datetime


class EconomyDataLoader:
    """
    Load and preprocess economic indicators for quantitative analysis.
    
    This class provides methods to fetch economic data such as GDP, inflation,
    interest rates, and prepare them for model training.
    """
    
    def __init__(self, indicators: List[str], start_date: str, end_date: str):
        """
        Initialize the economy data loader.
        
        Args:
            indicators: List of economic indicator names
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        self.indicators = indicators
        self.start_date = start_date
        self.end_date = end_date
        self.data = {}
    
    def fetch_data(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch economic indicator data.
        
        Returns:
            Dictionary mapping indicators to their data DataFrames
        """
        try:
            import pandas_datareader as pdr
            
            for indicator in self.indicators:
                try:
                    df = pdr.get_data_fred(indicator, self.start_date, self.end_date)
                    self.data[indicator] = df
                except Exception as e:
                    print(f"Error fetching {indicator}: {e}")
                    self.data[indicator] = self._generate_simulated_indicator(
                        indicator
                    )
            
            return self.data
        except ImportError:
            print("pandas_datareader not installed. Using simulated data.")
            return self._generate_simulated_data()
    
    def _generate_simulated_indicator(self, indicator: str) -> pd.DataFrame:
        """
        Generate simulated data for a single indicator.
        
        Args:
            indicator: Indicator name
            
        Returns:
            DataFrame with simulated indicator data
        """
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq="D")
        
        np.random.seed(hash(indicator) % (2**32))
        
        # Generate realistic economic indicator data
        n = len(dates)
        trend = np.linspace(2, 3, n)  # Slow growth trend
        noise = np.random.randn(n) * 0.1
        values = trend + noise
        
        df = pd.DataFrame({indicator: values}, index=dates)
        
        return df
    
    def _generate_simulated_data(self) -> Dict[str, pd.DataFrame]:
        """
        Generate simulated economic indicator data.
        
        Returns:
            Dictionary with simulated indicator data
        """
        for indicator in self.indicators:
            self.data[indicator] = self._generate_simulated_indicator(indicator)
        
        return self.data
    
    def merge_indicators(self) -> pd.DataFrame:
        """
        Merge all economic indicators into a single DataFrame.
        
        Returns:
            DataFrame with all indicators
        """
        if not self.data:
            self.fetch_data()
        
        merged_df = pd.DataFrame()
        
        for indicator, df in self.data.items():
            if merged_df.empty:
                merged_df = df
            else:
                merged_df = merged_df.join(df, how="outer")
        
        # Forward fill missing values
        merged_df = merged_df.fillna(method="ffill")
        merged_df = merged_df.fillna(method="bfill")
        
        return merged_df
    
    def calculate_changes(self, indicator: str, periods: int = 1) -> pd.Series:
        """
        Calculate period-over-period changes for an indicator.
        
        Args:
            indicator: Indicator name
            periods: Number of periods for change calculation
            
        Returns:
            Series with calculated changes
        """
        if indicator not in self.data:
            raise ValueError(f"Data for {indicator} not loaded")
        
        df = self.data[indicator]
        return df.pct_change(periods=periods)
    
    def calculate_correlations(self) -> pd.DataFrame:
        """
        Calculate correlations between all indicators.
        
        Returns:
            DataFrame with correlation matrix
        """
        merged_df = self.merge_indicators()
        return merged_df.corr()
    
    def prepare_features(
        self, resample_freq: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Prepare economic features for model training.
        
        Args:
            resample_freq: Frequency for resampling (e.g., 'W', 'M')
            
        Returns:
            DataFrame with prepared features
        """
        merged_df = self.merge_indicators()
        
        if resample_freq:
            merged_df = merged_df.resample(resample_freq).mean()
        
        # Add derived features
        for col in merged_df.columns:
            merged_df[f"{col}_pct_change"] = merged_df[col].pct_change()
            merged_df[f"{col}_rolling_mean"] = merged_df[col].rolling(window=7).mean()
        
        merged_df = merged_df.dropna()
        
        return merged_df
