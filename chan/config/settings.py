"""Configuration settings for the Chan framework."""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """
    Configuration class for the Chan quantitative analysis framework.
    
    Contains settings for data loading, model training, and analysis.
    """
    
    # Data settings
    symbols: List[str] = field(default_factory=lambda: ["AAPL", "GOOGL", "MSFT"])
    start_date: str = "2020-01-01"
    end_date: str = "2023-12-31"
    sequence_length: int = 60
    
    # Economic indicators (FRED codes)
    economic_indicators: List[str] = field(
        default_factory=lambda: ["GDP", "UNRATE", "CPIAUCSL", "DFF"]
    )
    
    # Model settings
    model_type: str = "lstm"  # 'lstm' or 'transformer'
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    
    # Transformer specific
    d_model: int = 128
    nhead: int = 8
    dim_feedforward: int = 512
    
    # Training settings
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 100
    early_stopping_patience: int = 10
    
    # Data split
    test_size: float = 0.2
    validation_size: float = 0.1
    
    # Feature engineering
    scaling_method: str = "standard"  # 'standard' or 'minmax'
    use_technical_indicators: bool = True
    
    # Paths
    data_dir: str = "data"
    model_dir: str = "models"
    results_dir: str = "results"
    
    # Device
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "Config":
        """
        Create a Config object from a dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters
            
        Returns:
            Config object
        """
        return cls(**config_dict)
    
    def to_dict(self) -> dict:
        """
        Convert Config object to dictionary.
        
        Returns:
            Dictionary with configuration parameters
        """
        return {
            "symbols": self.symbols,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "sequence_length": self.sequence_length,
            "economic_indicators": self.economic_indicators,
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "dim_feedforward": self.dim_feedforward,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "test_size": self.test_size,
            "validation_size": self.validation_size,
            "scaling_method": self.scaling_method,
            "use_technical_indicators": self.use_technical_indicators,
            "data_dir": self.data_dir,
            "model_dir": self.model_dir,
            "results_dir": self.results_dir,
            "device": self.device,
        }
