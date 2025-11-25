"""Tests for model implementations."""

import pytest
import torch
from chan.models import LSTMPredictor, TransformerPredictor


class TestLSTMPredictor:
    """Test cases for LSTM predictor."""
    
    def test_initialization(self):
        """Test model initialization."""
        model = LSTMPredictor(
            input_size=5,
            hidden_size=64,
            num_layers=2,
            output_size=1,
            dropout=0.2,
        )
        assert model.input_size == 5
        assert model.hidden_size == 64
        assert model.num_layers == 2
    
    def test_forward_pass(self):
        """Test forward pass with dummy data."""
        model = LSTMPredictor(input_size=5, hidden_size=32, num_layers=1)
        
        # Create dummy input (batch_size=2, seq_length=10, input_size=5)
        x = torch.randn(2, 10, 5)
        output = model(x)
        
        assert output.shape == (2, 1)
    
    def test_predict(self):
        """Test prediction method."""
        model = LSTMPredictor(input_size=5, hidden_size=32, num_layers=1)
        
        x = torch.randn(2, 10, 5)
        predictions = model.predict(x)
        
        assert predictions.shape == (2, 1)


class TestTransformerPredictor:
    """Test cases for Transformer predictor."""
    
    def test_initialization(self):
        """Test model initialization."""
        model = TransformerPredictor(
            input_size=5,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=256,
            output_size=1,
            dropout=0.1,
        )
        assert model.input_size == 5
        assert model.d_model == 64
    
    def test_forward_pass(self):
        """Test forward pass with dummy data."""
        model = TransformerPredictor(
            input_size=5,
            d_model=64,
            nhead=4,
            num_layers=2,
        )
        
        # Create dummy input (batch_size=2, seq_length=10, input_size=5)
        x = torch.randn(2, 10, 5)
        output = model(x)
        
        assert output.shape == (2, 1)
    
    def test_predict(self):
        """Test prediction method."""
        model = TransformerPredictor(input_size=5, d_model=64, nhead=4)
        
        x = torch.randn(2, 10, 5)
        predictions = model.predict(x)
        
        assert predictions.shape == (2, 1)
