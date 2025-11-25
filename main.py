"""Main application for the Chan quantitative analysis framework."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Optional
import os

from chan.config import Config
from chan.data import StockDataLoader, EconomyDataLoader
from chan.models import LSTMPredictor, TransformerPredictor
from chan.utils import FeatureEngineer, DataPreprocessor


class QuantitativeAnalyzer:
    """
    Main class for quantitative analysis using PyTorch models.
    
    Orchestrates data loading, preprocessing, model training, and evaluation.
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the quantitative analyzer.
        
        Args:
            config: Configuration object (uses default if None)
        """
        self.config = config if config else Config()
        self.device = torch.device(self.config.device)
        
        # Initialize components
        self.stock_loader = None
        self.economy_loader = None
        self.feature_engineer = FeatureEngineer(self.config.scaling_method)
        self.preprocessor = DataPreprocessor(
            self.config.test_size, self.config.validation_size
        )
        self.model = None
        
    def load_data(self):
        """Load stock and economic data."""
        print("Loading stock data...")
        self.stock_loader = StockDataLoader(
            self.config.symbols,
            self.config.start_date,
            self.config.end_date,
        )
        self.stock_loader.fetch_data()
        
        print("Loading economic data...")
        self.economy_loader = EconomyDataLoader(
            self.config.economic_indicators,
            self.config.start_date,
            self.config.end_date,
        )
        self.economy_loader.fetch_data()
        
        print("Data loading complete.")
    
    def prepare_data(self, symbol: str):
        """
        Prepare data for model training.
        
        Args:
            symbol: Stock symbol to prepare data for
            
        Returns:
            Tuple of dataloaders (train, val, test)
        """
        print(f"Preparing data for {symbol}...")
        
        # Get sequential data
        features = ["Open", "High", "Low", "Close", "Volume"]
        X, y = self.stock_loader.prepare_sequences(
            symbol, self.config.sequence_length, features
        )
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.preprocessor.split_data(
            X, y, shuffle=False
        )
        
        # Scale features
        X_train_scaled = self.feature_engineer.scale_features(
            X_train.reshape(-1, X_train.shape[-1]), fit=True
        ).reshape(X_train.shape)
        
        X_val_scaled = self.feature_engineer.scale_features(
            X_val.reshape(-1, X_val.shape[-1]), fit=False
        ).reshape(X_val.shape)
        
        X_test_scaled = self.feature_engineer.scale_features(
            X_test.reshape(-1, X_test.shape[-1]), fit=False
        ).reshape(X_test.shape)
        
        # Create dataloaders
        train_loader, val_loader, test_loader = self.preprocessor.create_dataloaders(
            X_train_scaled,
            y_train,
            X_val_scaled,
            y_val,
            X_test_scaled,
            y_test,
            batch_size=self.config.batch_size,
        )
        
        print("Data preparation complete.")
        return train_loader, val_loader, test_loader
    
    def build_model(self, input_size: int):
        """
        Build the PyTorch model.
        
        Args:
            input_size: Number of input features
        """
        print(f"Building {self.config.model_type} model...")
        
        if self.config.model_type == "lstm":
            self.model = LSTMPredictor(
                input_size=input_size,
                hidden_size=self.config.hidden_size,
                num_layers=self.config.num_layers,
                output_size=1,
                dropout=self.config.dropout,
            )
        elif self.config.model_type == "transformer":
            self.model = TransformerPredictor(
                input_size=input_size,
                d_model=self.config.d_model,
                nhead=self.config.nhead,
                num_layers=self.config.num_layers,
                dim_feedforward=self.config.dim_feedforward,
                output_size=1,
                dropout=self.config.dropout,
            )
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
        
        self.model = self.model.to(self.device)
        print(f"Model built with {sum(p.numel() for p in self.model.parameters())} parameters.")
    
    def train(self, train_loader, val_loader):
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            
        Returns:
            Training history
        """
        print("Starting training...")
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        
        best_val_loss = float("inf")
        patience_counter = 0
        history = {"train_loss": [], "val_loss": []}
        
        for epoch in range(self.config.num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            
            print(f"Epoch {epoch+1}/{self.config.num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_model("best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        print("Training complete.")
        return history
    
    def evaluate(self, test_loader):
        """
        Evaluate the model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Test metrics
        """
        print("Evaluating model...")
        
        self.model.eval()
        criterion = nn.MSELoss()
        
        test_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                test_loss += loss.item()
                
                all_predictions.extend(outputs.squeeze().cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())
        
        test_loss /= len(test_loader)
        
        predictions = np.array(all_predictions)
        targets = np.array(all_targets)
        
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        
        print(f"Test Loss (MSE): {test_loss:.4f}")
        print(f"Test MAE: {mae:.4f}")
        print(f"Test RMSE: {rmse:.4f}")
        
        return {"mse": test_loss, "mae": mae, "rmse": rmse}
    
    def save_model(self, filename: str):
        """
        Save the model to disk.
        
        Args:
            filename: Name of the file to save
        """
        path = os.path.join(self.config.model_dir, filename)
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, filename: str, input_size: int):
        """
        Load a model from disk.
        
        Args:
            filename: Name of the file to load
            input_size: Number of input features
        """
        path = os.path.join(self.config.model_dir, filename)
        self.build_model(input_size)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")


def main():
    """Main function to run the quantitative analysis."""
    # Create configuration
    config = Config()
    
    # Create analyzer
    analyzer = QuantitativeAnalyzer(config)
    
    # Load data
    analyzer.load_data()
    
    # Prepare data for first symbol
    symbol = config.symbols[0]
    train_loader, val_loader, test_loader = analyzer.prepare_data(symbol)
    
    # Build model
    input_size = 5  # Open, High, Low, Close, Volume
    analyzer.build_model(input_size)
    
    # Train model
    history = analyzer.train(train_loader, val_loader)
    
    # Evaluate model
    metrics = analyzer.evaluate(test_loader)
    
    print("\nQuantitative Analysis Complete!")
    print(f"Final Test Metrics: {metrics}")


if __name__ == "__main__":
    main()
