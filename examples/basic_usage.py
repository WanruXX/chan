"""Basic usage example for the Chan framework."""

from chan import LSTMPredictor, StockDataLoader, FeatureEngineer, DataPreprocessor
from chan.config import Config
import torch


def main():
    """Demonstrate basic usage of the Chan framework."""
    
    # 1. Configure the system
    print("=== Chan Quantitative Analysis Framework - Basic Example ===\n")
    
    config = Config()
    config.symbols = ["AAPL"]
    config.start_date = "2022-01-01"
    config.end_date = "2023-12-31"
    config.sequence_length = 30
    config.num_epochs = 5  # Reduced for quick demo
    
    print(f"Configuration: {config.symbols} from {config.start_date} to {config.end_date}")
    
    # 2. Load stock data
    print("\n1. Loading stock data...")
    stock_loader = StockDataLoader(
        config.symbols,
        config.start_date,
        config.end_date,
    )
    stock_loader.fetch_data()
    print(f"   Loaded data for {len(stock_loader.data)} symbols")
    
    # 3. Calculate technical indicators
    print("\n2. Calculating technical indicators...")
    symbol = config.symbols[0]
    df_with_indicators = stock_loader.calculate_technical_indicators(symbol)
    print(f"   Generated {len(df_with_indicators.columns)} features")
    print(f"   Features: {list(df_with_indicators.columns)[:10]}...")
    
    # 4. Prepare sequences for training
    print("\n3. Preparing sequences...")
    features = ["Open", "High", "Low", "Close", "Volume"]
    X, y = stock_loader.prepare_sequences(symbol, config.sequence_length, features)
    print(f"   Input shape: {X.shape}, Output shape: {y.shape}")
    
    # 5. Preprocess data
    print("\n4. Preprocessing data...")
    preprocessor = DataPreprocessor(test_size=0.2, validation_size=0.1)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
        X, y, shuffle=False
    )
    print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # 6. Scale features
    print("\n5. Scaling features...")
    feature_engineer = FeatureEngineer(scaling_method="standard")
    X_train_scaled = feature_engineer.scale_features(
        X_train.reshape(-1, X_train.shape[-1]), fit=True
    ).reshape(X_train.shape)
    print(f"   Scaling complete using {feature_engineer.scaling_method} method")
    
    # 7. Create PyTorch model
    print("\n6. Building LSTM model...")
    model = LSTMPredictor(
        input_size=X_train.shape[-1],
        hidden_size=64,
        num_layers=2,
        output_size=1,
        dropout=0.2,
    )
    print(f"   Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # 8. Quick inference test
    print("\n7. Testing model inference...")
    model.eval()
    X_sample = torch.tensor(X_train_scaled[:5], dtype=torch.float32)
    with torch.no_grad():
        predictions = model(X_sample)
    print(f"   Sample predictions shape: {predictions.shape}")
    print(f"   Sample predictions: {predictions.squeeze().numpy()}")
    
    print("\n=== Example Complete ===")
    print("\nNext steps:")
    print("1. Run main.py for full training pipeline")
    print("2. Explore examples/advanced_usage.py for more features")
    print("3. Check documentation for API reference")


if __name__ == "__main__":
    main()
