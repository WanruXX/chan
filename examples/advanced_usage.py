"""Advanced usage example demonstrating multiple features."""

from chan import TransformerPredictor, StockDataLoader, EconomyDataLoader
from chan import FeatureEngineer, DataPreprocessor
from chan.config import Config
import torch
import numpy as np


def main():
    """Demonstrate advanced features of the Chan framework."""
    
    print("=== Chan Quantitative Analysis Framework - Advanced Example ===\n")
    
    # Custom configuration
    config = Config()
    config.symbols = ["AAPL", "GOOGL"]
    config.start_date = "2021-01-01"
    config.end_date = "2023-12-31"
    config.model_type = "transformer"
    config.sequence_length = 60
    
    # 1. Load multiple data sources
    print("1. Loading multiple data sources...")
    
    stock_loader = StockDataLoader(
        config.symbols,
        config.start_date,
        config.end_date,
    )
    stock_loader.fetch_data()
    
    economy_loader = EconomyDataLoader(
        ["GDP", "UNRATE"],
        config.start_date,
        config.end_date,
    )
    economy_loader.fetch_data()
    
    print(f"   Stock data: {len(stock_loader.data)} symbols")
    print(f"   Economic data: {len(economy_loader.data)} indicators")
    
    # 2. Advanced feature engineering
    print("\n2. Creating advanced features...")
    
    feature_engineer = FeatureEngineer(scaling_method="minmax")
    
    symbol = config.symbols[0]
    df = stock_loader.data[symbol].copy()
    
    # Create all types of features
    df = feature_engineer.create_momentum_features(df)
    df = feature_engineer.create_volatility_features(df)
    df = feature_engineer.create_trend_features(df)
    df = feature_engineer.create_volume_features(df)
    
    print(f"   Total features generated: {len(df.columns)}")
    
    # 3. Feature selection
    print("\n3. Performing feature selection...")
    
    df_clean = df.dropna()
    if len(df_clean) > 0:
        selected_features = feature_engineer.select_features(
            df_clean,
            target_col="Close",
            threshold=0.05,
        )
        print(f"   Selected {len(selected_features)} features with correlation > 0.05")
        print(f"   Top features: {selected_features[:5]}")
    
    # 4. Economic indicator analysis
    print("\n4. Analyzing economic indicators...")
    
    economy_df = economy_loader.merge_indicators()
    print(f"   Merged economic data shape: {economy_df.shape}")
    
    correlations = economy_loader.calculate_correlations()
    print(f"   Correlation matrix:\n{correlations}")
    
    # 5. Transformer model
    print("\n5. Building Transformer model...")
    
    features = ["Open", "High", "Low", "Close", "Volume"]
    X, y = stock_loader.prepare_sequences(symbol, config.sequence_length, features)
    
    model = TransformerPredictor(
        input_size=X.shape[-1],
        d_model=config.d_model,
        nhead=config.nhead,
        num_layers=4,
        dim_feedforward=config.dim_feedforward,
        output_size=1,
        dropout=config.dropout,
    )
    
    print(f"   Transformer model created")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"   Architecture: d_model={config.d_model}, nhead={config.nhead}")
    
    # 6. Batch processing
    print("\n6. Processing multiple symbols...")
    
    results = {}
    for sym in config.symbols[:2]:  # Process first 2 symbols
        X, y = stock_loader.prepare_sequences(sym, config.sequence_length, features)
        results[sym] = {
            "samples": len(X),
            "features": X.shape[-1],
            "sequence_length": X.shape[1],
        }
        print(f"   {sym}: {results[sym]}")
    
    # 7. Data preprocessing with outlier removal
    print("\n7. Advanced data preprocessing...")
    
    preprocessor = DataPreprocessor(test_size=0.2, validation_size=0.1)
    
    # Remove outliers
    df_no_outliers = preprocessor.remove_outliers(
        df[["Close", "Volume"]].dropna(),
        n_std=2.5
    )
    print(f"   Original data points: {len(df)}")
    print(f"   After outlier removal: {len(df_no_outliers)}")
    
    # 8. Model comparison
    print("\n8. Comparing model architectures...")
    
    lstm_model = torch.nn.LSTM(
        input_size=5,
        hidden_size=128,
        num_layers=2,
        batch_first=True,
    )
    
    lstm_params = sum(p.numel() for p in lstm_model.parameters())
    transformer_params = sum(p.numel() for p in model.parameters())
    
    print(f"   LSTM parameters: {lstm_params:,}")
    print(f"   Transformer parameters: {transformer_params:,}")
    print(f"   Difference: {abs(transformer_params - lstm_params):,}")
    
    print("\n=== Advanced Example Complete ===")
    print("\nKey features demonstrated:")
    print("- Multiple data sources (stocks + economy)")
    print("- Advanced feature engineering")
    print("- Feature selection")
    print("- Transformer architecture")
    print("- Batch processing")
    print("- Outlier removal")
    print("- Model comparison")


if __name__ == "__main__":
    main()
