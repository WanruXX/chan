# Chan Framework Architecture

## Overview

The Chan quantitative analysis framework is built on PyTorch and provides a comprehensive pipeline for processing financial data and building quantitative trading algorithms.

## Core Components

### 1. Data Layer (`chan/data/`)

#### StockDataLoader
- Fetches historical stock data from Yahoo Finance
- Calculates technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands)
- Prepares sequential data for time series models
- Supports multiple stock symbols
- Falls back to simulated data for testing

#### EconomyDataLoader
- Fetches economic indicators from FRED
- Merges multiple indicators into single DataFrame
- Calculates correlations between indicators
- Supports resampling for different time frequencies

### 2. Model Layer (`chan/models/`)

#### LSTMPredictor
**Architecture:**
- Multi-layer LSTM for capturing temporal dependencies
- Fully connected layers for prediction
- Dropout for regularization

**Parameters:**
- input_size: Number of features
- hidden_size: LSTM hidden units (default: 128)
- num_layers: Number of stacked LSTM layers (default: 2)
- dropout: Regularization rate (default: 0.2)

**Use Case:** Best for shorter sequences and when computational resources are limited

#### TransformerPredictor
**Architecture:**
- Multi-head self-attention mechanism
- Positional encoding for sequence information
- Feed-forward networks with residual connections
- Layer normalization

**Parameters:**
- input_size: Number of features
- d_model: Model dimension (default: 128)
- nhead: Number of attention heads (default: 8)
- num_layers: Number of transformer layers (default: 4)
- dim_feedforward: FFN dimension (default: 512)

**Use Case:** Better for longer sequences and capturing complex patterns

### 3. Utility Layer (`chan/utils/`)

#### FeatureEngineer
**Capabilities:**
- Momentum features (ROC, momentum indicators)
- Volatility measures (historical, Parkinson's)
- Trend analysis (price vs MA, trend strength)
- Volume indicators (OBV, volume ratios)
- Feature scaling (standard, min-max)
- Feature selection based on correlation

#### DataPreprocessor
**Capabilities:**
- Missing value handling (ffill, bfill, drop, interpolate)
- Outlier removal using standard deviation
- Data splitting (train/validation/test)
- PyTorch tensor conversion
- DataLoader creation
- Price normalization (log returns, percentage change)

### 4. Configuration Layer (`chan/config/`)

#### Config
**Settings:**
- Data parameters (symbols, dates, sequence length)
- Model parameters (architecture, hyperparameters)
- Training parameters (batch size, learning rate, epochs)
- Feature engineering options
- Device configuration (CPU/GPU)

## Data Flow

```
1. Data Loading
   ├── StockDataLoader.fetch_data()
   ├── EconomyDataLoader.fetch_data()
   └── Technical indicator calculation

2. Feature Engineering
   ├── FeatureEngineer.create_all_features()
   ├── Feature selection
   └── Feature scaling

3. Data Preprocessing
   ├── DataPreprocessor.handle_missing_values()
   ├── Sequence preparation
   ├── Train/val/test split
   └── DataLoader creation

4. Model Training
   ├── Model initialization (LSTM or Transformer)
   ├── Training loop with validation
   ├── Early stopping
   └── Model checkpointing

5. Evaluation
   ├── Test set prediction
   ├── Metric calculation (MSE, MAE, RMSE)
   └── Results visualization
```

## Model Training Pipeline

### QuantitativeAnalyzer Class

The main orchestrator in `main.py` that handles:

1. **Initialization**
   - Load configuration
   - Initialize data loaders
   - Setup feature engineer and preprocessor

2. **Data Loading**
   - Fetch stock and economic data
   - Cache data for reuse

3. **Data Preparation**
   - Calculate features
   - Create sequences
   - Split and scale data
   - Create DataLoaders

4. **Model Building**
   - Select architecture (LSTM or Transformer)
   - Initialize with configured parameters
   - Move to appropriate device (CPU/GPU)

5. **Training**
   - Forward pass
   - Loss calculation (MSE)
   - Backpropagation
   - Optimizer step
   - Validation
   - Early stopping check

6. **Evaluation**
   - Test set inference
   - Metric calculation
   - Results reporting

## Technical Indicators

### Trend Indicators
- **SMA (Simple Moving Average)**: 20, 50, 200-day periods
- **EMA (Exponential Moving Average)**: 12, 26-day periods

### Momentum Indicators
- **MACD**: Difference between 12-day and 26-day EMA
- **Signal Line**: 9-day EMA of MACD
- **ROC (Rate of Change)**: 1, 5, 10, 20-day periods

### Volatility Indicators
- **RSI (Relative Strength Index)**: 14-day period
- **Bollinger Bands**: 20-day SMA ± 2 standard deviations
- **Historical Volatility**: Rolling standard deviation of returns
- **Parkinson's Volatility**: Using high-low price range

### Volume Indicators
- **Volume MA**: 20-day moving average
- **OBV (On-Balance Volume)**: Cumulative volume flow

## Model Architectures

### LSTM Network Structure
```
Input (batch, seq_len, input_size)
    ↓
LSTM Layers (num_layers stacks)
    ↓
Take last output (batch, hidden_size)
    ↓
FC Layer 1 (hidden_size → hidden_size/2)
    ↓
ReLU + Dropout
    ↓
FC Layer 2 (hidden_size/2 → output_size)
    ↓
Output (batch, output_size)
```

### Transformer Network Structure
```
Input (batch, seq_len, input_size)
    ↓
Linear Projection (input_size → d_model)
    ↓
Positional Encoding
    ↓
Transformer Encoder (num_layers stacks)
    ├── Multi-Head Attention
    ├── Layer Normalization
    ├── Feed-Forward Network
    └── Layer Normalization
    ↓
Take last output (batch, d_model)
    ↓
Output Projection (d_model → output_size)
    ↓
Output (batch, output_size)
```

## Extensibility

### Adding New Models
1. Create new model class in `chan/models/`
2. Inherit from `nn.Module`
3. Implement `forward()` and `predict()` methods
4. Update `chan/models/__init__.py`
5. Add model type to `QuantitativeAnalyzer.build_model()`

### Adding New Data Sources
1. Create new loader class in `chan/data/`
2. Implement `fetch_data()` method
3. Add data transformation methods
4. Update `chan/data/__init__.py`
5. Integrate into `QuantitativeAnalyzer`

### Adding New Features
1. Add feature calculation method in `FeatureEngineer`
2. Update `create_all_features()` to include new features
3. Document feature in docstring

## Dependencies

- **PyTorch**: Deep learning framework
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation
- **scikit-learn**: Preprocessing and metrics
- **yfinance**: Stock data fetching
- **pandas-datareader**: Economic data fetching

## Performance Considerations

1. **GPU Acceleration**: Use CUDA when available
2. **Batch Processing**: Process multiple sequences in batches
3. **Data Caching**: Cache loaded data to avoid repeated fetches
4. **Early Stopping**: Prevent overtraining
5. **Vectorized Operations**: Use NumPy/Pandas for efficient computations

## Best Practices

1. **Data Quality**: Always check for missing values and outliers
2. **Feature Scaling**: Scale features before training
3. **Validation**: Use validation set for hyperparameter tuning
4. **Model Selection**: Start with LSTM, try Transformer for complex patterns
5. **Regular Checkpointing**: Save models during training
6. **Experiment Tracking**: Log hyperparameters and results
