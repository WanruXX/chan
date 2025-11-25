# Chan - Quantitative Analysis Framework

A PyTorch-based quantitative analysis framework for processing massive stock and economy data, building sophisticated quantitative analysis algorithms.

## Overview

Chan is a comprehensive framework that leverages PyTorch's deep learning capabilities to analyze financial time series data. It provides tools for:

- **Data Loading**: Fetch and process stock market and economic indicator data
- **Feature Engineering**: Create technical indicators and derived features
- **Deep Learning Models**: LSTM and Transformer architectures for prediction
- **Quantitative Analysis**: Build and evaluate trading strategies

## Features

### 🚀 Core Capabilities

- **Multiple Model Architectures**
  - LSTM-based predictors for time series forecasting
  - Transformer models with multi-head attention
  - Configurable architectures with flexible hyperparameters

- **Comprehensive Data Processing**
  - Stock market data integration (via yfinance)
  - Economic indicators (via FRED API)
  - Technical indicator calculation (SMA, EMA, MACD, RSI, Bollinger Bands)
  - Automatic data cleaning and preprocessing

- **Advanced Feature Engineering**
  - Momentum features (ROC, momentum indicators)
  - Volatility measures (historical, Parkinson's volatility)
  - Trend analysis features
  - Volume-based indicators (OBV, volume ratios)

- **Robust Training Pipeline**
  - Automated train/validation/test splitting
  - Early stopping and model checkpointing
  - GPU acceleration support
  - Batch processing with PyTorch DataLoaders

## Installation

### Prerequisites

- Python 3.8 or higher
- PyTorch 2.0 or higher

### Install from source

```bash
git clone https://github.com/WanruXX/chan.git
cd chan
pip install -r requirements.txt
pip install -e .
```

## Quick Start

### Basic Usage

```python
from chan import LSTMPredictor, StockDataLoader
from chan.config import Config

# Configure the framework
config = Config()
config.symbols = ["AAPL", "GOOGL", "MSFT"]
config.start_date = "2020-01-01"
config.end_date = "2023-12-31"

# Load stock data
loader = StockDataLoader(config.symbols, config.start_date, config.end_date)
loader.fetch_data()

# Calculate technical indicators
df = loader.calculate_technical_indicators("AAPL")

# Prepare sequences for model training
X, y = loader.prepare_sequences("AAPL", sequence_length=60)

# Create and train LSTM model
model = LSTMPredictor(input_size=5, hidden_size=128, num_layers=2)
# ... training code ...
```

### Run Complete Pipeline

```bash
# Run the main application
python main.py

# Run basic example
python examples/basic_usage.py

# Run advanced example with Transformer
python examples/advanced_usage.py
```

## Architecture

### Project Structure

```
chan/
├── chan/                      # Main package
│   ├── models/               # PyTorch model implementations
│   │   ├── lstm_predictor.py
│   │   └── transformer_predictor.py
│   ├── data/                 # Data loading modules
│   │   ├── stock_loader.py
│   │   └── economy_loader.py
│   ├── utils/                # Utility functions
│   │   ├── feature_engineer.py
│   │   └── preprocessor.py
│   └── config/               # Configuration management
│       └── settings.py
├── examples/                 # Example scripts
│   ├── basic_usage.py
│   └── advanced_usage.py
├── tests/                    # Test suite
├── main.py                   # Main application
├── requirements.txt          # Dependencies
└── setup.py                  # Package setup
```

### Models

#### LSTM Predictor
- Multi-layer LSTM architecture
- Configurable hidden size and number of layers
- Dropout for regularization
- Fully connected output layers

#### Transformer Predictor
- Multi-head self-attention mechanism
- Positional encoding for sequence information
- Configurable attention heads and layers
- Feed-forward networks with residual connections

## Configuration

The framework uses a flexible configuration system:

```python
from chan.config import Config

config = Config()

# Data settings
config.symbols = ["AAPL", "GOOGL"]
config.start_date = "2020-01-01"
config.end_date = "2023-12-31"
config.sequence_length = 60

# Model settings
config.model_type = "transformer"  # or "lstm"
config.hidden_size = 128
config.num_layers = 4

# Training settings
config.batch_size = 32
config.learning_rate = 0.001
config.num_epochs = 100
```

## Data Sources

- **Stock Data**: Yahoo Finance (via yfinance)
- **Economic Data**: Federal Reserve Economic Data (via pandas-datareader)

If external APIs are unavailable, the framework automatically generates simulated data for testing.

## Requirements

See `requirements.txt` for full dependencies:

- torch>=2.0.0
- numpy>=1.24.0
- pandas>=2.0.0
- scikit-learn>=1.3.0
- yfinance>=0.2.0
- pandas-datareader>=0.10.0
- matplotlib>=3.7.0

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black chan/
flake8 chan/
```

## Use Cases

1. **Stock Price Prediction**: Forecast future stock prices using historical data
2. **Trading Signal Generation**: Identify buy/sell signals based on technical indicators
3. **Risk Assessment**: Analyze volatility and market trends
4. **Portfolio Optimization**: Evaluate multiple securities simultaneously
5. **Economic Impact Analysis**: Correlate economic indicators with market movements

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License.

## Acknowledgments

Built with PyTorch, pandas, and scikit-learn.