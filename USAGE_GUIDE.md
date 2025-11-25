# Chan Framework Usage Guide

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/WanruXX/chan.git
cd chan

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Basic Usage

```python
from chan import LSTMPredictor, StockDataLoader
from chan.config import Config

# 1. Create configuration
config = Config()
config.symbols = ["AAPL"]
config.start_date = "2022-01-01"
config.end_date = "2023-12-31"

# 2. Load data
loader = StockDataLoader(config.symbols, config.start_date, config.end_date)
loader.fetch_data()

# 3. Prepare sequences
X, y = loader.prepare_sequences("AAPL", sequence_length=60)

# 4. Create and use model
model = LSTMPredictor(input_size=5, hidden_size=128)
# ... training code ...
```

## Step-by-Step Tutorial

### 1. Data Loading and Exploration

```python
from chan.data import StockDataLoader, EconomyDataLoader

# Load stock data
stock_loader = StockDataLoader(
    symbols=["AAPL", "GOOGL", "MSFT"],
    start_date="2020-01-01",
    end_date="2023-12-31"
)
stock_data = stock_loader.fetch_data()

# Explore the data
print(f"Loaded {len(stock_data)} symbols")
print(stock_data["AAPL"].head())

# Load economic data
economy_loader = EconomyDataLoader(
    indicators=["GDP", "UNRATE", "CPIAUCSL"],
    start_date="2020-01-01",
    end_date="2023-12-31"
)
economy_data = economy_loader.fetch_data()
```

### 2. Technical Indicators

```python
# Calculate technical indicators for a symbol
symbol = "AAPL"
df_indicators = stock_loader.calculate_technical_indicators(symbol)

# View available indicators
print(df_indicators.columns.tolist())
# Output: ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50', 
#          'EMA_12', 'EMA_26', 'MACD', 'Signal_Line', 'RSI', 'BB_Middle', 
#          'BB_Upper', 'BB_Lower', 'Volume_MA']

# Plot indicators
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Price and moving averages
axes[0].plot(df_indicators.index, df_indicators['Close'], label='Close')
axes[0].plot(df_indicators.index, df_indicators['SMA_20'], label='SMA 20')
axes[0].plot(df_indicators.index, df_indicators['SMA_50'], label='SMA 50')
axes[0].legend()
axes[0].set_title('Price and Moving Averages')

# RSI
axes[1].plot(df_indicators.index, df_indicators['RSI'])
axes[1].axhline(y=70, color='r', linestyle='--', label='Overbought')
axes[1].axhline(y=30, color='g', linestyle='--', label='Oversold')
axes[1].legend()
axes[1].set_title('RSI')

# Volume
axes[2].bar(df_indicators.index, df_indicators['Volume'])
axes[2].set_title('Trading Volume')

plt.tight_layout()
plt.savefig('indicators.png')
```

### 3. Feature Engineering

```python
from chan.utils import FeatureEngineer

# Initialize feature engineer
fe = FeatureEngineer(scaling_method="standard")

# Load raw data
df = stock_data["AAPL"].copy()

# Create all types of features
df = fe.create_momentum_features(df)
df = fe.create_volatility_features(df)
df = fe.create_trend_features(df)
df = fe.create_volume_features(df)

print(f"Created {len(df.columns)} features")

# Select important features
selected_features = fe.select_features(
    df.dropna(),
    target_col="Close",
    threshold=0.1  # Correlation threshold
)
print(f"Selected {len(selected_features)} features with correlation > 0.1")
```

### 4. Data Preprocessing

```python
from chan.utils import DataPreprocessor

# Initialize preprocessor
preprocessor = DataPreprocessor(test_size=0.2, validation_size=0.1)

# Prepare sequences
features = ["Open", "High", "Low", "Close", "Volume"]
X, y = stock_loader.prepare_sequences("AAPL", sequence_length=60, features=features)

# Split data
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
    X, y, shuffle=False  # Don't shuffle time series
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Scale features
X_train_scaled = fe.scale_features(
    X_train.reshape(-1, X_train.shape[-1]), fit=True
).reshape(X_train.shape)

X_val_scaled = fe.scale_features(
    X_val.reshape(-1, X_val.shape[-1]), fit=False
).reshape(X_val.shape)

X_test_scaled = fe.scale_features(
    X_test.reshape(-1, X_test.shape[-1]), fit=False
).reshape(X_test.shape)

# Create DataLoaders
train_loader, val_loader, test_loader = preprocessor.create_dataloaders(
    X_train_scaled, y_train,
    X_val_scaled, y_val,
    X_test_scaled, y_test,
    batch_size=32
)
```

### 5. Model Training - LSTM

```python
import torch
import torch.nn as nn
import torch.optim as optim
from chan.models import LSTMPredictor

# Initialize model
model = LSTMPredictor(
    input_size=5,
    hidden_size=128,
    num_layers=2,
    output_size=1,
    dropout=0.2
)

# Setup training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 50
best_val_loss = float('inf')

for epoch in range(num_epochs):
    # Training phase
    model.train()
    train_loss = 0.0
    
    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs.squeeze(), batch_y)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            val_loss += loss.item()
    
    train_loss /= len(train_loader)
    val_loss /= len(val_loader)
    
    print(f"Epoch {epoch+1}/{num_epochs} - "
          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pt")
```

### 6. Model Training - Transformer

```python
from chan.models import TransformerPredictor

# Initialize transformer model
model = TransformerPredictor(
    input_size=5,
    d_model=128,
    nhead=8,
    num_layers=4,
    dim_feedforward=512,
    output_size=1,
    dropout=0.1
)

# Training code is the same as LSTM
# ... (use the training loop from step 5)
```

### 7. Model Evaluation

```python
import numpy as np

# Load best model
model.load_state_dict(torch.load("best_model.pt"))
model.eval()

# Make predictions
all_predictions = []
all_targets = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        
        outputs = model(batch_X)
        all_predictions.extend(outputs.squeeze().cpu().numpy())
        all_targets.extend(batch_y.cpu().numpy())

predictions = np.array(all_predictions)
targets = np.array(all_targets)

# Calculate metrics
mse = np.mean((predictions - targets) ** 2)
mae = np.mean(np.abs(predictions - targets))
rmse = np.sqrt(mse)

print(f"Test MSE: {mse:.4f}")
print(f"Test MAE: {mae:.4f}")
print(f"Test RMSE: {rmse:.4f}")

# Plot predictions vs actual
plt.figure(figsize=(12, 6))
plt.plot(targets, label='Actual', alpha=0.7)
plt.plot(predictions, label='Predicted', alpha=0.7)
plt.xlabel('Sample')
plt.ylabel('Price')
plt.title('Predictions vs Actual Prices')
plt.legend()
plt.savefig('predictions.png')
```

### 8. Using the Complete Pipeline

```python
from main import QuantitativeAnalyzer
from chan.config import Config

# Create custom configuration
config = Config()
config.symbols = ["AAPL"]
config.start_date = "2021-01-01"
config.end_date = "2023-12-31"
config.model_type = "lstm"  # or "transformer"
config.num_epochs = 50

# Create analyzer
analyzer = QuantitativeAnalyzer(config)

# Load data
analyzer.load_data()

# Prepare data
train_loader, val_loader, test_loader = analyzer.prepare_data("AAPL")

# Build model
analyzer.build_model(input_size=5)

# Train
history = analyzer.train(train_loader, val_loader)

# Evaluate
metrics = analyzer.evaluate(test_loader)

print(f"Final metrics: {metrics}")
```

## Configuration Options

### Data Configuration
- `symbols`: List of stock ticker symbols
- `start_date`: Start date for data fetching
- `end_date`: End date for data fetching
- `sequence_length`: Length of input sequences

### Model Configuration
- `model_type`: "lstm" or "transformer"
- `hidden_size`: Number of hidden units (LSTM)
- `num_layers`: Number of layers
- `dropout`: Dropout rate
- `d_model`: Model dimension (Transformer)
- `nhead`: Number of attention heads (Transformer)

### Training Configuration
- `batch_size`: Batch size for training
- `learning_rate`: Learning rate for optimizer
- `num_epochs`: Maximum number of epochs
- `early_stopping_patience`: Epochs to wait before stopping

## Advanced Usage

### Multi-Symbol Analysis

```python
# Process multiple symbols
results = {}
for symbol in config.symbols:
    train_loader, val_loader, test_loader = analyzer.prepare_data(symbol)
    analyzer.build_model(input_size=5)
    history = analyzer.train(train_loader, val_loader)
    metrics = analyzer.evaluate(test_loader)
    results[symbol] = metrics

# Compare results
for symbol, metrics in results.items():
    print(f"{symbol}: RMSE = {metrics['rmse']:.4f}")
```

### Custom Features

```python
# Use custom features
features = [
    "Close", "Volume", "SMA_20", "RSI", "MACD"
]
X, y = stock_loader.prepare_sequences("AAPL", sequence_length=60, features=features)
```

### Hyperparameter Tuning

```python
# Grid search over hyperparameters
hyperparams = {
    'hidden_size': [64, 128, 256],
    'num_layers': [1, 2, 3],
    'dropout': [0.1, 0.2, 0.3]
}

best_rmse = float('inf')
best_params = None

for hs in hyperparams['hidden_size']:
    for nl in hyperparams['num_layers']:
        for do in hyperparams['dropout']:
            # Update config
            config.hidden_size = hs
            config.num_layers = nl
            config.dropout = do
            
            # Train and evaluate
            # ... (training code)
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = {'hidden_size': hs, 'num_layers': nl, 'dropout': do}

print(f"Best parameters: {best_params}")
print(f"Best RMSE: {best_rmse:.4f}")
```

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch_size or sequence_length
2. **NaN Loss**: Lower learning_rate or add gradient clipping
3. **Poor Performance**: Try more features or different architecture
4. **Slow Training**: Use GPU or reduce model complexity

### Tips

- Start with default parameters
- Use simulated data for testing
- Monitor training and validation loss
- Save checkpoints frequently
- Experiment with different architectures
