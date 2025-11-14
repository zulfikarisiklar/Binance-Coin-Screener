# 🚀 Binance Q-Learning Market Scanner

Production-grade cryptocurrency market scanner that combines classical technical analysis, pattern recognition, and tabular Q-learning for intelligent trading signal generation on Binance USDT perpetual futures.

## ✨ Features

### Core Capabilities
- **Multi-threaded Market Scanning**: Analyzes all USDT perpetual futures pairs every 15 minutes using 20 parallel workers
- **50+ Technical Indicators**: RSI, MACD, Bollinger Bands, Stochastic, KDJ, Williams %R, CCI, ADX, MFI, ATR, Ichimoku Cloud, Fibonacci retracements, Pivot points, and more
- **Pattern Recognition**:
  - 60+ candlestick patterns via TA-Lib
  - Chart patterns (triangles, H&S, double tops/bottoms, flags, wedges, cup and handle, rectangles)
  - Elliott wave approximations
- **Divergence Detection**: Automated bullish/bearish divergence identification using scipy
- **Q-Learning Agent**: Tabular reinforcement learning for action selection (LONG/SHORT/WAIT)
- **Automated Evaluation**: Background thread evaluates historical predictions and updates Q-table with realized P/L
- **Confidence Scoring**: Multi-factor confidence calculation (mapped to 5-95% range)
- **ATR-based Targets**: Dynamic targets (3×ATR) and stops (2×ATR)
- **SQLite Persistence**: All data persisted (Q-table, signals, predictions, patterns, statistics)

### Intelligence Features
- **Technique Performance Tracking**: Each indicator/pattern tracks win-rate and confidence boost
- **Per-coin Profiling**: Historical performance tracking per symbol
- **Reward Multipliers**: Combines technique win-rates, pattern confluence, extreme conditions
- **Epsilon-greedy Exploration**: Decaying exploration rate (0.3 → 0.01)
- **Heuristic Fallback**: Rule-based signals when Q-values are uninformed

## 📋 Requirements

- Python 3.10+
- TA-Lib (see installation below)

## 🔧 Installation

### 1. Install TA-Lib

#### Ubuntu/Debian:
```bash
sudo apt-get update
sudo apt-get install -y build-essential wget
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install
sudo ldconfig
cd ..
rm -rf ta-lib ta-lib-0.4.0-src.tar.gz
```

#### macOS:
```bash
brew install ta-lib
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Continuous Scanning (Default)
Scans market every 15 minutes indefinitely:
```bash
python main.py
```

### Single Scan
Run one scan and exit:
```bash
python main.py --single-scan
```

### Custom Scan Interval
Scan every 30 minutes:
```bash
python main.py --interval 30
```

### Display Statistics
View performance stats without scanning:
```bash
python main.py --stats
```

### Reset Data
Purge all historical data and start fresh:
```bash
python main.py --reset-data
```

### Skip Evaluation Backfill
Skip historical evaluation on startup:
```bash
python main.py --skip-evaluation
```

## 📊 Output

The scanner generates comprehensive reports including:

1. **Top Signals**: Up to 30 best signals ranked by confidence
2. **Extreme RSI**: Symbols with RSI < 30 or > 70
3. **Divergences**: Symbols showing price/indicator divergence
4. **Trend Strength**: ADX-based trend classification
5. **Pattern Summary**: Chart patterns and candlestick formations
6. **Q-Learning Stats**: Q-table size, epsilon, average Q-values
7. **Performance Metrics**: Win rate, average P/L, technique performance

### Sample Output
```
🎯 TOP 3 SIGNALS (by confidence)

1. 📈 BTCUSDT - LONG
   Confidence: 78.5% | Entry: $43250.50
   Target: $43850.20 | Stop: $42850.30
   RSI: 28.5 | Stoch: 15.2 | KDJ-J: -5.3 | ADX: 32.1
   Patterns: bullish_divergence, hammer, double_bottom
   ⚠️  Divergences: bullish_divergence

📊 SCAN SUMMARY
   Symbols Scanned: 147
   Signals Generated: 12
   Average Confidence: 65.3%
   Patterns Found: 234
   Divergences Found: 18
   Duration: 45.2s
```

## 🗂️ Project Structure

```
Binance-Coin-Screener/
├── main.py                 # CLI entry point
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── README.md
├── src/
│   ├── __init__.py
│   ├── database.py        # SQLite persistence layer
│   ├── binance_client.py  # API client with retry logic
│   ├── indicators.py      # Technical indicators engine
│   ├── patterns.py        # Pattern recognition
│   ├── qlearning.py       # Q-learning agent
│   ├── signals.py         # Signal generation
│   ├── evaluator.py       # Prediction evaluation
│   ├── scanner.py         # Multi-threaded scanner
│   └── reporter.py        # Reporting system
└── data/
    └── market_scanner.db  # SQLite database
```

## ⚙️ Configuration

Edit `config.py` to customize:

- `SCAN_INTERVAL_MINUTES`: Scan frequency (default: 15)
- `NUM_WORKERS`: Parallel threads (default: 20)
- `MIN_QUOTE_VOLUME`: Minimum 24h volume filter (default: 100,000 USDT)
- `MIN_CONFIDENCE`: Minimum signal confidence (default: 0.4)
- `INITIAL_EPSILON`: Initial exploration rate (default: 0.3)
- `LEARNING_RATE`: Q-learning alpha (default: 0.1)
- `DISCOUNT_FACTOR`: Q-learning gamma (default: 0.95)
- Technical indicator periods (RSI, MACD, Bollinger, etc.)

## 🧠 How It Works

### 1. Market Scanning
- Fetches all USDT perpetual futures symbols from Binance
- Filters by minimum 24h quote volume (100k USDT)
- Analyzes each symbol in parallel using 20 workers

### 2. Technical Analysis
- Downloads 200 candles (15m timeframe)
- Calculates 50+ indicators
- Detects patterns (candlestick, chart, Elliott waves)
- Identifies divergences using extrema analysis

### 3. State Modeling
- Converts indicators/patterns into compact state string
- Bucketizes continuous values (RSI, stochastic, etc.)
- Includes trend alignment, cloud position, volatility, volume

### 4. Q-Learning Decision
- Epsilon-greedy action selection (LONG/SHORT/WAIT)
- Falls back to heuristic rules if Q-values uninformed
- Extreme conditions can override WAIT decision

### 5. Confidence Scoring
- Multi-factor weighted scoring:
  - RSI extremes (20%)
  - Stochastic + KDJ (15%)
  - MACD alignment (10%)
  - Volume anomaly (8%)
  - Pattern clusters (15%)
  - Divergences (12%)
  - Trend strength (10%)
  - Bollinger position (5%)
  - MFI (5%)
  - Technique historical performance
  - Coin historical performance

### 6. Signal Generation
- Only outputs if confidence > 40% OR extreme conditions
- Calculates ATR-based target (entry + 3×ATR) and stop (entry - 2×ATR)
- Saves to database and creates prediction entry

### 7. Evaluation & Learning
- Background thread evaluates predictions after minimum holding period
- Determines outcome: WIN (target hit or >1% profit), LOSS (stop hit or >1% loss), NEUTRAL
- Calculates reward with multipliers for technique/pattern/coin performance
- Updates Q-table using Q-learning formula: Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
- Updates technique/pattern/coin statistics

## 📈 Database Schema

- `q_table`: State → Q-values mapping
- `signals`: All generated trading signals
- `predictions`: Signals awaiting/completed evaluation
- `coin_profiles`: Per-coin statistics and metadata
- `pattern_stats`: Pattern performance tracking
- `technique_stats`: Indicator/technique performance
- `episodes`: Q-learning episode logs
- `scan_summaries`: Market scan metadata

## 🔒 Safety Features

- **Automatic Retry**: API calls retry up to 5 times with exponential backoff
- **Rate Limiting**: Respects Binance rate limits (429 handling)
- **Graceful Shutdown**: SIGINT/SIGTERM handlers save state before exit
- **Thread-safe DB**: Mutex locks on all database operations
- **Error Isolation**: Individual symbol failures don't crash entire scan
- **WAL Mode**: SQLite write-ahead logging for concurrency

## 🎯 Use Cases

- **Signal Generation**: Automated trading signal discovery
- **Strategy Research**: Backtest indicator/pattern combinations
- **Market Monitoring**: Track extreme RSI, divergences, patterns
- **Performance Analysis**: Evaluate which techniques work best
- **Reinforcement Learning**: Study Q-learning on financial data

## ⚠️ Disclaimer

This software is for educational and research purposes only. It does not provide financial advice and should not be used for live trading without extensive backtesting and risk management. Cryptocurrency trading carries significant risk of loss.

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional chart patterns
- More sophisticated state representation
- Deep Q-Networks (DQN) instead of tabular Q-learning
- Multi-timeframe analysis
- Sentiment analysis integration
- Backtesting framework

## 📧 Support

For issues, questions, or feature requests, please open an issue on GitHub.

---

**Built with**: Python, TA-Lib, NumPy, Pandas, SciPy, SQLite, Binance Futures API
