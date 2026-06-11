"""
Configuration settings for Binance Q-Learning Market Scanner
"""
import os


def _env_int(name: str, default: int) -> int:
    """Read a positive integer from the environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = int(raw_value)
    except ValueError:
        return default

    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    """Read a positive float from the environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = float(raw_value)
    except ValueError:
        return default

    return value if value > 0 else default


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean from the environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


# Database
DB_PATH = os.getenv(
    'DB_PATH',
    os.path.join(os.path.dirname(__file__), 'data', 'market_scanner.db')
)

# Binance API
BINANCE_API_BASE = "https://fapi.binance.com"
REQUEST_TIMEOUT = _env_float('REQUEST_TIMEOUT', 10)
MAX_RETRIES = 5
RETRY_DELAY = 2  # seconds
BINANCE_VERIFY_SSL = _env_bool('BINANCE_VERIFY_SSL', True)
BINANCE_CA_BUNDLE = os.getenv('BINANCE_CA_BUNDLE')

# Market scanning
SCAN_INTERVAL_MINUTES = _env_int('SCAN_INTERVAL_MINUTES', 15)
NUM_WORKERS = _env_int('NUM_WORKERS', 20)
MIN_QUOTE_VOLUME = _env_float('MIN_QUOTE_VOLUME', 100000)  # 100k USDT
KLINE_LIMIT = 200
TIMEFRAME = "15m"

# Q-Learning parameters
INITIAL_EPSILON = 0.3
MIN_EPSILON = 0.01
EPSILON_DECAY = 0.995
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95

# Signal parameters
MIN_CONFIDENCE = 0.4
ATR_TARGET_MULTIPLIER = 3.0
ATR_STOP_MULTIPLIER = 2.0
STRICT_SIGNAL_FILTERS = _env_bool('STRICT_SIGNAL_FILTERS', True)
MIN_RISK_REWARD = _env_float('MIN_RISK_REWARD', 1.2)
MIN_SIGNAL_CONFLUENCE = _env_int('MIN_SIGNAL_CONFLUENCE', 2)
USE_LEGACY_OSCILLATOR_SCORING = _env_bool('USE_LEGACY_OSCILLATOR_SCORING', False)
SYMBOL_PERFORMANCE_MIN_EVALUATIONS = _env_int('SYMBOL_PERFORMANCE_MIN_EVALUATIONS', 3)
SYMBOL_PERFORMANCE_MIN_WIN_RATE = _env_float('SYMBOL_PERFORMANCE_MIN_WIN_RATE', 0.50)
SYMBOL_PERFORMANCE_MIN_AVG_PNL = float(os.getenv('SYMBOL_PERFORMANCE_MIN_AVG_PNL', '0.0'))

# Technical indicators
RSI_PERIOD = 14
RSI_FAST_PERIOD = 6
SMA_PERIODS = [20, 50, 200]
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2
ADX_PERIOD = 14
MFI_PERIOD = 14
STOCH_PERIOD = 14
CCI_PERIOD = 20
ATR_PERIOD = 14
AROON_PERIOD = 14
CMO_PERIOD = 14
TRIX_PERIOD = 30
LINEARREG_PERIOD = 14

# Pattern recognition
PATTERN_MIN_CONFIDENCE = 0.5
ELLIOTT_WAVE_WINDOW = 50

# Evaluation
EVALUATION_WINDOW_HOURS = 24
MIN_HOLDING_MINUTES = 30

# Reporting
TOP_SIGNALS_COUNT = 30
EXTREME_RSI_LOWER = 30
EXTREME_RSI_UPPER = 70
