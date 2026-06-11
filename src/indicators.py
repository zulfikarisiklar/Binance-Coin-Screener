"""
Technical indicators calculation engine
Computes complete indicator stack for market analysis
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.signal import argrelextrema
import config

try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    print("Warning: TA-Lib not available, using fallback implementations")


class TechnicalIndicators:
    """Comprehensive technical analysis indicators"""

    def __init__(self, klines: List[List]):
        """
        Initialize with klines data
        klines: [[open_time, open, high, low, close, volume, close_time, quote_vol, ...], ...]
        """
        self.df = self._parse_klines(klines)
        self.indicators = {}
        self._calculate_all()

    def _parse_klines(self, klines: List[List]) -> pd.DataFrame:
        """Convert klines to DataFrame"""
        df = pd.DataFrame(klines, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])

        # Convert to numeric
        for col in ['open', 'high', 'low', 'close', 'volume', 'quote_volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype(float)

        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        return df

    def _calculate_all(self):
        """Calculate all technical indicators"""
        close = self.df['close'].values
        high = self.df['high'].values
        low = self.df['low'].values
        open_price = self.df['open'].values
        volume = self.df['volume'].values

        # Moving averages
        for period in config.SMA_PERIODS:
            self.indicators[f'sma_{period}'] = self._sma(close, period)

        self.indicators['ema_12'] = self._ema(close, 12)
        self.indicators['ema_26'] = self._ema(close, 26)

        # RSI
        self.indicators['rsi'] = self._rsi(close, config.RSI_PERIOD)
        self.indicators['rsi_fast'] = self._rsi(close, config.RSI_FAST_PERIOD)

        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self._bollinger_bands(
            close, config.BOLLINGER_PERIOD, config.BOLLINGER_STD
        )
        self.indicators['bb_upper'] = bb_upper
        self.indicators['bb_middle'] = bb_middle
        self.indicators['bb_lower'] = bb_lower
        self.indicators['bb_position'] = self._bb_position(close, bb_upper, bb_lower)

        # MACD
        macd, signal, hist = self._macd(close)
        self.indicators['macd'] = macd
        self.indicators['macd_signal'] = signal
        self.indicators['macd_hist'] = hist

        # ADX
        self.indicators['adx'] = self._adx(high, low, close, config.ADX_PERIOD)
        self.indicators['plus_di'] = self._plus_di(high, low, close, config.ADX_PERIOD)
        self.indicators['minus_di'] = self._minus_di(high, low, close, config.ADX_PERIOD)

        # Trend timing and stop/trend overlays
        aroon_down, aroon_up = self._aroon(high, low, config.AROON_PERIOD)
        self.indicators['aroon_down'] = aroon_down
        self.indicators['aroon_up'] = aroon_up
        self.indicators['aroon_osc'] = self._aroon_osc(high, low, config.AROON_PERIOD)
        self.indicators['sar'] = self._sar(high, low)
        self.indicators['linearreg_slope'] = self._linearreg_slope(close, config.LINEARREG_PERIOD)

        # MFI
        self.indicators['mfi'] = self._mfi(high, low, close, volume, config.MFI_PERIOD)

        # Stochastic
        stoch_k, stoch_d = self._stochastic(high, low, close, config.STOCH_PERIOD)
        self.indicators['stoch_k'] = stoch_k
        self.indicators['stoch_d'] = stoch_d

        # KDJ (K, D, J)
        kdj_k, kdj_d, kdj_j = self._kdj(high, low, close, config.STOCH_PERIOD)
        self.indicators['kdj_k'] = kdj_k
        self.indicators['kdj_d'] = kdj_d
        self.indicators['kdj_j'] = kdj_j

        # Williams %R
        self.indicators['willr'] = self._williams_r(high, low, close, 14)

        # CCI
        self.indicators['cci'] = self._cci(high, low, close, config.CCI_PERIOD)

        # ATR
        self.indicators['atr'] = self._atr(high, low, close, config.ATR_PERIOD)
        self.indicators['natr'] = self._natr(high, low, close, config.ATR_PERIOD)

        # Momentum & Change
        self.indicators['momentum'] = self._momentum(close, 10)
        self.indicators['roc'] = self._roc(close, 12)
        self.indicators['ppo'] = self._ppo(close)
        self.indicators['trix'] = self._trix(close, config.TRIX_PERIOD)
        self.indicators['ultosc'] = self._ultosc(high, low, close)
        self.indicators['cmo'] = self._cmo(close, config.CMO_PERIOD)
        self.indicators['pct_change'] = ((close[-1] - close[-20]) / close[-20] * 100
                                         if len(close) >= 20 else 0)

        # Volatility
        self.indicators['volatility'] = self._volatility(close, 20)

        # Ichimoku Cloud
        ichimoku = self._ichimoku(high, low, close)
        self.indicators.update(ichimoku)

        # Fibonacci levels
        self.indicators['fib_levels'] = self._fibonacci_retracements(high, low)

        # Pivot points
        pivots = self._pivot_points(high, low, close)
        self.indicators.update(pivots)

        # Divergence detection
        self.indicators['divergences'] = self._detect_divergences(close, self.indicators['rsi'])

        # Volume analysis
        self.indicators['volume_sma'] = self._sma(volume, 20)
        self.indicators['volume_ratio'] = (volume[-1] / self.indicators['volume_sma'][-1]
                                           if self.indicators['volume_sma'][-1] > 0 else 1.0)
        self.indicators['obv'] = self._obv(close, volume)
        self.indicators['obv_slope'] = self._linearreg_slope(self.indicators['obv'], config.LINEARREG_PERIOD)

    def _sma(self, data: np.ndarray, period: int) -> np.ndarray:
        """Simple Moving Average"""
        if TALIB_AVAILABLE:
            return talib.SMA(data, timeperiod=period)
        return pd.Series(data).rolling(window=period).mean().values

    def _ema(self, data: np.ndarray, period: int) -> np.ndarray:
        """Exponential Moving Average"""
        if TALIB_AVAILABLE:
            return talib.EMA(data, timeperiod=period)
        return pd.Series(data).ewm(span=period, adjust=False).mean().values

    def _rsi(self, data: np.ndarray, period: int) -> np.ndarray:
        """Relative Strength Index"""
        if TALIB_AVAILABLE:
            return talib.RSI(data, timeperiod=period)

        # Fallback implementation
        delta = pd.Series(data).diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return (100 - (100 / (1 + rs))).values

    def _bollinger_bands(self, data: np.ndarray, period: int,
                         std_dev: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bollinger Bands"""
        if TALIB_AVAILABLE:
            upper, middle, lower = talib.BBANDS(data, timeperiod=period,
                                                nbdevup=std_dev, nbdevdn=std_dev)
            return upper, middle, lower

        # Fallback
        series = pd.Series(data)
        middle = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper.values, middle.values, lower.values

    def _bb_position(self, close: np.ndarray, upper: np.ndarray,
                     lower: np.ndarray) -> float:
        """Calculate position within Bollinger Bands (0-1)"""
        if np.isnan(upper[-1]) or np.isnan(lower[-1]):
            return 0.5

        band_width = upper[-1] - lower[-1]
        if band_width == 0:
            return 0.5

        return (close[-1] - lower[-1]) / band_width

    def _macd(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD"""
        if TALIB_AVAILABLE:
            macd, signal, hist = talib.MACD(data, fastperiod=config.MACD_FAST,
                                            slowperiod=config.MACD_SLOW,
                                            signalperiod=config.MACD_SIGNAL)
            return macd, signal, hist

        # Fallback
        ema_fast = self._ema(data, config.MACD_FAST)
        ema_slow = self._ema(data, config.MACD_SLOW)
        macd = ema_fast - ema_slow
        signal = self._ema(macd, config.MACD_SIGNAL)
        hist = macd - signal
        return macd, signal, hist

    def _adx(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int) -> np.ndarray:
        """Average Directional Index"""
        if TALIB_AVAILABLE:
            return talib.ADX(high, low, close, timeperiod=period)

        # Fallback simplified implementation
        return np.full_like(close, 25.0)  # Neutral default

    def _plus_di(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                 period: int) -> np.ndarray:
        """Plus Directional Indicator"""
        if TALIB_AVAILABLE:
            return talib.PLUS_DI(high, low, close, timeperiod=period)
        return np.full_like(close, 25.0)

    def _minus_di(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                  period: int) -> np.ndarray:
        """Minus Directional Indicator"""
        if TALIB_AVAILABLE:
            return talib.MINUS_DI(high, low, close, timeperiod=period)
        return np.full_like(close, 25.0)

    def _aroon(self, high: np.ndarray, low: np.ndarray,
               period: int) -> Tuple[np.ndarray, np.ndarray]:
        """Aroon down/up"""
        if TALIB_AVAILABLE:
            return talib.AROON(high, low, timeperiod=period)
        return np.full_like(high, 50.0), np.full_like(high, 50.0)

    def _aroon_osc(self, high: np.ndarray, low: np.ndarray,
                   period: int) -> np.ndarray:
        """Aroon oscillator"""
        if TALIB_AVAILABLE:
            return talib.AROONOSC(high, low, timeperiod=period)
        return np.zeros_like(high)

    def _sar(self, high: np.ndarray, low: np.ndarray) -> np.ndarray:
        """Parabolic SAR"""
        if TALIB_AVAILABLE:
            return talib.SAR(high, low)
        return (high + low) / 2

    def _linearreg_slope(self, data: np.ndarray, period: int) -> np.ndarray:
        """Linear regression slope"""
        if TALIB_AVAILABLE:
            return talib.LINEARREG_SLOPE(data, timeperiod=period)

        series = pd.Series(data)
        return series.rolling(period).apply(
            lambda values: np.polyfit(np.arange(len(values)), values, 1)[0],
            raw=True
        ).values

    def _mfi(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray, period: int) -> np.ndarray:
        """Money Flow Index"""
        if TALIB_AVAILABLE:
            return talib.MFI(high, low, close, volume, timeperiod=period)

        # Fallback
        typical_price = (high + low + close) / 3
        money_flow = typical_price * volume

        df = pd.DataFrame({'money_flow': money_flow, 'typical_price': typical_price})
        df['price_diff'] = df['typical_price'].diff()

        positive_flow = df['money_flow'].where(df['price_diff'] > 0, 0).rolling(period).sum()
        negative_flow = df['money_flow'].where(df['price_diff'] < 0, 0).rolling(period).sum()

        mfi = 100 - (100 / (1 + positive_flow / negative_flow))
        return mfi.values

    def _stochastic(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    period: int) -> Tuple[np.ndarray, np.ndarray]:
        """Stochastic Oscillator"""
        if TALIB_AVAILABLE:
            k, d = talib.STOCH(high, low, close, fastk_period=period,
                              slowk_period=3, slowd_period=3)
            return k, d

        # Fallback
        df = pd.DataFrame({'high': high, 'low': low, 'close': close})
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()

        k = 100 * (df['close'] - low_min) / (high_max - low_min)
        d = k.rolling(window=3).mean()
        return k.values, d.values

    def _kdj(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """KDJ Indicator"""
        k, d = self._stochastic(high, low, close, period)
        j = 3 * k - 2 * d
        return k, d, j

    def _williams_r(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    period: int) -> np.ndarray:
        """Williams %R"""
        if TALIB_AVAILABLE:
            return talib.WILLR(high, low, close, timeperiod=period)

        # Fallback
        df = pd.DataFrame({'high': high, 'low': low, 'close': close})
        highest_high = df['high'].rolling(window=period).max()
        lowest_low = df['low'].rolling(window=period).min()

        willr = -100 * (highest_high - df['close']) / (highest_high - lowest_low)
        return willr.values

    def _cci(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int) -> np.ndarray:
        """Commodity Channel Index"""
        if TALIB_AVAILABLE:
            return talib.CCI(high, low, close, timeperiod=period)

        # Fallback
        tp = (high + low + close) / 3
        sma = pd.Series(tp).rolling(window=period).mean()
        mad = pd.Series(tp).rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        cci = (tp - sma) / (0.015 * mad)
        return cci.values

    def _atr(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int) -> np.ndarray:
        """Average True Range"""
        if TALIB_AVAILABLE:
            return talib.ATR(high, low, close, timeperiod=period)

        # Fallback
        df = pd.DataFrame({'high': high, 'low': low, 'close': close})
        df['h-l'] = df['high'] - df['low']
        df['h-pc'] = abs(df['high'] - df['close'].shift())
        df['l-pc'] = abs(df['low'] - df['close'].shift())
        tr = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr.values

    def _natr(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
              period: int) -> np.ndarray:
        """Normalized Average True Range"""
        if TALIB_AVAILABLE:
            return talib.NATR(high, low, close, timeperiod=period)
        atr = self._atr(high, low, close, period)
        return np.divide(atr, close, out=np.zeros_like(atr), where=close != 0) * 100

    def _momentum(self, data: np.ndarray, period: int) -> np.ndarray:
        """Momentum"""
        if TALIB_AVAILABLE:
            return talib.MOM(data, timeperiod=period)

        return pd.Series(data).diff(period).values

    def _roc(self, data: np.ndarray, period: int) -> np.ndarray:
        """Rate of Change"""
        if TALIB_AVAILABLE:
            return talib.ROC(data, timeperiod=period)

        series = pd.Series(data)
        roc = ((series - series.shift(period)) / series.shift(period)) * 100
        return roc.values

    def _ppo(self, data: np.ndarray) -> np.ndarray:
        """Percentage Price Oscillator"""
        if TALIB_AVAILABLE:
            return talib.PPO(data, fastperiod=config.MACD_FAST, slowperiod=config.MACD_SLOW)
        ema_fast = self._ema(data, config.MACD_FAST)
        ema_slow = self._ema(data, config.MACD_SLOW)
        return np.divide(ema_fast - ema_slow, ema_slow, out=np.zeros_like(data), where=ema_slow != 0) * 100

    def _trix(self, data: np.ndarray, period: int) -> np.ndarray:
        """Triple-smoothed EMA momentum"""
        if TALIB_AVAILABLE:
            return talib.TRIX(data, timeperiod=period)
        ema1 = pd.Series(data).ewm(span=period, adjust=False).mean()
        ema2 = ema1.ewm(span=period, adjust=False).mean()
        ema3 = ema2.ewm(span=period, adjust=False).mean()
        return ema3.pct_change().fillna(0).values * 100

    def _ultosc(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
        """Ultimate Oscillator"""
        if TALIB_AVAILABLE:
            return talib.ULTOSC(high, low, close)
        return np.full_like(close, 50.0)

    def _cmo(self, data: np.ndarray, period: int) -> np.ndarray:
        """Chande Momentum Oscillator"""
        if TALIB_AVAILABLE:
            return talib.CMO(data, timeperiod=period)
        delta = pd.Series(data).diff()
        gains = delta.where(delta > 0, 0).rolling(period).sum()
        losses = (-delta.where(delta < 0, 0)).rolling(period).sum()
        return ((gains - losses) / (gains + losses) * 100).fillna(0).values

    def _obv(self, close: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """On Balance Volume"""
        if TALIB_AVAILABLE:
            return talib.OBV(close, volume)

        obv = np.zeros_like(close)
        for i in range(1, len(close)):
            if close[i] > close[i - 1]:
                obv[i] = obv[i - 1] + volume[i]
            elif close[i] < close[i - 1]:
                obv[i] = obv[i - 1] - volume[i]
            else:
                obv[i] = obv[i - 1]
        return obv

    def _volatility(self, data: np.ndarray, period: int) -> float:
        """Calculate volatility (standard deviation of returns)"""
        returns = pd.Series(data).pct_change()
        return returns.rolling(window=period).std().iloc[-1] * 100

    def _ichimoku(self, high: np.ndarray, low: np.ndarray,
                  close: np.ndarray) -> Dict[str, float]:
        """Ichimoku Cloud components"""
        df = pd.DataFrame({'high': high, 'low': low, 'close': close})

        # Tenkan-sen (Conversion Line): (9-period high + 9-period low) / 2
        tenkan = (df['high'].rolling(9).max() + df['low'].rolling(9).min()) / 2

        # Kijun-sen (Base Line): (26-period high + 26-period low) / 2
        kijun = (df['high'].rolling(26).max() + df['low'].rolling(26).min()) / 2

        # Senkou Span A (Leading Span A): (Tenkan + Kijun) / 2, shifted 26 periods
        senkou_a = ((tenkan + kijun) / 2).shift(26)

        # Senkou Span B (Leading Span B): (52-period high + 52-period low) / 2, shifted 26
        senkou_b = ((df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2).shift(26)

        # Chikou Span (Lagging Span): Close shifted -26
        chikou = df['close'].shift(-26)

        return {
            'ichimoku_tenkan': tenkan.iloc[-1] if not pd.isna(tenkan.iloc[-1]) else close[-1],
            'ichimoku_kijun': kijun.iloc[-1] if not pd.isna(kijun.iloc[-1]) else close[-1],
            'ichimoku_senkou_a': senkou_a.iloc[-1] if not pd.isna(senkou_a.iloc[-1]) else close[-1],
            'ichimoku_senkou_b': senkou_b.iloc[-1] if not pd.isna(senkou_b.iloc[-1]) else close[-1],
            'price_vs_cloud': self._price_vs_cloud(close[-1], senkou_a.iloc[-1], senkou_b.iloc[-1])
        }

    def _price_vs_cloud(self, price: float, senkou_a: float, senkou_b: float) -> str:
        """Determine price position relative to Ichimoku cloud"""
        if pd.isna(senkou_a) or pd.isna(senkou_b):
            return 'neutral'

        cloud_top = max(senkou_a, senkou_b)
        cloud_bottom = min(senkou_a, senkou_b)

        if price > cloud_top:
            return 'above'
        elif price < cloud_bottom:
            return 'below'
        else:
            return 'inside'

    def _fibonacci_retracements(self, high: np.ndarray, low: np.ndarray) -> Dict[str, float]:
        """Calculate Fibonacci retracement levels"""
        recent_high = np.max(high[-50:]) if len(high) >= 50 else np.max(high)
        recent_low = np.min(low[-50:]) if len(low) >= 50 else np.min(low)
        diff = recent_high - recent_low

        return {
            'fib_0': recent_low,
            'fib_236': recent_low + 0.236 * diff,
            'fib_382': recent_low + 0.382 * diff,
            'fib_500': recent_low + 0.500 * diff,
            'fib_618': recent_low + 0.618 * diff,
            'fib_786': recent_low + 0.786 * diff,
            'fib_100': recent_high
        }

    def _pivot_points(self, high: np.ndarray, low: np.ndarray,
                      close: np.ndarray) -> Dict[str, float]:
        """Calculate pivot points and support/resistance levels"""
        h = high[-1]
        l = low[-1]
        c = close[-1]

        pivot = (h + l + c) / 3
        r1 = 2 * pivot - l
        s1 = 2 * pivot - h
        r2 = pivot + (h - l)
        s2 = pivot - (h - l)
        r3 = h + 2 * (pivot - l)
        s3 = l - 2 * (h - pivot)

        return {
            'pivot': pivot,
            'r1': r1, 'r2': r2, 'r3': r3,
            's1': s1, 's2': s2, 's3': s3
        }

    def _detect_divergences(self, price: np.ndarray, indicator: np.ndarray,
                           window: int = 30) -> List[str]:
        """Detect bullish/bearish divergences using extrema"""
        if len(price) < window:
            return []

        divergences = []

        try:
            # Find local extrema
            price_maxima = argrelextrema(price[-window:], np.greater, order=5)[0]
            price_minima = argrelextrema(price[-window:], np.less, order=5)[0]
            ind_maxima = argrelextrema(indicator[-window:], np.greater, order=5)[0]
            ind_minima = argrelextrema(indicator[-window:], np.less, order=5)[0]

            # Bullish divergence: price makes lower low, indicator makes higher low
            if len(price_minima) >= 2 and len(ind_minima) >= 2:
                if (price[-window:][price_minima[-1]] < price[-window:][price_minima[-2]] and
                    indicator[-window:][ind_minima[-1]] > indicator[-window:][ind_minima[-2]]):
                    divergences.append('bullish_divergence')

            # Bearish divergence: price makes higher high, indicator makes lower high
            if len(price_maxima) >= 2 and len(ind_maxima) >= 2:
                if (price[-window:][price_maxima[-1]] > price[-window:][price_maxima[-2]] and
                    indicator[-window:][ind_maxima[-1]] < indicator[-window:][ind_maxima[-2]]):
                    divergences.append('bearish_divergence')

        except Exception:
            pass  # Extrema detection can fail with insufficient data

        return divergences

    def get_current_values(self) -> Dict[str, float]:
        """Get current (last) value for all indicators"""
        current = {}

        for key, value in self.indicators.items():
            if isinstance(value, np.ndarray):
                current[key] = float(value[-1]) if not np.isnan(value[-1]) else 0.0
            elif isinstance(value, (int, float)):
                current[key] = float(value)
            elif isinstance(value, dict):
                current.update(value)
            elif isinstance(value, list):
                current[key] = value  # Keep lists as-is (e.g., divergences)

        # Add current price data
        current['close'] = float(self.df['close'].iloc[-1])
        current['high'] = float(self.df['high'].iloc[-1])
        current['low'] = float(self.df['low'].iloc[-1])
        current['volume'] = float(self.df['volume'].iloc[-1])

        return current

    def get_market_regime(self) -> str:
        """Determine overall market regime"""
        rsi = self.indicators['rsi'][-1]
        adx = self.indicators['adx'][-1]
        close = self.df['close'].values

        # Trend strength
        if adx > 25:
            # Strong trend
            if close[-1] > self.indicators['sma_50'][-1]:
                return 'strong_uptrend'
            else:
                return 'strong_downtrend'
        elif adx > 20:
            # Moderate trend
            if close[-1] > self.indicators['sma_20'][-1]:
                return 'uptrend'
            else:
                return 'downtrend'
        else:
            # Ranging/consolidation
            if rsi > 50:
                return 'ranging_bullish'
            else:
                return 'ranging_bearish'
