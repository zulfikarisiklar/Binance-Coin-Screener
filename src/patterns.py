"""
Pattern recognition module
Candlestick patterns, chart patterns, and Elliott wave approximations
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from scipy.signal import argrelextrema
import config

try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False


class PatternRecognition:
    """Comprehensive pattern detection"""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize with OHLCV DataFrame
        df must have: open, high, low, close columns
        """
        self.df = df
        self.patterns = []
        self.candlestick_patterns = []
        self.chart_patterns = []
        self.elliott_waves = []

        self._detect_all()

    def _detect_all(self):
        """Run all pattern detection"""
        self._detect_candlestick_patterns()
        self._detect_chart_patterns()
        self._detect_elliott_waves()

    def _detect_candlestick_patterns(self):
        """Detect TA-Lib candlestick patterns"""
        if not TALIB_AVAILABLE:
            return

        open_p = self.df['open'].values
        high = self.df['high'].values
        low = self.df['low'].values
        close = self.df['close'].values

        # List of TA-Lib candlestick pattern functions
        pattern_funcs = [
            ('CDL2CROWS', talib.CDL2CROWS),
            ('CDL3BLACKCROWS', talib.CDL3BLACKCROWS),
            ('CDL3INSIDE', talib.CDL3INSIDE),
            ('CDL3LINESTRIKE', talib.CDL3LINESTRIKE),
            ('CDL3OUTSIDE', talib.CDL3OUTSIDE),
            ('CDL3STARSINSOUTH', talib.CDL3STARSINSOUTH),
            ('CDL3WHITESOLDIERS', talib.CDL3WHITESOLDIERS),
            ('CDLABANDONEDBABY', talib.CDLABANDONEDBABY),
            ('CDLADVANCEBLOCK', talib.CDLADVANCEBLOCK),
            ('CDLBELTHOLD', talib.CDLBELTHOLD),
            ('CDLBREAKAWAY', talib.CDLBREAKAWAY),
            ('CDLCLOSINGMARUBOZU', talib.CDLCLOSINGMARUBOZU),
            ('CDLCONCEALBABYSWALL', talib.CDLCONCEALBABYSWALL),
            ('CDLCOUNTERATTACK', talib.CDLCOUNTERATTACK),
            ('CDLDARKCLOUDCOVER', talib.CDLDARKCLOUDCOVER),
            ('CDLDOJI', talib.CDLDOJI),
            ('CDLDOJISTAR', talib.CDLDOJISTAR),
            ('CDLDRAGONFLYDOJI', talib.CDLDRAGONFLYDOJI),
            ('CDLENGULFING', talib.CDLENGULFING),
            ('CDLEVENINGDOJISTAR', talib.CDLEVENINGDOJISTAR),
            ('CDLEVENINGSTAR', talib.CDLEVENINGSTAR),
            ('CDLGAPSIDESIDEWHITE', talib.CDLGAPSIDESIDEWHITE),
            ('CDLGRAVESTONEDOJI', talib.CDLGRAVESTONEDOJI),
            ('CDLHAMMER', talib.CDLHAMMER),
            ('CDLHANGINGMAN', talib.CDLHANGINGMAN),
            ('CDLHARAMI', talib.CDLHARAMI),
            ('CDLHARAMICROSS', talib.CDLHARAMICROSS),
            ('CDLHIGHWAVE', talib.CDLHIGHWAVE),
            ('CDLHIKKAKE', talib.CDLHIKKAKE),
            ('CDLHIKKAKEMOD', talib.CDLHIKKAKEMOD),
            ('CDLHOMINGPIGEON', talib.CDLHOMINGPIGEON),
            ('CDLIDENTICAL3CROWS', talib.CDLIDENTICAL3CROWS),
            ('CDLINNECK', talib.CDLINNECK),
            ('CDLINVERTEDHAMMER', talib.CDLINVERTEDHAMMER),
            ('CDLKICKING', talib.CDLKICKING),
            ('CDLKICKINGBYLENGTH', talib.CDLKICKINGBYLENGTH),
            ('CDLLADDERBOTTOM', talib.CDLLADDERBOTTOM),
            ('CDLLONGLEGGEDDOJI', talib.CDLLONGLEGGEDDOJI),
            ('CDLLONGLINE', talib.CDLLONGLINE),
            ('CDLMARUBOZU', talib.CDLMARUBOZU),
            ('CDLMATCHINGLOW', talib.CDLMATCHINGLOW),
            ('CDLMATHOLD', talib.CDLMATHOLD),
            ('CDLMORNINGDOJISTAR', talib.CDLMORNINGDOJISTAR),
            ('CDLMORNINGSTAR', talib.CDLMORNINGSTAR),
            ('CDLONNECK', talib.CDLONNECK),
            ('CDLPIERCING', talib.CDLPIERCING),
            ('CDLRICKSHAWMAN', talib.CDLRICKSHAWMAN),
            ('CDLRISEFALL3METHODS', talib.CDLRISEFALL3METHODS),
            ('CDLSEPARATINGLINES', talib.CDLSEPARATINGLINES),
            ('CDLSHOOTINGSTAR', talib.CDLSHOOTINGSTAR),
            ('CDLSHORTLINE', talib.CDLSHORTLINE),
            ('CDLSPINNINGTOP', talib.CDLSPINNINGTOP),
            ('CDLSTALLEDPATTERN', talib.CDLSTALLEDPATTERN),
            ('CDLSTICKSANDWICH', talib.CDLSTICKSANDWICH),
            ('CDLTAKURI', talib.CDLTAKURI),
            ('CDLTASUKIGAP', talib.CDLTASUKIGAP),
            ('CDLTHRUSTING', talib.CDLTHRUSTING),
            ('CDLTRISTAR', talib.CDLTRISTAR),
            ('CDLUNIQUE3RIVER', talib.CDLUNIQUE3RIVER),
            ('CDLUPSIDEGAP2CROWS', talib.CDLUPSIDEGAP2CROWS),
            ('CDLXSIDEGAP3METHODS', talib.CDLXSIDEGAP3METHODS),
        ]

        for name, func in pattern_funcs:
            try:
                result = func(open_p, high, low, close)
                # Check last value for pattern
                if result[-1] != 0:
                    self.candlestick_patterns.append({
                        'name': name,
                        'value': int(result[-1]),  # -100, 100, or other
                        'bullish': result[-1] > 0
                    })
                    self.patterns.append(name)
            except Exception:
                pass  # Some patterns may fail with insufficient data

    def _detect_chart_patterns(self):
        """Detect chart patterns (triangles, H&S, double tops/bottoms, etc.)"""
        if len(self.df) < 50:
            return

        close = self.df['close'].values
        high = self.df['high'].values
        low = self.df['low'].values

        # Use last 100-200 candles for pattern detection
        window = min(200, len(close))
        close_window = close[-window:]
        high_window = high[-window:]
        low_window = low[-window:]

        # Find extrema
        try:
            maxima_idx = argrelextrema(close_window, np.greater, order=5)[0]
            minima_idx = argrelextrema(close_window, np.less, order=5)[0]
        except Exception:
            return

        # Triangle patterns
        triangle = self._detect_triangle(close_window, maxima_idx, minima_idx)
        if triangle:
            self.chart_patterns.append(triangle)
            self.patterns.append(triangle['name'])

        # Head and Shoulders
        hs = self._detect_head_shoulders(close_window, high_window, low_window, maxima_idx, minima_idx)
        if hs:
            self.chart_patterns.append(hs)
            self.patterns.append(hs['name'])

        # Double Top/Bottom
        double = self._detect_double_top_bottom(close_window, maxima_idx, minima_idx)
        if double:
            self.chart_patterns.append(double)
            self.patterns.append(double['name'])

        # Flag/Pennant
        flag = self._detect_flag(close_window)
        if flag:
            self.chart_patterns.append(flag)
            self.patterns.append(flag['name'])

        # Wedge
        wedge = self._detect_wedge(close_window, high_window, low_window)
        if wedge:
            self.chart_patterns.append(wedge)
            self.patterns.append(wedge['name'])

        # Cup and Handle
        cup = self._detect_cup_and_handle(close_window)
        if cup:
            self.chart_patterns.append(cup)
            self.patterns.append(cup['name'])

        # Rectangle
        rectangle = self._detect_rectangle(close_window, high_window, low_window)
        if rectangle:
            self.chart_patterns.append(rectangle)
            self.patterns.append(rectangle['name'])

    def _detect_triangle(self, close: np.ndarray, maxima: np.ndarray,
                        minima: np.ndarray) -> Optional[Dict]:
        """Detect triangle patterns (ascending, descending, symmetrical)"""
        if len(maxima) < 2 or len(minima) < 2:
            return None

        # Get recent extrema
        recent_highs = close[maxima[-3:]] if len(maxima) >= 3 else close[maxima]
        recent_lows = close[minima[-3:]] if len(minima) >= 3 else close[minima]

        # Check for converging trendlines
        if len(recent_highs) >= 2:
            high_slope = (recent_highs[-1] - recent_highs[0]) / len(recent_highs)
        else:
            high_slope = 0

        if len(recent_lows) >= 2:
            low_slope = (recent_lows[-1] - recent_lows[0]) / len(recent_lows)
        else:
            low_slope = 0

        # Ascending triangle: flat resistance, rising support
        if abs(high_slope) < 0.001 and low_slope > 0.002:
            return {
                'name': 'ascending_triangle',
                'bullish': True,
                'confidence': 0.7
            }

        # Descending triangle: falling resistance, flat support
        if high_slope < -0.002 and abs(low_slope) < 0.001:
            return {
                'name': 'descending_triangle',
                'bullish': False,
                'confidence': 0.7
            }

        # Symmetrical triangle: converging lines
        if high_slope < -0.001 and low_slope > 0.001:
            return {
                'name': 'symmetrical_triangle',
                'bullish': None,  # Direction depends on breakout
                'confidence': 0.6
            }

        return None

    def _detect_head_shoulders(self, close: np.ndarray, high: np.ndarray,
                               low: np.ndarray, maxima: np.ndarray,
                               minima: np.ndarray) -> Optional[Dict]:
        """Detect Head and Shoulders patterns"""
        if len(maxima) < 3:
            return None

        # Need 3 peaks for H&S
        peaks = close[maxima[-3:]]

        # Head and Shoulders: left shoulder < head > right shoulder
        if (peaks[0] < peaks[1] and peaks[2] < peaks[1] and
            abs(peaks[0] - peaks[2]) / peaks[1] < 0.05):  # Shoulders roughly equal
            return {
                'name': 'head_and_shoulders',
                'bullish': False,
                'confidence': 0.75
            }

        # Inverse Head and Shoulders
        if len(minima) >= 3:
            troughs = close[minima[-3:]]
            if (troughs[0] > troughs[1] and troughs[2] > troughs[1] and
                abs(troughs[0] - troughs[2]) / troughs[1] < 0.05):
                return {
                    'name': 'inverse_head_and_shoulders',
                    'bullish': True,
                    'confidence': 0.75
                }

        return None

    def _detect_double_top_bottom(self, close: np.ndarray, maxima: np.ndarray,
                                  minima: np.ndarray) -> Optional[Dict]:
        """Detect double top/bottom patterns"""
        # Double Top
        if len(maxima) >= 2:
            last_two_peaks = close[maxima[-2:]]
            if abs(last_two_peaks[0] - last_two_peaks[1]) / last_two_peaks[0] < 0.02:
                return {
                    'name': 'double_top',
                    'bullish': False,
                    'confidence': 0.65
                }

        # Double Bottom
        if len(minima) >= 2:
            last_two_troughs = close[minima[-2:]]
            if abs(last_two_troughs[0] - last_two_troughs[1]) / last_two_troughs[0] < 0.02:
                return {
                    'name': 'double_bottom',
                    'bullish': True,
                    'confidence': 0.65
                }

        return None

    def _detect_flag(self, close: np.ndarray) -> Optional[Dict]:
        """Detect flag/pennant patterns"""
        if len(close) < 30:
            return None

        # Strong move followed by consolidation
        recent_30 = close[-30:]
        first_10 = recent_30[:10]
        last_20 = recent_30[10:]

        first_10_change = (first_10[-1] - first_10[0]) / first_10[0]
        last_20_volatility = np.std(last_20) / np.mean(last_20)

        # Bullish flag: strong up move, then consolidation
        if first_10_change > 0.05 and last_20_volatility < 0.02:
            return {
                'name': 'bull_flag',
                'bullish': True,
                'confidence': 0.6
            }

        # Bearish flag: strong down move, then consolidation
        if first_10_change < -0.05 and last_20_volatility < 0.02:
            return {
                'name': 'bear_flag',
                'bullish': False,
                'confidence': 0.6
            }

        return None

    def _detect_wedge(self, close: np.ndarray, high: np.ndarray,
                     low: np.ndarray) -> Optional[Dict]:
        """Detect rising/falling wedge patterns"""
        if len(close) < 40:
            return None

        recent = close[-40:]
        recent_high = high[-40:]
        recent_low = low[-40:]

        # Fit linear trendlines
        x = np.arange(len(recent))
        high_slope = np.polyfit(x, recent_high, 1)[0]
        low_slope = np.polyfit(x, recent_low, 1)[0]

        # Rising wedge: both slopes positive, converging (bearish)
        if high_slope > 0 and low_slope > 0 and high_slope < low_slope * 1.5:
            return {
                'name': 'rising_wedge',
                'bullish': False,
                'confidence': 0.6
            }

        # Falling wedge: both slopes negative, converging (bullish)
        if high_slope < 0 and low_slope < 0 and low_slope > high_slope * 1.5:
            return {
                'name': 'falling_wedge',
                'bullish': True,
                'confidence': 0.6
            }

        return None

    def _detect_cup_and_handle(self, close: np.ndarray) -> Optional[Dict]:
        """Detect cup and handle pattern"""
        if len(close) < 60:
            return None

        # Simplified: U-shaped bottom followed by small pullback
        recent = close[-60:]
        left_third = recent[:20]
        middle_third = recent[20:40]
        right_third = recent[40:]

        # Check for U-shape: decline, bottom, rise
        if (left_third[-1] < left_third[0] and
            middle_third.min() < left_third[-1] and
            right_third[-1] > middle_third[-1] and
            right_third[-1] < right_third[0]):  # Handle pullback
            return {
                'name': 'cup_and_handle',
                'bullish': True,
                'confidence': 0.65
            }

        return None

    def _detect_rectangle(self, close: np.ndarray, high: np.ndarray,
                         low: np.ndarray) -> Optional[Dict]:
        """Detect rectangle (trading range) pattern"""
        if len(close) < 30:
            return None

        recent_high = high[-30:]
        recent_low = low[-30:]

        # Check for relatively flat highs and lows
        # Avoid division by zero
        high_mean = recent_high.mean()
        low_mean = recent_low.mean()

        if high_mean == 0 or low_mean == 0:
            return None

        high_range = (recent_high.max() - recent_high.min()) / high_mean
        low_range = (recent_low.max() - recent_low.min()) / low_mean

        if high_range < 0.03 and low_range < 0.03:
            return {
                'name': 'rectangle',
                'bullish': None,  # Neutral until breakout
                'confidence': 0.5
            }

        return None

    def _detect_elliott_waves(self):
        """Approximate Elliott wave detection"""
        if len(self.df) < config.ELLIOTT_WAVE_WINDOW:
            return

        close = self.df['close'].values[-config.ELLIOTT_WAVE_WINDOW:]

        try:
            # Find extrema for wave counting
            maxima = argrelextrema(close, np.greater, order=3)[0]
            minima = argrelextrema(close, np.less, order=3)[0]

            # Combine and sort extrema
            extrema = np.sort(np.concatenate([maxima, minima]))

            if len(extrema) >= 5:
                # Simple 5-wave pattern detection
                waves = close[extrema[:5]]

                # Impulse wave pattern: 1-up, 2-down, 3-up, 4-down, 5-up
                if len(waves) == 5:
                    if (waves[1] > waves[0] and  # Wave 1 up
                        waves[2] < waves[1] and  # Wave 2 down
                        waves[3] > waves[2] and  # Wave 3 up
                        waves[4] < waves[3]):    # Wave 4 down
                        self.elliott_waves.append({
                            'name': 'elliott_impulse_wave',
                            'bullish': True,
                            'wave_count': 4,  # Expecting wave 5
                            'confidence': 0.5
                        })
                        self.patterns.append('elliott_impulse_wave')

        except Exception:
            pass  # Elliott wave detection is approximate

    def get_pattern_summary(self) -> Dict:
        """Get summary of all detected patterns"""
        bullish_count = sum(1 for p in self.chart_patterns if p.get('bullish') is True)
        bearish_count = sum(1 for p in self.chart_patterns if p.get('bullish') is False)

        candlestick_bullish = sum(1 for p in self.candlestick_patterns if p.get('bullish') is True)
        candlestick_bearish = sum(1 for p in self.candlestick_patterns if p.get('bullish') is False)

        return {
            'total_patterns': len(self.patterns),
            'candlestick_patterns': len(self.candlestick_patterns),
            'chart_patterns': len(self.chart_patterns),
            'elliott_waves': len(self.elliott_waves),
            'bullish_signals': bullish_count + candlestick_bullish,
            'bearish_signals': bearish_count + candlestick_bearish,
            'pattern_list': self.patterns,
            'chart_pattern_details': self.chart_patterns,
            'candlestick_details': self.candlestick_patterns
        }

    def get_confidence_boost(self) -> float:
        """Calculate confidence boost based on pattern confluence"""
        summary = self.get_pattern_summary()

        if summary['total_patterns'] == 0:
            return 1.0

        # More patterns = higher boost
        pattern_boost = 1.0 + (summary['total_patterns'] * 0.05)

        # Aligned patterns (all bullish or all bearish) = additional boost
        if summary['bullish_signals'] > 0 and summary['bearish_signals'] == 0:
            pattern_boost *= 1.2
        elif summary['bearish_signals'] > 0 and summary['bullish_signals'] == 0:
            pattern_boost *= 1.2

        return min(pattern_boost, 1.5)  # Cap at 1.5x

    def is_bullish(self) -> bool:
        """Determine if overall pattern bias is bullish"""
        summary = self.get_pattern_summary()
        return summary['bullish_signals'] > summary['bearish_signals']

    def is_bearish(self) -> bool:
        """Determine if overall pattern bias is bearish"""
        summary = self.get_pattern_summary()
        return summary['bearish_signals'] > summary['bullish_signals']
