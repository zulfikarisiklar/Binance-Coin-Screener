"""
Signal generation and confidence scoring system
Combines Q-learning, technical analysis, and pattern recognition
"""
from typing import Dict, Optional
from datetime import datetime
import config


class SignalGenerator:
    """Generate trading signals with confidence scores"""

    def __init__(self, qlearning_agent, database):
        self.agent = qlearning_agent
        self.db = database

    def generate_signal(self, symbol: str, indicators: Dict, patterns: Dict,
                       current_price: float) -> Optional[Dict]:
        """
        Generate trading signal for a symbol
        Returns signal dict or None if no signal
        """
        # Build state
        metadata = {'symbol': symbol}
        state = self.agent.build_state(indicators, patterns, metadata)

        # Get action from Q-learning agent
        action = self.agent.select_action(state, indicators, patterns)

        # If WAIT, check for extreme conditions that might override
        if action == 'WAIT':
            forced_action = self._check_extreme_conditions(indicators, patterns)
            if forced_action:
                action = forced_action

        # If still WAIT, return no signal
        if action == 'WAIT':
            return None

        # Calculate confidence
        confidence = self._calculate_confidence(action, indicators, patterns, metadata)

        # Only return signal if confidence meets threshold OR extreme conditions
        if confidence < config.MIN_CONFIDENCE and not self._is_extreme_condition(indicators):
            return None

        # Calculate ATR-based targets and stops
        atr = indicators.get('atr', current_price * 0.02)  # Fallback to 2% if no ATR

        if action == 'LONG':
            target_price = current_price + (atr * config.ATR_TARGET_MULTIPLIER)
            stop_price = current_price - (atr * config.ATR_STOP_MULTIPLIER)
        else:  # SHORT
            target_price = current_price - (atr * config.ATR_TARGET_MULTIPLIER)
            stop_price = current_price + (atr * config.ATR_STOP_MULTIPLIER)

        # Identify techniques used (for reward calculation)
        techniques_used = self._identify_techniques(indicators, patterns)

        # Build signal
        signal = {
            'symbol': symbol,
            'action': action,
            'confidence': confidence,
            'entry_price': current_price,
            'target_price': target_price,
            'stop_price': stop_price,
            'atr': atr,
            'state': state,
            'indicators': {
                'rsi': indicators.get('rsi'),
                'macd_hist': indicators.get('macd_hist'),
                'stoch_k': indicators.get('stoch_k'),
                'kdj_j': indicators.get('kdj_j'),
                'adx': indicators.get('adx'),
                'mfi': indicators.get('mfi'),
                'bb_position': indicators.get('bb_position'),
                'volume_ratio': indicators.get('volume_ratio'),
                'divergences': indicators.get('divergences', [])
            },
            'patterns': patterns.get('pattern_summary', {}),
            'metadata': {
                'symbol': symbol,
                'techniques_used': techniques_used,
                'timestamp': datetime.now().isoformat(),
                'market_regime': indicators.get('market_regime'),
                'volatility': indicators.get('volatility'),
                'pattern_list': patterns.get('pattern_list', [])
            }
        }

        # Update database with coin profile
        self.db.update_coin_profile(symbol, metadata)

        # Update technique usage stats
        for technique in techniques_used:
            self.db.update_technique_stats(technique, won=None)

        # Update pattern stats
        for pattern_name in patterns.get('pattern_list', []):
            self.db.update_pattern_stats(pattern_name, won=None)

        return signal

    def _calculate_confidence(self, action: str, indicators: Dict,
                             patterns: Dict, metadata: Dict) -> float:
        """
        Calculate confidence score (0-1) for signal
        Combines multiple factors with weighted scoring
        """
        confidence = 0.5  # Base confidence

        # 1. RSI contribution (20% weight)
        rsi = indicators.get('rsi', 50)
        if action == 'LONG':
            if rsi < 30:
                confidence += 0.15
            elif rsi < 40:
                confidence += 0.08
            elif rsi > 60:
                confidence -= 0.05
        else:  # SHORT
            if rsi > 70:
                confidence += 0.15
            elif rsi > 60:
                confidence += 0.08
            elif rsi < 40:
                confidence -= 0.05

        # 2. Stochastic + KDJ (15% weight)
        stoch_k = indicators.get('stoch_k', 50)
        kdj_j = indicators.get('kdj_j', 50)

        if action == 'LONG':
            if stoch_k < 20 or kdj_j < 0:
                confidence += 0.12
            elif stoch_k < 30:
                confidence += 0.06
        else:  # SHORT
            if stoch_k > 80 or kdj_j > 100:
                confidence += 0.12
            elif stoch_k > 70:
                confidence += 0.06

        # 3. MACD alignment (10% weight)
        macd_hist = indicators.get('macd_hist', 0)
        if (action == 'LONG' and macd_hist > 0) or (action == 'SHORT' and macd_hist < 0):
            confidence += 0.08
        else:
            confidence -= 0.03

        # 4. Volume anomaly (8% weight)
        volume_ratio = indicators.get('volume_ratio', 1.0)
        if volume_ratio > 2:
            confidence += 0.08
        elif volume_ratio > 1.5:
            confidence += 0.04

        # 5. Pattern clusters (15% weight)
        pattern_summary = patterns.get('pattern_summary', {})
        total_patterns = pattern_summary.get('total_patterns', 0)

        if total_patterns > 0:
            bull_signals = pattern_summary.get('bullish_signals', 0)
            bear_signals = pattern_summary.get('bearish_signals', 0)

            if action == 'LONG' and bull_signals > bear_signals:
                confidence += min(0.15, bull_signals * 0.03)
            elif action == 'SHORT' and bear_signals > bull_signals:
                confidence += min(0.15, bear_signals * 0.03)
            elif (action == 'LONG' and bear_signals > bull_signals) or \
                 (action == 'SHORT' and bull_signals > bear_signals):
                confidence -= 0.08

        # 6. Divergences (12% weight)
        divergences = indicators.get('divergences', [])
        if action == 'LONG' and 'bullish_divergence' in divergences:
            confidence += 0.12
        elif action == 'SHORT' and 'bearish_divergence' in divergences:
            confidence += 0.12

        # 7. Trend strength (ADX) (10% weight)
        adx = indicators.get('adx', 20)
        if adx > 25:
            confidence += 0.08
        elif adx > 20:
            confidence += 0.04
        else:
            confidence -= 0.02  # Weak trend

        # 8. Bollinger position (5% weight)
        bb_position = indicators.get('bb_position', 0.5)
        if action == 'LONG' and bb_position < 0.2:
            confidence += 0.05
        elif action == 'SHORT' and bb_position > 0.8:
            confidence += 0.05

        # 9. MFI (5% weight)
        mfi = indicators.get('mfi', 50)
        if action == 'LONG' and mfi < 20:
            confidence += 0.05
        elif action == 'SHORT' and mfi > 80:
            confidence += 0.05

        # 10. Technique historical performance
        techniques = self._identify_techniques(indicators, patterns)
        technique_boost = 1.0

        for technique in techniques:
            boost = self.db.get_technique_boost(technique)
            technique_boost *= boost

        confidence *= technique_boost

        # 11. Coin historical performance
        coin_profile = self.db.get_coin_profile(metadata.get('symbol', ''))
        if coin_profile:
            win_rate = coin_profile.get('win_rate', 0.5)
            if win_rate > 0.6:
                confidence *= 1.1
            elif win_rate < 0.4:
                confidence *= 0.9

        # Normalize to 0-1 range, then map to 5-95% for display
        confidence = max(0.0, min(1.0, confidence))

        return confidence

    def _check_extreme_conditions(self, indicators: Dict, patterns: Dict) -> Optional[str]:
        """
        Check for extreme conditions that warrant forcing a signal
        even if Q-learning says WAIT
        """
        rsi = indicators.get('rsi', 50)
        kdj_j = indicators.get('kdj_j', 50)
        stoch_k = indicators.get('stoch_k', 50)
        divergences = indicators.get('divergences', [])

        # Extreme oversold + divergence
        if (rsi < 25 or kdj_j < -10) and 'bullish_divergence' in divergences:
            return 'LONG'

        # Extreme overbought + divergence
        if (rsi > 75 or kdj_j > 110) and 'bearish_divergence' in divergences:
            return 'SHORT'

        # Multiple oversold indicators
        oversold_count = sum([
            rsi < 30,
            stoch_k < 20,
            kdj_j < 0,
            indicators.get('mfi', 50) < 20,
            indicators.get('bb_position', 0.5) < 0.15
        ])

        if oversold_count >= 3:
            return 'LONG'

        # Multiple overbought indicators
        overbought_count = sum([
            rsi > 70,
            stoch_k > 80,
            kdj_j > 100,
            indicators.get('mfi', 50) > 80,
            indicators.get('bb_position', 0.5) > 0.85
        ])

        if overbought_count >= 3:
            return 'SHORT'

        # Strong pattern confluence
        pattern_summary = patterns.get('pattern_summary', {})
        if pattern_summary.get('total_patterns', 0) >= 4:
            bull_signals = pattern_summary.get('bullish_signals', 0)
            bear_signals = pattern_summary.get('bearish_signals', 0)

            if bull_signals >= 4 and bear_signals == 0:
                return 'LONG'
            elif bear_signals >= 4 and bull_signals == 0:
                return 'SHORT'

        return None

    def _is_extreme_condition(self, indicators: Dict) -> bool:
        """Check if current conditions are extreme"""
        rsi = indicators.get('rsi', 50)
        kdj_j = indicators.get('kdj_j', 50)
        stoch_k = indicators.get('stoch_k', 50)

        # RSI extremes
        if rsi < 25 or rsi > 75:
            return True

        # KDJ J-line extremes
        if kdj_j < -10 or kdj_j > 110:
            return True

        # Stochastic extremes
        if stoch_k < 15 or stoch_k > 85:
            return True

        # Divergence present
        if indicators.get('divergences'):
            return True

        return False

    def _identify_techniques(self, indicators: Dict, patterns: Dict) -> list:
        """Identify which techniques contributed to the signal"""
        techniques = []

        rsi = indicators.get('rsi', 50)
        if rsi < 30 or rsi > 70:
            techniques.append('rsi_extreme')

        stoch_k = indicators.get('stoch_k', 50)
        if stoch_k < 20 or stoch_k > 80:
            techniques.append('stochastic_extreme')

        kdj_j = indicators.get('kdj_j', 50)
        if kdj_j < 0 or kdj_j > 100:
            techniques.append('kdj_extreme')

        if indicators.get('divergences'):
            techniques.append('divergence')

        macd_hist = indicators.get('macd_hist', 0)
        if abs(macd_hist) > 0:
            techniques.append('macd_trend')

        pattern_summary = patterns.get('pattern_summary', {})
        if pattern_summary.get('total_patterns', 0) > 0:
            techniques.append('pattern_recognition')

        volume_ratio = indicators.get('volume_ratio', 1.0)
        if volume_ratio > 1.5:
            techniques.append('volume_spike')

        adx = indicators.get('adx', 20)
        if adx > 25:
            techniques.append('strong_trend')

        bb_position = indicators.get('bb_position', 0.5)
        if bb_position < 0.2 or bb_position > 0.8:
            techniques.append('bollinger_extreme')

        mfi = indicators.get('mfi', 50)
        if mfi < 20 or mfi > 80:
            techniques.append('mfi_extreme')

        return techniques

    def format_signal_for_display(self, signal: Dict) -> str:
        """Format signal for human-readable output"""
        # Validate and clamp confidence to valid range
        confidence = max(0.0, min(1.0, signal.get('confidence', 0.5)))
        confidence_pct = int(confidence * 100)

        # Map confidence to display range 5-95%
        display_confidence = 5 + (confidence_pct * 0.9)

        output = f"""
{'='*60}
Symbol: {signal['symbol']}
Action: {signal['action']}
Confidence: {display_confidence:.1f}%
Entry: ${signal['entry_price']:.4f}
Target: ${signal['target_price']:.4f}
Stop: ${signal['stop_price']:.4f}
ATR: ${signal['atr']:.4f}

Key Indicators:
  RSI: {signal['indicators']['rsi']:.2f}
  Stochastic K: {signal['indicators']['stoch_k']:.2f}
  KDJ J: {signal['indicators']['kdj_j']:.2f}
  MACD Histogram: {signal['indicators']['macd_hist']:.4f}
  ADX: {signal['indicators']['adx']:.2f}
  MFI: {signal['indicators']['mfi']:.2f}
  Volume Ratio: {signal['indicators']['volume_ratio']:.2f}x

Patterns: {len(signal['metadata']['pattern_list'])} detected
Divergences: {', '.join(signal['indicators']['divergences']) if signal['indicators']['divergences'] else 'None'}
Market Regime: {signal['metadata']['market_regime']}
Volatility: {signal['metadata']['volatility']:.2f}%
{'='*60}
"""
        return output
