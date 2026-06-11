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

        if config.STRICT_SIGNAL_FILTERS:
            passes_gate, rejection_reason = self._passes_quality_gate(
                symbol=symbol,
                action=action,
                confidence=confidence,
                indicators=indicators,
                patterns=patterns,
                entry_price=current_price,
                target_price=target_price,
                stop_price=stop_price,
                techniques_used=techniques_used
            )
            if not passes_gate:
                return None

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
                'plus_di': indicators.get('plus_di'),
                'minus_di': indicators.get('minus_di'),
                'aroon_osc': indicators.get('aroon_osc'),
                'sar': indicators.get('sar'),
                'linearreg_slope': indicators.get('linearreg_slope'),
                'obv_slope': indicators.get('obv_slope'),
                'natr': indicators.get('natr'),
                'ppo': indicators.get('ppo'),
                'trix': indicators.get('trix'),
                'ultosc': indicators.get('ultosc'),
                'cmo': indicators.get('cmo'),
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
        confidence = 0.35  # Base confidence; earned confirmation raises it.

        if config.USE_LEGACY_OSCILLATOR_SCORING:
            confidence += self._legacy_oscillator_score(action, indicators)

        # 1. Pattern clusters, but only modest weight.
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

        # 2. Divergences are useful, but not decisive alone.
        divergences = indicators.get('divergences', [])
        if action == 'LONG' and 'bullish_divergence' in divergences:
            confidence += 0.08
        elif action == 'SHORT' and 'bearish_divergence' in divergences:
            confidence += 0.08

        # 3. Directional confirmation from less crowded trend/flow features.
        confirmation = self._direction_confirmation_score(action, indicators)
        confidence += min(0.32, confirmation * 0.055)

        # 4. Penalize chop and excessive volatility.
        adx = indicators.get('adx', 20)
        natr = indicators.get('natr', 0)
        if adx < 16:
            confidence -= 0.08
        if natr > 8:
            confidence -= 0.08

        # 5. Historical technique performance.
        techniques = self._identify_techniques(indicators, patterns)
        technique_boost = 1.0

        for technique in techniques:
            boost = self.db.get_technique_boost(technique)
            technique_boost *= boost

        confidence *= technique_boost

        conflict_count = self._direction_conflict_count(action, indicators, patterns)
        confidence -= min(0.25, conflict_count * 0.08)

        # 6. Coin historical performance.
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

    @staticmethod
    def _legacy_oscillator_score(action: str, indicators: Dict) -> float:
        """Optional classic RSI/Stoch/KDJ/MACD/Bollinger scoring."""
        score = 0.0
        rsi = indicators.get('rsi', 50)
        stoch_k = indicators.get('stoch_k', 50)
        kdj_j = indicators.get('kdj_j', 50)
        macd_hist = indicators.get('macd_hist', 0)
        bb_position = indicators.get('bb_position', 0.5)
        mfi = indicators.get('mfi', 50)

        if action == 'LONG':
            if rsi < 30:
                score += 0.08
            if stoch_k < 20 or kdj_j < 0:
                score += 0.06
            if macd_hist > 0:
                score += 0.04
            if bb_position < 0.2:
                score += 0.03
            if mfi < 20:
                score += 0.03
        elif action == 'SHORT':
            if rsi > 70:
                score += 0.08
            if stoch_k > 80 or kdj_j > 100:
                score += 0.06
            if macd_hist < 0:
                score += 0.04
            if bb_position > 0.8:
                score += 0.03
            if mfi > 80:
                score += 0.03

        return score

    @staticmethod
    def _direction_confirmation_score(action: str, indicators: Dict) -> int:
        """Count directional confirmations from trend, volume, and momentum indicators."""
        close = indicators.get('close', 0)
        plus_di = indicators.get('plus_di', 25)
        minus_di = indicators.get('minus_di', 25)
        aroon_osc = indicators.get('aroon_osc', 0)
        sar = indicators.get('sar', close)
        linearreg_slope = indicators.get('linearreg_slope', 0)
        obv_slope = indicators.get('obv_slope', 0)
        ppo = indicators.get('ppo', 0)
        trix = indicators.get('trix', 0)

        checks = []
        if action == 'LONG':
            checks = [
                plus_di > minus_di * 1.1,
                aroon_osc > 35,
                close > sar,
                linearreg_slope > 0,
                obv_slope > 0,
                ppo > 0,
                trix > 0,
            ]
        elif action == 'SHORT':
            checks = [
                minus_di > plus_di * 1.1,
                aroon_osc < -35,
                close < sar,
                linearreg_slope < 0,
                obv_slope < 0,
                ppo < 0,
                trix < 0,
            ]

        return sum(bool(check) for check in checks)

    @classmethod
    def _direction_conflict_count(cls, action: str, indicators: Dict, patterns: Dict) -> int:
        """Count obvious conflicts between selected action and indicator direction."""
        divergences = indicators.get('divergences', [])
        rsi = indicators.get('rsi', 50)
        stoch_k = indicators.get('stoch_k', 50)
        plus_di = indicators.get('plus_di', 25)
        minus_di = indicators.get('minus_di', 25)
        aroon_osc = indicators.get('aroon_osc', 0)
        close = indicators.get('close', 0)
        sar = indicators.get('sar', close)
        linearreg_slope = indicators.get('linearreg_slope', 0)
        pattern_summary = patterns.get('pattern_summary', {})
        bull_signals = pattern_summary.get('bullish_signals', 0)
        bear_signals = pattern_summary.get('bearish_signals', 0)

        if action == 'LONG':
            checks = [
                'bearish_divergence' in divergences,
                rsi > 72,
                stoch_k > 88,
                bear_signals > bull_signals,
                minus_di > plus_di * 1.2,
                aroon_osc < -50,
                close < sar,
                linearreg_slope < 0,
            ]
        elif action == 'SHORT':
            checks = [
                'bullish_divergence' in divergences,
                rsi < 28,
                stoch_k < 12,
                bull_signals > bear_signals,
                plus_di > minus_di * 1.2,
                aroon_osc > 50,
                close > sar,
                linearreg_slope > 0,
            ]
        else:
            checks = [True]

        return sum(bool(check) for check in checks)

    def _passes_quality_gate(self, symbol: str, action: str, confidence: float,
                             indicators: Dict, patterns: Dict, entry_price: float,
                             target_price: float, stop_price: float,
                             techniques_used: list) -> tuple:
        """Reject signals with weak structure or poor symbol history."""
        if confidence < config.MIN_CONFIDENCE:
            return False, 'confidence_below_minimum'

        risk_reward = self._risk_reward(entry_price, target_price, stop_price)
        if risk_reward < config.MIN_RISK_REWARD:
            return False, 'risk_reward_too_low'

        if len(techniques_used) < config.MIN_SIGNAL_CONFLUENCE:
            return False, 'not_enough_confluence'

        confirmations = self._direction_confirmation_score(action, indicators)
        if confirmations < config.MIN_SIGNAL_CONFLUENCE:
            return False, 'not_enough_direction_confirmation'

        if self._direction_conflict_count(action, indicators, patterns) > 1:
            return False, 'direction_conflict'

        performance = self.db.get_symbol_performance(symbol)
        if performance.get('total', 0) >= config.SYMBOL_PERFORMANCE_MIN_EVALUATIONS:
            if performance.get('win_rate', 0.0) < config.SYMBOL_PERFORMANCE_MIN_WIN_RATE:
                return False, 'symbol_win_rate_too_low'
            if performance.get('avg_pnl', 0.0) < config.SYMBOL_PERFORMANCE_MIN_AVG_PNL:
                return False, 'symbol_avg_pnl_too_low'

        return True, None

    @staticmethod
    def _risk_reward(entry_price: float, target_price: float, stop_price: float) -> float:
        """Calculate reward/risk ratio."""
        reward = abs(target_price - entry_price)
        risk = abs(entry_price - stop_price)
        if risk <= 0:
            return 0.0
        return reward / risk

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

        if config.USE_LEGACY_OSCILLATOR_SCORING:
            rsi = indicators.get('rsi', 50)
            if rsi < 30 or rsi > 70:
                techniques.append('rsi_extreme')

            stoch_k = indicators.get('stoch_k', 50)
            if stoch_k < 20 or stoch_k > 80:
                techniques.append('stochastic_extreme')

            kdj_j = indicators.get('kdj_j', 50)
            if kdj_j < 0 or kdj_j > 100:
                techniques.append('kdj_extreme')

            macd_hist = indicators.get('macd_hist', 0)
            if abs(macd_hist) > 0:
                techniques.append('macd_trend')

            bb_position = indicators.get('bb_position', 0.5)
            if bb_position < 0.2 or bb_position > 0.8:
                techniques.append('bollinger_extreme')

            mfi = indicators.get('mfi', 50)
            if mfi < 20 or mfi > 80:
                techniques.append('mfi_extreme')

        if indicators.get('divergences'):
            techniques.append('divergence')

        pattern_summary = patterns.get('pattern_summary', {})
        if pattern_summary.get('total_patterns', 0) > 0:
            techniques.append('pattern_recognition')

        volume_ratio = indicators.get('volume_ratio', 1.0)
        if volume_ratio > 1.5:
            techniques.append('volume_spike')

        adx = indicators.get('adx', 20)
        if adx > 25:
            techniques.append('strong_trend')

        plus_di = indicators.get('plus_di', 25)
        minus_di = indicators.get('minus_di', 25)
        if abs(plus_di - minus_di) > 5:
            techniques.append('directional_movement')

        aroon_osc = indicators.get('aroon_osc', 0)
        if abs(aroon_osc) > 50:
            techniques.append('aroon_trend')

        close = indicators.get('close', 0)
        sar = indicators.get('sar', close)
        if close != sar:
            techniques.append('parabolic_sar')

        linearreg_slope = indicators.get('linearreg_slope', 0)
        if abs(linearreg_slope) > 0:
            techniques.append('linearreg_slope')

        obv_slope = indicators.get('obv_slope', 0)
        if abs(obv_slope) > 0:
            techniques.append('obv_flow')

        return techniques

    def format_signal_for_display(self, signal: Dict) -> str:
        """Format signal for human-readable output"""
        confidence_pct = int(signal['confidence'] * 100)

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
