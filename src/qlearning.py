"""
Q-Learning agent for trading signal generation
State modeling and reinforcement learning
"""
import random
import hashlib
from typing import Dict, List, Tuple, Optional
import config


class QLearningAgent:
    """Tabular Q-learning agent for trading decisions"""

    ACTIONS = ['LONG', 'SHORT', 'WAIT']

    def __init__(self, database, epsilon: float = config.INITIAL_EPSILON):
        self.db = database
        self.q_table = database.load_q_table()
        self.epsilon = epsilon
        self.learning_rate = config.LEARNING_RATE
        self.discount_factor = config.DISCOUNT_FACTOR

    def build_state(self, indicators: Dict, patterns: Dict, metadata: Dict) -> str:
        """
        Build compact state representation from indicators, patterns, and market data
        Creates a unique string token for Q-table indexing
        """
        state_components = []

        # RSI buckets
        rsi = indicators.get('rsi', 50)
        if rsi < 30:
            state_components.append('rsi_oversold')
        elif rsi > 70:
            state_components.append('rsi_overbought')
        elif rsi < 40:
            state_components.append('rsi_low')
        elif rsi > 60:
            state_components.append('rsi_high')
        else:
            state_components.append('rsi_neutral')

        # MACD regime
        macd_hist = indicators.get('macd_hist', 0)
        if macd_hist > 0:
            state_components.append('macd_bullish')
        else:
            state_components.append('macd_bearish')

        # Bollinger position
        bb_pos = indicators.get('bb_position', 0.5)
        if bb_pos < 0.2:
            state_components.append('bb_lower')
        elif bb_pos > 0.8:
            state_components.append('bb_upper')
        else:
            state_components.append('bb_middle')

        # Stochastic
        stoch_k = indicators.get('stoch_k', 50)
        if stoch_k < 20:
            state_components.append('stoch_oversold')
        elif stoch_k > 80:
            state_components.append('stoch_overbought')
        else:
            state_components.append('stoch_neutral')

        # KDJ J-line
        kdj_j = indicators.get('kdj_j', 50)
        if kdj_j < 0:
            state_components.append('kdj_extreme_oversold')
        elif kdj_j > 100:
            state_components.append('kdj_extreme_overbought')

        # ADX trend strength
        adx = indicators.get('adx', 20)
        plus_di = indicators.get('plus_di', 25)
        minus_di = indicators.get('minus_di', 25)
        if adx > 25:
            state_components.append('strong_trend')
        elif adx > 20:
            state_components.append('moderate_trend')
        else:
            state_components.append('weak_trend')

        if plus_di > minus_di * 1.1:
            state_components.append('di_bullish')
        elif minus_di > plus_di * 1.1:
            state_components.append('di_bearish')
        else:
            state_components.append('di_neutral')

        # Aroon trend timing
        aroon_osc = indicators.get('aroon_osc', 0)
        if aroon_osc > 50:
            state_components.append('aroon_bullish')
        elif aroon_osc < -50:
            state_components.append('aroon_bearish')
        else:
            state_components.append('aroon_neutral')

        # MFI
        mfi = indicators.get('mfi', 50)
        if mfi < 20:
            state_components.append('mfi_oversold')
        elif mfi > 80:
            state_components.append('mfi_overbought')

        # SMA alignment
        close = indicators.get('close', 0)
        sma_20 = indicators.get('sma_20', close)
        sma_50 = indicators.get('sma_50', close)

        if close > sma_20 > sma_50:
            state_components.append('sma_aligned_bullish')
        elif close < sma_20 < sma_50:
            state_components.append('sma_aligned_bearish')
        else:
            state_components.append('sma_mixed')

        # Ichimoku cloud
        cloud_pos = indicators.get('price_vs_cloud', 'neutral')
        state_components.append(f'cloud_{cloud_pos}')

        # Volatility
        volatility = indicators.get('volatility', 0)
        if volatility > 3:
            state_components.append('high_volatility')
        elif volatility > 1.5:
            state_components.append('medium_volatility')
        else:
            state_components.append('low_volatility')

        # Volume
        volume_ratio = indicators.get('volume_ratio', 1.0)
        obv_slope = indicators.get('obv_slope', 0)
        if volume_ratio > 2:
            state_components.append('volume_spike')
        elif volume_ratio > 1.2:
            state_components.append('volume_high')
        else:
            state_components.append('volume_normal')

        if obv_slope > 0:
            state_components.append('obv_accumulation')
        elif obv_slope < 0:
            state_components.append('obv_distribution')

        # Divergences
        divergences = indicators.get('divergences', [])
        if 'bullish_divergence' in divergences:
            state_components.append('div_bullish')
        if 'bearish_divergence' in divergences:
            state_components.append('div_bearish')

        # Patterns
        pattern_summary = patterns.get('pattern_summary', {})
        if pattern_summary.get('bullish_signals', 0) > pattern_summary.get('bearish_signals', 0):
            state_components.append('patterns_bullish')
        elif pattern_summary.get('bearish_signals', 0) > pattern_summary.get('bullish_signals', 0):
            state_components.append('patterns_bearish')

        # Market regime
        regime = indicators.get('market_regime', 'ranging')
        state_components.append(f'regime_{regime}')

        # Williams %R
        willr = indicators.get('willr', -50)
        if willr < -80:
            state_components.append('willr_oversold')
        elif willr > -20:
            state_components.append('willr_overbought')

        # CCI
        cci = indicators.get('cci', 0)
        if cci < -100:
            state_components.append('cci_oversold')
        elif cci > 100:
            state_components.append('cci_overbought')

        # SAR and regression trend
        sar = indicators.get('sar', close)
        linearreg_slope = indicators.get('linearreg_slope', 0)
        if close > sar:
            state_components.append('sar_bullish')
        elif close < sar:
            state_components.append('sar_bearish')

        if linearreg_slope > 0:
            state_components.append('slope_bullish')
        elif linearreg_slope < 0:
            state_components.append('slope_bearish')

        # Create state string
        state_str = '|'.join(sorted(state_components))

        # Hash if too long (for database efficiency)
        if len(state_str) > 200:
            state_str = hashlib.md5(state_str.encode()).hexdigest()

        return state_str

    def get_q_values(self, state: str) -> Dict[str, float]:
        """Get Q-values for a state, initialize if new"""
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in self.ACTIONS}
        return self.q_table[state]

    def select_action(self, state: str, indicators: Dict, patterns: Dict) -> str:
        """
        Select action using epsilon-greedy with heuristic fallback
        """
        # Epsilon-greedy exploration
        if random.random() < self.epsilon:
            return random.choice(self.ACTIONS)

        # Get Q-values
        q_values = self.get_q_values(state)

        # If all Q-values are zero, use heuristic
        if all(v == 0.0 for v in q_values.values()):
            return self._heuristic_action(indicators, patterns)

        # Exploit: choose best action
        max_q = max(q_values.values())
        best_actions = [action for action, q in q_values.items() if q == max_q]

        return random.choice(best_actions)

    def _heuristic_action(self, indicators: Dict, patterns: Dict) -> str:
        """
        Fallback heuristic when Q-values are uninformed
        Uses technical analysis rules
        """
        score = 0.0

        rsi = indicators.get('rsi', 50)
        macd_hist = indicators.get('macd_hist', 0)

        # Directional movement confirms trend direction
        plus_di = indicators.get('plus_di', 25)
        minus_di = indicators.get('minus_di', 25)
        if plus_di > minus_di * 1.1:
            score += 1.2
        elif minus_di > plus_di * 1.1:
            score -= 1.2

        # Aroon and SAR timing
        aroon_osc = indicators.get('aroon_osc', 0)
        if aroon_osc > 50:
            score += 1
        elif aroon_osc < -50:
            score -= 1

        close = indicators.get('close', 0)
        sar = indicators.get('sar', close)
        if close > sar:
            score += 0.8
        elif close < sar:
            score -= 0.8

        linearreg_slope = indicators.get('linearreg_slope', 0)
        if linearreg_slope > 0:
            score += 0.7
        elif linearreg_slope < 0:
            score -= 0.7

        obv_slope = indicators.get('obv_slope', 0)
        if obv_slope > 0:
            score += 0.8
        elif obv_slope < 0:
            score -= 0.8

        ppo = indicators.get('ppo', 0)
        trix = indicators.get('trix', 0)
        if ppo > 0:
            score += 0.5
        elif ppo < 0:
            score -= 0.5
        if trix > 0:
            score += 0.5
        elif trix < 0:
            score -= 0.5

        if config.USE_LEGACY_OSCILLATOR_SCORING:
            if rsi < 30:
                score += 1
            elif rsi > 70:
                score -= 1

            if macd_hist > 0:
                score += 0.5
            elif macd_hist < 0:
                score -= 0.5

            stoch_k = indicators.get('stoch_k', 50)
            if stoch_k < 20:
                score += 0.8
            elif stoch_k > 80:
                score -= 0.8

            kdj_j = indicators.get('kdj_j', 50)
            if kdj_j < 0:
                score += 0.8
            elif kdj_j > 100:
                score -= 0.8

        # Divergences
        divergences = indicators.get('divergences', [])
        if 'bullish_divergence' in divergences:
            score += 2
        if 'bearish_divergence' in divergences:
            score -= 2

        # Pattern signals
        pattern_summary = patterns.get('pattern_summary', {})
        bull_signals = pattern_summary.get('bullish_signals', 0)
        bear_signals = pattern_summary.get('bearish_signals', 0)
        score += (bull_signals - bear_signals) * 0.5

        if config.USE_LEGACY_OSCILLATOR_SCORING:
            mfi = indicators.get('mfi', 50)
            if mfi < 20:
                score += 0.6
            elif mfi > 80:
                score -= 0.6

        # Trend alignment
        sma_20 = indicators.get('sma_20', close)
        sma_50 = indicators.get('sma_50', close)

        if close > sma_20 > sma_50:
            score += 1.5
        elif close < sma_20 < sma_50:
            score -= 1.5

        # Decide action
        if score > 2:
            return 'LONG'
        elif score < -2:
            return 'SHORT'
        else:
            return 'WAIT'

    def update_q_value(self, state: str, action: str, reward: float,
                       next_state: Optional[str] = None):
        """
        Update Q-value using Q-learning update rule
        Q(s,a) = Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
        """
        current_q = self.get_q_values(state)[action]

        if next_state is not None:
            max_next_q = max(self.get_q_values(next_state).values())
        else:
            max_next_q = 0.0

        # Q-learning update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )

        self.q_table[state][action] = new_q

    def calculate_reward(self, action: str, outcome: str, pnl: float,
                        indicators: Dict, patterns: Dict, metadata: Dict) -> float:
        """
        Calculate reward based on outcome and various factors
        """
        base_reward = 0.0

        # Outcome-based reward
        if outcome == 'WIN':
            base_reward = 10.0 + (pnl * 100)  # Scale PnL to reasonable range
        elif outcome == 'LOSS':
            base_reward = -10.0 + (pnl * 100)  # pnl will be negative
        elif outcome == 'NEUTRAL':
            base_reward = -1.0  # Small penalty for no profit
        else:
            # Simulated reward based on signal quality
            base_reward = self._simulate_reward(action, indicators, patterns)

        # Apply multipliers

        # 1. Technique win-rates
        technique_boost = 1.0
        for technique in metadata.get('techniques_used', []):
            boost = self.db.get_technique_boost(technique)
            technique_boost *= boost

        # 2. Coin historical performance
        coin_profile = self.db.get_coin_profile(metadata.get('symbol', ''))
        if coin_profile and coin_profile.get('win_rate', 0) > 0.5:
            technique_boost *= 1.1

        # 3. Pattern confidence
        pattern_summary = patterns.get('pattern_summary', {})
        if pattern_summary.get('total_patterns', 0) > 3:
            technique_boost *= 1.15

        # 4. Extreme conditions bonus
        rsi = indicators.get('rsi', 50)
        if (action == 'LONG' and rsi < 30) or (action == 'SHORT' and rsi > 70):
            technique_boost *= 1.2

        return base_reward * technique_boost

    def _simulate_reward(self, action: str, indicators: Dict, patterns: Dict) -> float:
        """
        Simulate reward when actual outcome not yet known
        Based on signal quality
        """
        score = 0.0

        # Alignment checks
        rsi = indicators.get('rsi', 50)
        macd_hist = indicators.get('macd_hist', 0)
        stoch_k = indicators.get('stoch_k', 50)

        if action == 'LONG':
            # Bullish indicators
            if rsi < 35:
                score += 2
            if macd_hist > 0:
                score += 1
            if stoch_k < 25:
                score += 2
            if 'bullish_divergence' in indicators.get('divergences', []):
                score += 3

            # Pattern confirmation
            pattern_summary = patterns.get('pattern_summary', {})
            if pattern_summary.get('bullish_signals', 0) > 0:
                score += pattern_summary['bullish_signals']

        elif action == 'SHORT':
            # Bearish indicators
            if rsi > 65:
                score += 2
            if macd_hist < 0:
                score += 1
            if stoch_k > 75:
                score += 2
            if 'bearish_divergence' in indicators.get('divergences', []):
                score += 3

            # Pattern confirmation
            pattern_summary = patterns.get('pattern_summary', {})
            if pattern_summary.get('bearish_signals', 0) > 0:
                score += pattern_summary['bearish_signals']

        else:  # WAIT
            # Reward WAIT in uncertain conditions
            if 40 < rsi < 60:
                score += 1
            if abs(macd_hist) < 0.1:
                score += 1

        # Normalize to [-5, 5] range
        return max(-5, min(5, score))

    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(config.MIN_EPSILON, self.epsilon * config.EPSILON_DECAY)

    def save_q_table(self):
        """Persist Q-table to database"""
        self.db.save_q_table(self.q_table)

    def get_statistics(self) -> Dict:
        """Get Q-learning statistics"""
        return {
            'q_table_size': len(self.q_table),
            'epsilon': self.epsilon,
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'total_states': len(self.q_table),
            'avg_q_value': sum(max(q.values()) for q in self.q_table.values()) / len(self.q_table)
                           if len(self.q_table) > 0 else 0.0
        }
