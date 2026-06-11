import pytest

from src.signals import SignalGenerator


class FakeAgent:
    def build_state(self, indicators, patterns, metadata):
        return "test-state"

    def select_action(self, state, indicators, patterns):
        return "LONG"


class FakeDatabase:
    def __init__(self, performance=None):
        self.coin_profiles = []
        self.techniques = []
        self.patterns = []
        self.performance = performance or {"total": 0, "win_rate": 0.0, "avg_pnl": 0.0}

    def get_technique_boost(self, technique):
        return 1.0

    def get_coin_profile(self, symbol):
        return None

    def get_symbol_performance(self, symbol):
        return self.performance

    def update_coin_profile(self, symbol, metadata):
        self.coin_profiles.append((symbol, metadata))

    def update_technique_stats(self, technique, won=None, reward=0.0):
        self.techniques.append((technique, won, reward))

    def update_pattern_stats(self, pattern_name, won=None):
        self.patterns.append((pattern_name, won))


def test_generate_signal_uses_atr_targets_and_stops():
    db = FakeDatabase()
    generator = SignalGenerator(FakeAgent(), db)
    indicators = {
        "rsi": 24,
        "macd_hist": 1.0,
        "stoch_k": 10,
        "kdj_j": -4,
        "adx": 30,
        "mfi": 18,
        "bb_position": 0.1,
        "volume_ratio": 2.2,
        "divergences": ["bullish_divergence"],
        "atr": 5.0,
        "close": 100.0,
        "plus_di": 35,
        "minus_di": 18,
        "aroon_osc": 65,
        "sar": 94,
        "linearreg_slope": 0.4,
        "obv_slope": 1000,
        "ppo": 1.2,
        "trix": 0.2,
        "market_regime": "trending",
        "volatility": 1.5,
    }
    patterns = {
        "pattern_summary": {
            "total_patterns": 1,
            "bullish_signals": 1,
            "bearish_signals": 0,
        },
        "pattern_list": ["hammer"],
    }

    signal = generator.generate_signal("BTCUSDT", indicators, patterns, current_price=100.0)

    assert signal["action"] == "LONG"
    assert signal["target_price"] == pytest.approx(115.0)
    assert signal["stop_price"] == pytest.approx(90.0)
    assert signal["confidence"] >= 0.4
    assert db.coin_profiles == [("BTCUSDT", {"symbol": "BTCUSDT"})]
    assert ("hammer", None) in db.patterns


def test_generate_signal_rejects_symbol_with_bad_history():
    db = FakeDatabase(performance={"total": 5, "win_rate": 0.2, "avg_pnl": -0.05})
    generator = SignalGenerator(FakeAgent(), db)
    indicators = {
        "rsi": 24,
        "macd_hist": 1.0,
        "stoch_k": 10,
        "kdj_j": -4,
        "adx": 30,
        "mfi": 18,
        "bb_position": 0.1,
        "volume_ratio": 2.2,
        "divergences": ["bullish_divergence"],
        "atr": 5.0,
        "close": 100.0,
        "plus_di": 35,
        "minus_di": 18,
        "aroon_osc": 65,
        "sar": 94,
        "linearreg_slope": 0.4,
        "obv_slope": 1000,
        "ppo": 1.2,
        "trix": 0.2,
    }
    patterns = {
        "pattern_summary": {
            "total_patterns": 1,
            "bullish_signals": 1,
            "bearish_signals": 0,
        },
        "pattern_list": ["hammer"],
    }

    signal = generator.generate_signal("BTCUSDT", indicators, patterns, current_price=100.0)

    assert signal is None
    assert db.coin_profiles == []
