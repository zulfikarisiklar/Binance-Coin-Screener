from src.database import Database
from src.qlearning import QLearningAgent


def test_build_state_and_heuristic_action_for_oversold_market(tmp_path):
    db = Database(str(tmp_path / "scanner.db"))
    agent = QLearningAgent(db, epsilon=0.0)

    indicators = {
        "rsi": 24,
        "macd_hist": 1.2,
        "bb_position": 0.1,
        "stoch_k": 12,
        "kdj_j": -5,
        "adx": 32,
        "mfi": 18,
        "close": 110,
        "sma_20": 100,
        "sma_50": 90,
        "divergences": [],
    }
    patterns = {
        "pattern_summary": {
            "bullish_signals": 2,
            "bearish_signals": 0,
        }
    }

    state = agent.build_state(indicators, patterns, {"symbol": "BTCUSDT"})
    action = agent.select_action(state, indicators, patterns)

    assert len(state) == 32
    assert action == "LONG"


def test_q_value_update_changes_state_action_value(tmp_path):
    db = Database(str(tmp_path / "scanner.db"))
    agent = QLearningAgent(db, epsilon=0.0)

    agent.update_q_value("state-a", "LONG", reward=10.0)

    assert agent.get_q_values("state-a")["LONG"] == 1.0
