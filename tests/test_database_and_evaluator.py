from datetime import datetime, timedelta

from src.database import Database
from src.evaluator import PredictionEvaluator


class FakeClient:
    def get_current_price(self, symbol):
        return 115.0


class FakeAgent:
    def __init__(self):
        self.reward_inputs = None
        self.updated = None
        self.saved = False

    def calculate_reward(self, action, outcome, pnl, indicators, patterns, metadata):
        self.reward_inputs = {
            "action": action,
            "outcome": outcome,
            "pnl": pnl,
            "indicators": indicators,
            "patterns": patterns,
            "metadata": metadata,
        }
        return 12.5

    def update_q_value(self, state, action, reward):
        self.updated = (state, action, reward)

    def save_q_table(self):
        self.saved = True


def test_database_joins_signal_data_for_unevaluated_predictions(tmp_path):
    db = Database(str(tmp_path / "scanner.db"))
    signal_id = db.save_signal({
        "symbol": "BTCUSDT",
        "action": "LONG",
        "confidence": 0.8,
        "entry_price": 100.0,
        "target_price": 115.0,
        "stop_price": 90.0,
        "atr": 5.0,
        "state": "state-a",
        "indicators": {"rsi": 25},
        "patterns": {"total_patterns": 1},
        "metadata": {"symbol": "BTCUSDT", "techniques_used": ["rsi_extreme"]},
    })
    db.save_prediction({
        "signal_id": signal_id,
        "symbol": "BTCUSDT",
        "action": "LONG",
        "entry_price": 100.0,
        "target_price": 115.0,
        "stop_price": 90.0,
        "entry_time": (datetime.now() - timedelta(minutes=45)).isoformat(),
        "state": "state-a",
    })

    predictions = db.get_unevaluated_predictions()

    assert len(predictions) == 1
    assert '"rsi": 25' in predictions[0]["signal_indicators"]
    assert "rsi_extreme" in predictions[0]["signal_metadata"]


def test_evaluator_uses_joined_signal_data_and_records_pnl(tmp_path):
    db = Database(str(tmp_path / "scanner.db"))
    db.update_coin_profile("BTCUSDT", {"symbol": "BTCUSDT"})
    signal_id = db.save_signal({
        "symbol": "BTCUSDT",
        "action": "LONG",
        "confidence": 0.8,
        "entry_price": 100.0,
        "target_price": 115.0,
        "stop_price": 90.0,
        "atr": 5.0,
        "state": "state-a",
        "indicators": {"rsi": 25},
        "patterns": {"total_patterns": 1},
        "metadata": {
            "symbol": "BTCUSDT",
            "techniques_used": ["rsi_extreme"],
            "pattern_list": ["hammer"],
        },
    })
    db.save_prediction({
        "signal_id": signal_id,
        "symbol": "BTCUSDT",
        "action": "LONG",
        "entry_price": 100.0,
        "target_price": 115.0,
        "stop_price": 90.0,
        "entry_time": (datetime.now() - timedelta(minutes=45)).isoformat(),
        "state": "state-a",
    })
    agent = FakeAgent()
    evaluator = PredictionEvaluator(db, FakeClient(), agent)

    evaluator.evaluate_predictions()

    assert agent.reward_inputs["metadata"]["techniques_used"] == ["rsi_extreme"]
    assert agent.reward_inputs["indicators"] == {"rsi": 25}
    assert agent.reward_inputs["patterns"] == {"pattern_summary": {"total_patterns": 1}}
    assert agent.updated == ("state-a", "LONG", 12.5)
    stats = evaluator.get_evaluation_stats()
    assert stats["wins"] == 1
    assert stats["avg_pnl"] == 0.15


def test_evaluator_treats_null_technique_boost_as_neutral(tmp_path):
    db = Database(str(tmp_path / "scanner.db"))
    db.update_coin_profile("BTCUSDT", {"symbol": "BTCUSDT"})
    conn = db._get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO technique_stats (technique_name, uses, confidence_boost) VALUES (?, ?, ?)",
        ("rsi_extreme", 1, None),
    )
    conn.commit()
    conn.close()
    signal_id = db.save_signal({
        "symbol": "BTCUSDT",
        "action": "LONG",
        "confidence": 0.8,
        "entry_price": 100.0,
        "target_price": 115.0,
        "stop_price": 90.0,
        "atr": 5.0,
        "state": "state-a",
        "indicators": {"rsi": 25},
        "patterns": {"total_patterns": 1},
        "metadata": {
            "symbol": "BTCUSDT",
            "techniques_used": ["rsi_extreme"],
        },
    })
    db.save_prediction({
        "signal_id": signal_id,
        "symbol": "BTCUSDT",
        "action": "LONG",
        "entry_price": 100.0,
        "target_price": 115.0,
        "stop_price": 90.0,
        "entry_time": (datetime.now() - timedelta(minutes=45)).isoformat(),
        "state": "state-a",
    })
    evaluator = PredictionEvaluator(db, FakeClient(), FakeAgent())

    evaluator.evaluate_predictions()

    stats = evaluator.get_evaluation_stats()
    assert stats["wins"] == 1
