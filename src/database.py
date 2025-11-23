"""
SQLite database management for market scanner
Handles Q-tables, signals, predictions, patterns, and evaluation data
"""
import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from threading import Lock
import config


class Database:
    """Thread-safe SQLite database manager"""

    def __init__(self, db_path: str = config.DB_PATH):
        self.db_path = db_path
        self.lock = Lock()
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._initialize_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a new database connection"""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_schema(self):
        """Create all required tables"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            # Q-table storage
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS q_table (
                    state TEXT PRIMARY KEY,
                    q_values TEXT NOT NULL,
                    visit_count INTEGER DEFAULT 0,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Pattern statistics
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS pattern_stats (
                    pattern_name TEXT PRIMARY KEY,
                    occurrences INTEGER DEFAULT 0,
                    wins INTEGER DEFAULT 0,
                    losses INTEGER DEFAULT 0,
                    win_rate REAL DEFAULT 0.0,
                    avg_reward REAL DEFAULT 0.0,
                    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Per-coin profiles
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS coin_profiles (
                    symbol TEXT PRIMARY KEY,
                    total_signals INTEGER DEFAULT 0,
                    wins INTEGER DEFAULT 0,
                    losses INTEGER DEFAULT 0,
                    win_rate REAL DEFAULT 0.0,
                    avg_confidence REAL DEFAULT 0.0,
                    avg_volume REAL DEFAULT 0.0,
                    volatility_avg REAL DEFAULT 0.0,
                    last_signal TIMESTAMP,
                    metadata TEXT
                )
            """)

            # Signal storage
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    target_price REAL,
                    stop_price REAL,
                    atr REAL,
                    state TEXT,
                    indicators TEXT,
                    patterns TEXT,
                    metadata TEXT
                )
            """)

            # Prediction evaluation
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id INTEGER,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    target_price REAL,
                    stop_price REAL,
                    entry_time TIMESTAMP NOT NULL,
                    eval_time TIMESTAMP,
                    actual_price REAL,
                    realized_pnl REAL,
                    outcome TEXT,
                    reward REAL,
                    state TEXT,
                    FOREIGN KEY (signal_id) REFERENCES signals(id)
                )
            """)

            # Episode logs
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    epsilon REAL,
                    total_signals INTEGER,
                    avg_confidence REAL,
                    q_table_size INTEGER,
                    metadata TEXT
                )
            """)

            # Market scan summaries
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS scan_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    symbols_scanned INTEGER,
                    signals_generated INTEGER,
                    avg_confidence REAL,
                    patterns_found INTEGER,
                    divergences_found INTEGER,
                    duration_seconds REAL,
                    metadata TEXT
                )
            """)

            # Technique performance
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS technique_stats (
                    technique_name TEXT PRIMARY KEY,
                    uses INTEGER DEFAULT 0,
                    wins INTEGER DEFAULT 0,
                    losses INTEGER DEFAULT 0,
                    win_rate REAL DEFAULT 0.0,
                    avg_reward REAL DEFAULT 0.0,
                    confidence_boost REAL DEFAULT 1.0,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()
            conn.close()

    def save_q_table(self, q_table: Dict[str, Dict[str, float]]):
        """Save Q-table to database"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            for state, q_values in q_table.items():
                cursor.execute("""
                    INSERT OR REPLACE INTO q_table (state, q_values, last_updated)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                """, (state, json.dumps(q_values)))

            conn.commit()
            conn.close()

    def load_q_table(self) -> Dict[str, Dict[str, float]]:
        """Load Q-table from database"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT state, q_values FROM q_table")
            q_table = {}

            for row in cursor.fetchall():
                q_table[row['state']] = json.loads(row['q_values'])

            conn.close()
            return q_table

    def save_signal(self, signal: Dict[str, Any]) -> int:
        """Save a trading signal and return its ID"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO signals (
                    symbol, action, confidence, entry_price, target_price,
                    stop_price, atr, state, indicators, patterns, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                signal['symbol'],
                signal['action'],
                signal['confidence'],
                signal['entry_price'],
                signal.get('target_price'),
                signal.get('stop_price'),
                signal.get('atr'),
                signal.get('state'),
                json.dumps(signal.get('indicators', {})),
                json.dumps(signal.get('patterns', [])),
                json.dumps(signal.get('metadata', {}))
            ))

            signal_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return signal_id

    def save_prediction(self, prediction: Dict[str, Any]):
        """Save a prediction for later evaluation"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO predictions (
                    signal_id, symbol, action, entry_price, target_price,
                    stop_price, entry_time, state
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                prediction.get('signal_id'),
                prediction['symbol'],
                prediction['action'],
                prediction['entry_price'],
                prediction.get('target_price'),
                prediction.get('stop_price'),
                prediction['entry_time'],
                prediction.get('state')
            ))

            conn.commit()
            conn.close()

    def get_unevaluated_predictions(self, hours_old: int = 24) -> List[Dict]:
        """Get predictions that haven't been evaluated yet"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                SELECT * FROM predictions
                WHERE eval_time IS NULL
                AND datetime(entry_time) <= datetime('now', '-' || ? || ' minutes')
            """, (config.MIN_HOLDING_MINUTES,))

            predictions = [dict(row) for row in cursor.fetchall()]
            conn.close()
            return predictions

    def update_prediction_outcome(self, pred_id: int, actual_price: float,
                                   outcome: str, reward: float):
        """Update prediction with evaluation results"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                UPDATE predictions
                SET eval_time = CURRENT_TIMESTAMP,
                    actual_price = ?,
                    outcome = ?,
                    reward = ?
                WHERE id = ?
            """, (actual_price, outcome, reward, pred_id))

            conn.commit()
            conn.close()

    def update_coin_profile(self, symbol: str, signal_data: Dict[str, Any]):
        """Update or create coin profile"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO coin_profiles (symbol, total_signals, metadata, last_signal)
                VALUES (?, 1, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(symbol) DO UPDATE SET
                    total_signals = total_signals + 1,
                    last_signal = CURRENT_TIMESTAMP,
                    metadata = ?
            """, (symbol, json.dumps(signal_data), json.dumps(signal_data)))

            conn.commit()
            conn.close()

    def get_coin_profile(self, symbol: str) -> Optional[Dict]:
        """Get coin profile data"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM coin_profiles WHERE symbol = ?", (symbol,))
            row = cursor.fetchone()
            conn.close()

            return dict(row) if row else None

    def update_pattern_stats(self, pattern_name: str, won: bool = None):
        """Update pattern statistics"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            if won is None:
                # Just increment occurrence
                cursor.execute("""
                    INSERT INTO pattern_stats (pattern_name, occurrences, last_seen)
                    VALUES (?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(pattern_name) DO UPDATE SET
                        occurrences = occurrences + 1,
                        last_seen = CURRENT_TIMESTAMP
                """, (pattern_name,))
            else:
                # Update win/loss - use conditional logic to avoid SQL injection
                if won:
                    cursor.execute("""
                        UPDATE pattern_stats
                        SET wins = wins + 1,
                            win_rate = CAST(wins AS REAL) / NULLIF(wins + losses, 0)
                        WHERE pattern_name = ?
                    """, (pattern_name,))
                else:
                    cursor.execute("""
                        UPDATE pattern_stats
                        SET losses = losses + 1,
                            win_rate = CAST(wins AS REAL) / NULLIF(wins + losses, 0)
                        WHERE pattern_name = ?
                    """, (pattern_name,))

            conn.commit()
            conn.close()

    def update_technique_stats(self, technique: str, won: bool = None, reward: float = 0.0):
        """Update technique performance statistics"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            if won is None:
                cursor.execute("""
                    INSERT INTO technique_stats (technique_name, uses)
                    VALUES (?, 1)
                    ON CONFLICT(technique_name) DO UPDATE SET
                        uses = uses + 1
                """, (technique,))
            else:
                # Update win/loss - use conditional logic to avoid SQL injection
                if won:
                    cursor.execute("""
                        INSERT INTO technique_stats (technique_name, uses, wins, avg_reward)
                        VALUES (?, 1, 1, ?)
                        ON CONFLICT(technique_name) DO UPDATE SET
                            uses = uses + 1,
                            wins = wins + 1,
                            avg_reward = (avg_reward * (uses - 1) + ?) / uses,
                            win_rate = CAST(wins AS REAL) / NULLIF(wins + losses, 0),
                            confidence_boost = 1.0 + (win_rate - 0.5) * 0.5,
                            last_updated = CURRENT_TIMESTAMP
                    """, (technique, reward, reward))
                else:
                    cursor.execute("""
                        INSERT INTO technique_stats (technique_name, uses, losses, avg_reward)
                        VALUES (?, 1, 1, ?)
                        ON CONFLICT(technique_name) DO UPDATE SET
                            uses = uses + 1,
                            losses = losses + 1,
                            avg_reward = (avg_reward * (uses - 1) + ?) / uses,
                            win_rate = CAST(wins AS REAL) / NULLIF(wins + losses, 0),
                            confidence_boost = 1.0 + (win_rate - 0.5) * 0.5,
                            last_updated = CURRENT_TIMESTAMP
                    """, (technique, reward, reward))

            conn.commit()
            conn.close()

    def get_technique_boost(self, technique: str) -> float:
        """Get confidence boost multiplier for a technique"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                SELECT confidence_boost FROM technique_stats WHERE technique_name = ?
            """, (technique,))

            row = cursor.fetchone()
            conn.close()

            return row['confidence_boost'] if row else 1.0

    def save_scan_summary(self, summary: Dict[str, Any]):
        """Save market scan summary"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO scan_summaries (
                    symbols_scanned, signals_generated, avg_confidence,
                    patterns_found, divergences_found, duration_seconds, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                summary['symbols_scanned'],
                summary['signals_generated'],
                summary.get('avg_confidence', 0.0),
                summary.get('patterns_found', 0),
                summary.get('divergences_found', 0),
                summary['duration_seconds'],
                json.dumps(summary.get('metadata', {}))
            ))

            conn.commit()
            conn.close()

    def save_episode(self, episode_data: Dict[str, Any]):
        """Save Q-learning episode data"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO episodes (epsilon, total_signals, avg_confidence, q_table_size, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (
                episode_data['epsilon'],
                episode_data['total_signals'],
                episode_data['avg_confidence'],
                episode_data['q_table_size'],
                json.dumps(episode_data.get('metadata', {}))
            ))

            conn.commit()
            conn.close()

    def reset_all_data(self):
        """Delete database and WAL files"""
        with self.lock:
            if os.path.exists(self.db_path):
                os.remove(self.db_path)

            wal_path = f"{self.db_path}-wal"
            if os.path.exists(wal_path):
                os.remove(wal_path)

            shm_path = f"{self.db_path}-shm"
            if os.path.exists(shm_path):
                os.remove(shm_path)

            # Reinitialize
            self._initialize_schema()

    def get_recent_signals(self, limit: int = 100) -> List[Dict]:
        """Get recent signals"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                SELECT * FROM signals
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))

            signals = [dict(row) for row in cursor.fetchall()]
            conn.close()
            return signals

    def get_statistics(self) -> Dict[str, Any]:
        """Get overall database statistics"""
        with self.lock:
            conn = self._get_connection()
            cursor = conn.cursor()

            stats = {}

            cursor.execute("SELECT COUNT(*) as count FROM signals")
            stats['total_signals'] = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM q_table")
            stats['q_table_size'] = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE eval_time IS NOT NULL")
            stats['evaluated_predictions'] = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM coin_profiles")
            stats['tracked_coins'] = cursor.fetchone()['count']

            conn.close()
            return stats
