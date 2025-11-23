"""
Prediction evaluation and reward calculation engine
Evaluates historical predictions and updates Q-table
"""
import time
import json
from datetime import datetime, timedelta
from typing import Dict, List
from threading import Thread, Lock
import config


class PredictionEvaluator:
    """Evaluates predictions and updates Q-learning rewards"""

    def __init__(self, database, binance_client, qlearning_agent):
        self.db = database
        self.client = binance_client
        self.agent = qlearning_agent
        self.running = False
        self.lock = Lock()
        self.evaluation_thread = None

    def start_background_evaluation(self):
        """Start background thread for continuous evaluation"""
        if self.running:
            return

        self.running = True
        self.evaluation_thread = Thread(target=self._evaluation_loop, daemon=True)
        self.evaluation_thread.start()

    def stop_background_evaluation(self):
        """Stop background evaluation thread"""
        self.running = False
        if self.evaluation_thread:
            self.evaluation_thread.join(timeout=5)

    def _evaluation_loop(self):
        """Continuous evaluation loop"""
        while self.running:
            try:
                self.evaluate_predictions()

                # Sleep with periodic checks for graceful shutdown
                sleep_interval = 300  # 5 minutes
                sleep_count = 0
                while self.running and sleep_count < sleep_interval:
                    time.sleep(1)
                    sleep_count += 1

            except Exception as e:
                print(f"Evaluation error: {e}")
                # Sleep with periodic checks for graceful shutdown
                sleep_count = 0
                while self.running and sleep_count < 60:
                    time.sleep(1)
                    sleep_count += 1

    def evaluate_predictions(self):
        """Evaluate all unevaluated predictions"""
        with self.lock:
            predictions = self.db.get_unevaluated_predictions(
                hours_old=config.EVALUATION_WINDOW_HOURS
            )

            if not predictions:
                return

            evaluated_count = 0

            for pred in predictions:
                try:
                    outcome = self._evaluate_prediction(pred)
                    if outcome:
                        evaluated_count += 1
                except Exception as e:
                    print(f"Error evaluating prediction {pred['id']}: {e}")

            if evaluated_count > 0:
                # Save updated Q-table
                self.agent.save_q_table()
                print(f"Evaluated {evaluated_count} predictions")

    def _evaluate_prediction(self, prediction: Dict) -> bool:
        """
        Evaluate a single prediction
        Returns True if successfully evaluated
        """
        symbol = prediction['symbol']
        action = prediction['action']
        entry_price = prediction['entry_price']
        target_price = prediction.get('target_price')
        stop_price = prediction.get('stop_price')
        entry_time = prediction['entry_time']
        state = prediction.get('state')

        # Get current price
        try:
            current_price = self.client.get_current_price(symbol)
        except Exception as e:
            print(f"Failed to get price for {symbol}: {e}")
            return False

        # Determine outcome
        outcome, realized_pnl = self._determine_outcome(
            action, entry_price, current_price, target_price, stop_price
        )

        # Calculate reward
        # Parse metadata from prediction if available
        metadata = {'symbol': symbol}
        if 'metadata' in prediction and prediction['metadata']:
            try:
                metadata = json.loads(prediction['metadata'])
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        # Get indicators and patterns from signal data if available
        indicators_data = {}
        patterns_data = {}

        if 'indicators' in prediction and prediction['indicators']:
            try:
                indicators_data = json.loads(prediction['indicators'])
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        if 'patterns' in prediction and prediction['patterns']:
            try:
                patterns_data = {'pattern_summary': json.loads(prediction['patterns'])}
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        reward = self.agent.calculate_reward(
            action, outcome, realized_pnl,
            indicators_data, patterns_data, metadata
        )

        # Update Q-value
        if state:
            self.agent.update_q_value(state, action, reward)

        # Update database
        self.db.update_prediction_outcome(
            prediction['id'], current_price, outcome, reward
        )

        # Update technique statistics
        techniques_used = metadata.get('techniques_used', [])
        won = (outcome == 'WIN')

        for technique in techniques_used:
            self.db.update_technique_stats(technique, won=won, reward=reward)

        # Update pattern statistics
        pattern_list = metadata.get('pattern_list', [])
        for pattern_name in pattern_list:
            self.db.update_pattern_stats(pattern_name, won=won)

        # Update coin profile statistics
        self._update_coin_stats(symbol, won)

        return True

    def _determine_outcome(self, action: str, entry_price: float,
                          current_price: float, target_price: float,
                          stop_price: float) -> tuple:
        """
        Determine if prediction was WIN, LOSS, or NEUTRAL
        Returns (outcome, realized_pnl_percentage)
        """
        if action == 'LONG':
            pnl = (current_price - entry_price) / entry_price

            # Check if target hit
            if target_price and current_price >= target_price:
                return ('WIN', pnl)

            # Check if stop hit
            if stop_price and current_price <= stop_price:
                return ('LOSS', pnl)

            # Neither target nor stop hit yet
            if pnl > 0.01:  # At least 1% profit
                return ('WIN', pnl)
            elif pnl < -0.01:  # More than 1% loss
                return ('LOSS', pnl)
            else:
                return ('NEUTRAL', pnl)

        elif action == 'SHORT':
            pnl = (entry_price - current_price) / entry_price

            # Check if target hit
            if target_price and current_price <= target_price:
                return ('WIN', pnl)

            # Check if stop hit
            if stop_price and current_price >= stop_price:
                return ('LOSS', pnl)

            # Neither target nor stop hit yet
            if pnl > 0.01:  # At least 1% profit
                return ('WIN', pnl)
            elif pnl < -0.01:  # More than 1% loss
                return ('LOSS', pnl)
            else:
                return ('NEUTRAL', pnl)

        else:  # WAIT
            return ('NEUTRAL', 0.0)

    def _update_coin_stats(self, symbol: str, won: bool):
        """Update coin profile with win/loss"""
        profile = self.db.get_coin_profile(symbol)

        if not profile:
            return

        # Update wins/losses
        if won:
            wins = profile.get('wins', 0) + 1
            losses = profile.get('losses', 0)
        else:
            wins = profile.get('wins', 0)
            losses = profile.get('losses', 0) + 1

        total = wins + losses
        win_rate = wins / total if total > 0 else 0.0

        # Update in database with proper error handling
        conn = self.db._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE coin_profiles
                SET wins = ?, losses = ?, win_rate = ?
                WHERE symbol = ?
            """, (wins, losses, win_rate, symbol))
            conn.commit()
        finally:
            conn.close()

    def get_evaluation_stats(self) -> Dict:
        """Get evaluation statistics"""
        conn = self.db._get_connection()
        try:
            cursor = conn.cursor()

            # Total evaluations
            cursor.execute("""
                SELECT COUNT(*) as count FROM predictions WHERE eval_time IS NOT NULL
            """)
            total_evaluated = cursor.fetchone()['count']

            # Win rate
            cursor.execute("""
                SELECT
                    SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN outcome = 'LOSS' THEN 1 ELSE 0 END) as losses,
                    AVG(realized_pnl) as avg_pnl
                FROM predictions
                WHERE eval_time IS NOT NULL
            """)
            row = cursor.fetchone()
            wins = row['wins'] or 0
            losses = row['losses'] or 0
            avg_pnl = row['avg_pnl'] or 0.0

            total = wins + losses
            win_rate = wins / total if total > 0 else 0.0

            # Pending evaluations
            cursor.execute("""
                SELECT COUNT(*) as count FROM predictions WHERE eval_time IS NULL
            """)
            pending = cursor.fetchone()['count']

            return {
                'total_evaluated': total_evaluated,
                'pending_evaluations': pending,
                'wins': wins,
                'losses': losses,
                'win_rate': win_rate,
                'avg_pnl': avg_pnl
            }
        finally:
            conn.close()

    def backfill_evaluations(self):
        """
        Backfill evaluation of old predictions on startup
        Useful for catching up after downtime
        """
        print("Backfilling prediction evaluations...")

        # Get all unevaluated predictions (no time limit)
        with self.lock:
            conn = self.db._get_connection()
            try:
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT * FROM predictions
                    WHERE eval_time IS NULL
                    AND datetime(entry_time) <= datetime('now', '-' || ? || ' minutes')
                """, (config.MIN_HOLDING_MINUTES,))

                predictions = [dict(row) for row in cursor.fetchall()]
            finally:
                conn.close()

            if not predictions:
                print("No predictions to backfill")
                return

            print(f"Backfilling {len(predictions)} predictions...")

            evaluated = 0
            for pred in predictions:
                try:
                    if self._evaluate_prediction(pred):
                        evaluated += 1

                    # Rate limit to avoid API throttling
                    if evaluated % 10 == 0:
                        time.sleep(1)

                except Exception as e:
                    print(f"Error backfilling prediction {pred['id']}: {e}")

            # Save Q-table after backfill
            if evaluated > 0:
                self.agent.save_q_table()
                print(f"Backfilled {evaluated} predictions")
