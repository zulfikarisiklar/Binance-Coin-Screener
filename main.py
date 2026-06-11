#!/usr/bin/env python3
"""
Binance Q-Learning Market Scanner
Main entry point
"""
import sys
import argparse
import signal
import time
from datetime import datetime

import config
from src.database import Database
from src.binance_client import BinanceClient
from src.qlearning import QLearningAgent
from src.signals import SignalGenerator
from src.evaluator import PredictionEvaluator
from src.scanner import MarketScanner
from src.reporter import Reporter


def positive_int(value: str) -> int:
    """Argparse type for strictly positive integers."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def non_negative_int(value: str) -> int:
    """Argparse type for zero or positive integers."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return parsed


class MarketScannerApp:
    """Main application"""

    def __init__(self, args):
        self.args = args
        self.running = True

        # Initialize components
        print("Initializing components...")

        self.db = Database()
        self.client = BinanceClient()
        self.agent = QLearningAgent(self.db)
        self.signal_gen = SignalGenerator(self.agent, self.db)
        self.evaluator = PredictionEvaluator(self.db, self.client, self.agent)
        self.scanner = MarketScanner(self.client, self.signal_gen, self.db)
        self.reporter = Reporter(self.db)

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        print("\n\nReceived shutdown signal. Cleaning up...")
        self.running = False
        self.shutdown()
        sys.exit(0)

    def run(self):
        """Main application loop"""
        # Print banner
        self.reporter.print_banner()

        # Test connectivity
        print("Testing Binance API connectivity...")
        if not self.client.ping():
            print("❌ Failed to connect to Binance API")
            if self.client.last_error:
                print(f"Reason: {self.client.last_error}")
            return

        print("✅ Connected to Binance Futures API\n")

        # Backfill evaluations if not skipped
        if not self.args.skip_evaluation:
            self.evaluator.backfill_evaluations()

        # Start background evaluation
        self.evaluator.start_background_evaluation()
        print("✅ Background prediction evaluator started\n")

        # Run based on mode
        if self.args.single_scan:
            # Run single scan
            summary = self.scanner.scan_market()
            self.reporter.print_scan_report(summary, self.scanner)

            # Print performance reports
            self.reporter.print_evaluation_report(self.evaluator)
            self.reporter.print_technique_performance()
            self.reporter.print_coin_performance()
            self.reporter.print_pattern_performance()

        else:
            # Continuous scanning
            try:
                self.scanner.continuous_scan(
                    interval_minutes=config.SCAN_INTERVAL_MINUTES,
                    reporter=self.reporter,
                    warmup_interval=self.args.warmup_interval,
                    warmup_scans=self.args.warmup_scans
                )
            except KeyboardInterrupt:
                print("\nStopping...")

        self.shutdown()

    def shutdown(self):
        """Graceful shutdown"""
        print("Shutting down gracefully...")

        # Stop scanner
        self.scanner.stop_scanning()

        # Stop evaluator
        self.evaluator.stop_background_evaluation()

        # Save Q-table
        print("Saving Q-table...")
        self.agent.save_q_table()

        # Print final stats
        print("\n" + "="*80)
        print("FINAL STATISTICS")
        print("="*80)

        q_stats = self.agent.get_statistics()
        print(f"\nQ-Learning:")
        print(f"  Q-Table Size: {q_stats['q_table_size']:,} states")
        print(f"  Epsilon: {q_stats['epsilon']:.4f}")
        print(f"  Avg Q-Value: {q_stats['avg_q_value']:.2f}")

        db_stats = self.db.get_statistics()
        print(f"\nDatabase:")
        print(f"  Total Signals: {db_stats['total_signals']:,}")
        print(f"  Evaluated Predictions: {db_stats['evaluated_predictions']:,}")
        print(f"  Tracked Coins: {db_stats['tracked_coins']}")

        eval_stats = self.evaluator.get_evaluation_stats()
        if eval_stats['total_evaluated'] > 0:
            print(f"\nPerformance:")
            print(f"  Win Rate: {eval_stats['win_rate']*100:.1f}%")
            print(f"  Average P/L: {eval_stats['avg_pnl']*100:.2f}%")

        print("\n" + "="*80)
        print("✅ Shutdown complete")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Binance Q-Learning Market Scanner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run continuous scanning (every 15 minutes)
  python main.py

  # Run single scan and exit
  python main.py --single-scan

  # Reset all data and start fresh
  python main.py --reset-data

  # Skip evaluation backfill on startup
  python main.py --skip-evaluation

  # Custom scan interval (30 minutes)
  python main.py --interval 30

  # Evaluate with quick scans before reverting to default
  python main.py --warmup-interval 5 --warmup-scans 3

  # Show a plain-language best signal and performance summary
  python main.py --summary
        """
    )

    parser.add_argument(
        '--reset-data',
        action='store_true',
        help='Purge SQLite database and WAL files, start fresh'
    )

    parser.add_argument(
        '--skip-evaluation',
        action='store_true',
        help='Skip backfill evaluation on startup'
    )

    parser.add_argument(
        '--single-scan',
        action='store_true',
        help='Run a single market scan and exit'
    )

    parser.add_argument(
        '--interval',
        type=positive_int,
        default=config.SCAN_INTERVAL_MINUTES,
        help=f'Scan interval in minutes (default: {config.SCAN_INTERVAL_MINUTES})'
    )

    parser.add_argument(
        '--warmup-interval',
        type=positive_int,
        help='Optional warmup scan interval in minutes before returning to the main cadence'
    )

    parser.add_argument(
        '--warmup-scans',
        type=non_negative_int,
        default=0,
        help='Number of scans to run at the warmup interval (default: 0)'
    )

    parser.add_argument(
        '--stats',
        action='store_true',
        help='Display statistics and exit'
    )

    parser.add_argument(
        '--summary',
        action='store_true',
        help='Display a plain-language best signal and performance summary, then exit'
    )

    args = parser.parse_args()

    if args.warmup_scans > 0 and args.warmup_interval is None:
        parser.error('--warmup-scans requires --warmup-interval')

    # Handle reset data
    if args.reset_data:
        print("⚠️  WARNING: This will delete all historical data!")
        response = input("Are you sure? (yes/no): ")
        if response.lower() == 'yes':
            db = Database()
            db.reset_all_data()
            print("✅ Database reset complete")
        else:
            print("Cancelled")
        return

    # Override config interval if specified
    if args.interval != config.SCAN_INTERVAL_MINUTES:
        config.SCAN_INTERVAL_MINUTES = args.interval

    # Handle stats display
    if args.stats:
        db = Database()
        reporter = Reporter(db)

        stats = db.get_statistics()
        print("\n" + "="*80)
        print("DATABASE STATISTICS")
        print("="*80)
        print(f"\nTotal Signals: {stats['total_signals']:,}")
        print(f"Q-Table Size: {stats['q_table_size']:,} states")
        print(f"Evaluated Predictions: {stats['evaluated_predictions']:,}")
        print(f"Tracked Coins: {stats['tracked_coins']}")
        print("\n" + "="*80)

        reporter.print_technique_performance()
        reporter.print_coin_performance()
        reporter.print_pattern_performance()
        return

    # Handle plain-language summary
    if args.summary:
        db = Database()
        reporter = Reporter(db)
        reporter.print_plain_summary()
        return

    # Run application
    app = MarketScannerApp(args)

    try:
        app.run()
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        app.shutdown()
        sys.exit(1)


if __name__ == '__main__':
    main()
