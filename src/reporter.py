"""
Reporting and visualization system
Human-readable reports for market scans
"""
from typing import Dict, List
from datetime import datetime
import config


class Reporter:
    """Generate human-readable reports"""

    def __init__(self, database):
        self.db = database

    def print_scan_report(self, scan_summary: Dict, scanner):
        """Print comprehensive scan report"""
        print("\n" + "="*80)
        print(" "*25 + "MARKET SCAN REPORT")
        print("="*80)

        # Summary stats
        print(f"\n📊 SCAN SUMMARY")
        print(f"   Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   Symbols Scanned: {scan_summary['symbols_scanned']}")
        print(f"   Signals Generated: {scan_summary['signals_generated']}")
        print(f"   Average Confidence: {scan_summary['avg_confidence']*100:.1f}%")
        print(f"   Patterns Found: {scan_summary['patterns_found']}")
        print(f"   Divergences Found: {scan_summary['divergences_found']}")
        print(f"   Duration: {scan_summary['duration_seconds']:.1f}s")

        # Top signals
        top_signals = scanner.get_top_signals(scan_summary, limit=config.TOP_SIGNALS_COUNT)

        if top_signals:
            print(f"\n🎯 TOP {len(top_signals)} SIGNALS (by confidence)")
            print("-"*80)

            for i, signal in enumerate(top_signals, 1):
                confidence_pct = int(signal['confidence'] * 100)
                display_confidence = 5 + (confidence_pct * 0.9)

                action_emoji = "📈" if signal['action'] == 'LONG' else "📉"

                print(f"\n{i}. {action_emoji} {signal['symbol']} - {signal['action']}")
                print(f"   Confidence: {display_confidence:.1f}% | Entry: ${signal['entry_price']:.4f}")
                print(f"   Target: ${signal['target_price']:.4f} | Stop: ${signal['stop_price']:.4f}")

                # Key indicators
                ind = signal['indicators']
                print(f"   RSI: {ind['rsi']:.1f} | Stoch: {ind['stoch_k']:.1f} | " +
                      f"KDJ-J: {ind['kdj_j']:.1f} | ADX: {ind['adx']:.1f}")

                # Patterns
                patterns = signal['metadata'].get('pattern_list', [])
                if patterns:
                    print(f"   Patterns: {', '.join(patterns[:3])}" +
                          (f" +{len(patterns)-3} more" if len(patterns) > 3 else ""))

                # Divergences
                divs = ind.get('divergences', [])
                if divs:
                    print(f"   ⚠️  Divergences: {', '.join(divs)}")

        # Extreme RSI
        extreme_rsi = scanner.get_extreme_rsi_symbols(scan_summary)

        if extreme_rsi:
            print(f"\n⚡ EXTREME RSI LEVELS ({len(extreme_rsi)} symbols)")
            print("-"*80)

            # Sort by RSI (oversold first, then overbought)
            oversold = [s for s in extreme_rsi if s['rsi'] < config.EXTREME_RSI_LOWER]
            overbought = [s for s in extreme_rsi if s['rsi'] > config.EXTREME_RSI_UPPER]

            if oversold:
                print(f"\n  🔽 OVERSOLD (RSI < {config.EXTREME_RSI_LOWER}):")
                for item in sorted(oversold, key=lambda x: x['rsi'])[:10]:
                    print(f"     {item['symbol']:<12} RSI: {item['rsi']:.1f}")

            if overbought:
                print(f"\n  🔼 OVERBOUGHT (RSI > {config.EXTREME_RSI_UPPER}):")
                for item in sorted(overbought, key=lambda x: x['rsi'], reverse=True)[:10]:
                    print(f"     {item['symbol']:<12} RSI: {item['rsi']:.1f}")

        # Divergences summary
        divergence_symbols = scanner.get_divergence_symbols(scan_summary)

        if divergence_symbols:
            print(f"\n🔄 DIVERGENCES DETECTED ({len(divergence_symbols)} symbols)")
            print("-"*80)
            print(f"   {', '.join(divergence_symbols[:15])}")
            if len(divergence_symbols) > 15:
                print(f"   +{len(divergence_symbols)-15} more...")

        # Q-Learning stats
        print(f"\n🧠 Q-LEARNING STATISTICS")
        print("-"*80)
        q_stats = self.db.get_statistics()
        print(f"   Q-Table Size: {q_stats['q_table_size']:,} states")
        print(f"   Total Signals: {q_stats['total_signals']:,}")
        print(f"   Evaluated Predictions: {q_stats['evaluated_predictions']:,}")
        print(f"   Tracked Coins: {q_stats['tracked_coins']}")

        print("\n" + "="*80 + "\n")

    def print_evaluation_report(self, evaluator):
        """Print evaluation statistics report"""
        stats = evaluator.get_evaluation_stats()

        print("\n" + "="*80)
        print(" "*25 + "EVALUATION REPORT")
        print("="*80)

        print(f"\n📈 PREDICTION PERFORMANCE")
        print("-"*80)
        print(f"   Total Evaluated: {stats['total_evaluated']}")
        print(f"   Pending Evaluations: {stats['pending_evaluations']}")
        print(f"   Wins: {stats['wins']}")
        print(f"   Losses: {stats['losses']}")
        print(f"   Win Rate: {stats['win_rate']*100:.1f}%")
        print(f"   Average P/L: {stats['avg_pnl']*100:.2f}%")

        print("\n" + "="*80 + "\n")

    def print_technique_performance(self):
        """Print technique performance statistics"""
        conn = self.db._get_connection()
        try:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT technique_name, uses, wins, losses, win_rate, confidence_boost
                FROM technique_stats
                WHERE uses > 5
                ORDER BY win_rate DESC
                LIMIT 20
            """)

            techniques = cursor.fetchall()
        finally:
            conn.close()

        if not techniques:
            return

        print("\n" + "="*80)
        print(" "*25 + "TECHNIQUE PERFORMANCE")
        print("="*80)
        print(f"\n{'Technique':<25} {'Uses':<8} {'Wins':<6} {'Losses':<8} {'Win%':<8} Boost")
        print("-"*80)

        for tech in techniques:
            print(f"{tech['technique_name']:<25} "
                  f"{tech['uses']:<8} "
                  f"{tech['wins']:<6} "
                  f"{tech['losses']:<8} "
                  f"{tech['win_rate']*100:<7.1f}% "
                  f"{tech['confidence_boost']:.2f}x")

        print("\n" + "="*80 + "\n")

    def print_coin_performance(self, limit: int = 20):
        """Print top/bottom performing coins"""
        conn = self.db._get_connection()
        try:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT symbol, total_signals, wins, losses, win_rate
                FROM coin_profiles
                WHERE total_signals >= 3
                ORDER BY win_rate DESC
                LIMIT ?
            """, (limit,))

            top_coins = cursor.fetchall()

            cursor.execute("""
                SELECT symbol, total_signals, wins, losses, win_rate
                FROM coin_profiles
                WHERE total_signals >= 3
                ORDER BY win_rate ASC
                LIMIT ?
            """, (limit // 2,))

            bottom_coins = cursor.fetchall()
        finally:
            conn.close()

        if not top_coins and not bottom_coins:
            return

        print("\n" + "="*80)
        print(" "*25 + "COIN PERFORMANCE")
        print("="*80)

        if top_coins:
            print(f"\n🏆 TOP PERFORMING COINS")
            print("-"*80)
            print(f"{'Symbol':<12} {'Signals':<10} {'Wins':<6} {'Losses':<8} Win%")
            print("-"*80)

            for coin in top_coins[:10]:
                print(f"{coin['symbol']:<12} "
                      f"{coin['total_signals']:<10} "
                      f"{coin['wins']:<6} "
                      f"{coin['losses']:<8} "
                      f"{coin['win_rate']*100:.1f}%")

        if bottom_coins:
            print(f"\n⚠️  BOTTOM PERFORMING COINS")
            print("-"*80)
            print(f"{'Symbol':<12} {'Signals':<10} {'Wins':<6} {'Losses':<8} Win%")
            print("-"*80)

            for coin in bottom_coins[:10]:
                print(f"{coin['symbol']:<12} "
                      f"{coin['total_signals']:<10} "
                      f"{coin['wins']:<6} "
                      f"{coin['losses']:<8} "
                      f"{coin['win_rate']*100:.1f}%")

        print("\n" + "="*80 + "\n")

    def print_pattern_performance(self):
        """Print pattern performance statistics"""
        conn = self.db._get_connection()
        try:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT pattern_name, occurrences, wins, losses, win_rate
                FROM pattern_stats
                WHERE occurrences >= 3
                ORDER BY win_rate DESC
                LIMIT 20
            """)

            patterns = cursor.fetchall()
        finally:
            conn.close()

        if not patterns:
            return

        print("\n" + "="*80)
        print(" "*25 + "PATTERN PERFORMANCE")
        print("="*80)
        print(f"\n{'Pattern':<30} {'Occurs':<8} {'Wins':<6} {'Losses':<8} Win%")
        print("-"*80)

        for pattern in patterns:
            print(f"{pattern['pattern_name']:<30} "
                  f"{pattern['occurrences']:<8} "
                  f"{pattern['wins']:<6} "
                  f"{pattern['losses']:<8} "
                  f"{pattern['win_rate']*100:.1f}%")

        print("\n" + "="*80 + "\n")

    def print_banner(self):
        """Print application banner"""
        banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║            🚀 BINANCE Q-LEARNING MARKET SCANNER v1.0                        ║
║                                                                              ║
║  Production-grade cryptocurrency market analysis with reinforcement learning ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

📊 CAPABILITIES:
   • Multi-threaded market scanning (20 workers)
   • 50+ Technical indicators (RSI, MACD, Bollinger, KDJ, Ichimoku, etc.)
   • Pattern recognition (candlesticks, chart patterns, Elliott waves)
   • Divergence detection (bullish/bearish)
   • Q-Learning agent for signal generation
   • Automated prediction evaluation & reinforcement
   • ATR-based targets and stops
   • Confidence scoring with technique weighting
   • SQLite persistence for all data

⚙️  CONFIGURATION:
   • Scan Interval: {} minutes
   • Workers: {}
   • Min Volume: ${:,}
   • Timeframe: {}
   • Klines: {}

🎯 READY TO SCAN!
""".format(
            config.SCAN_INTERVAL_MINUTES,
            config.NUM_WORKERS,
            config.MIN_QUOTE_VOLUME,
            config.TIMEFRAME,
            config.KLINE_LIMIT
        )

        print(banner)
