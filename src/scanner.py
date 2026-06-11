"""
Multi-threaded market scanner
Scans all USDT pairs and generates signals
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import List, Dict, Optional, TYPE_CHECKING
from threading import Lock
import config

from src.indicators import TechnicalIndicators
from src.patterns import PatternRecognition

if TYPE_CHECKING:
    from src.reporter import Reporter


class MarketScanner:
    """Multi-threaded cryptocurrency market scanner"""

    def __init__(self, binance_client, signal_generator, database):
        self.client = binance_client
        self.signal_gen = signal_generator
        self.db = database
        self.results_lock = Lock()
        self.scan_running = False

    def scan_market(self) -> Dict:
        """
        Scan all USDT pairs and generate signals
        Returns scan summary
        """
        scan_start = time.time()
        print(f"\n{'='*60}")
        print(f"Market Scan Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")

        # Get tradeable symbols
        try:
            symbols = self.client.get_usdt_symbols(min_volume=config.MIN_QUOTE_VOLUME)
            print(f"Found {len(symbols)} USDT pairs with volume ≥ ${config.MIN_QUOTE_VOLUME:,}")
        except Exception as e:
            print(f"Error fetching symbols: {e}")
            return self._empty_summary()

        if not symbols:
            print("No symbols to scan")
            return self._empty_summary()

        # Scan symbols in parallel
        signals = []
        divergences_found = 0
        patterns_found = 0
        extreme_rsi_symbols = []
        errors = 0

        with ThreadPoolExecutor(max_workers=config.NUM_WORKERS) as executor:
            # Submit all analysis tasks
            futures = {
                executor.submit(self._analyze_symbol, symbol): symbol
                for symbol in symbols
            }

            # Collect results as they complete
            completed = 0
            for future in as_completed(futures):
                completed += 1
                symbol = futures[future]

                try:
                    result = future.result()

                    if result:
                        if result.get('signal'):
                            signals.append(result['signal'])

                        divergences_found += len(result.get('divergences', []))
                        patterns_found += result.get('pattern_count', 0)

                        # Track extreme RSI
                        rsi = result.get('rsi')
                        if rsi and (rsi < config.EXTREME_RSI_LOWER or rsi > config.EXTREME_RSI_UPPER):
                            extreme_rsi_symbols.append({
                                'symbol': symbol,
                                'rsi': rsi
                            })

                except Exception as e:
                    print(f"Error analyzing {symbol}: {e}")
                    errors += 1

                # Progress update every 50 symbols
                if completed % 50 == 0:
                    print(f"Progress: {completed}/{len(symbols)} symbols analyzed...")

        scan_duration = time.time() - scan_start

        # Calculate average confidence
        avg_confidence = (sum(s['confidence'] for s in signals) / len(signals)
                         if signals else 0.0)

        # Build summary
        summary = {
            'symbols_scanned': len(symbols),
            'signals_generated': len(signals),
            'avg_confidence': avg_confidence,
            'patterns_found': patterns_found,
            'divergences_found': divergences_found,
            'duration_seconds': scan_duration,
            'errors': errors,
            'extreme_rsi_count': len(extreme_rsi_symbols),
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'signals': signals,
                'extreme_rsi': extreme_rsi_symbols
            }
        }

        # Save summary to database
        self.db.save_scan_summary(summary)

        print(f"\n{'='*60}")
        print(f"Market Scan Completed in {scan_duration:.1f}s")
        print(f"Signals Generated: {len(signals)}")
        print(f"Patterns Found: {patterns_found}")
        print(f"Divergences Found: {divergences_found}")
        print(f"{'='*60}\n")

        return summary

    def _analyze_symbol(self, symbol: str) -> Optional[Dict]:
        """
        Analyze a single symbol
        Returns analysis results dict or None
        """
        try:
            # Fetch klines
            klines = self.client.get_klines(
                symbol,
                interval=config.TIMEFRAME,
                limit=config.KLINE_LIMIT
            )

            if not klines or len(klines) < 50:
                return None

            # Get current price
            current_price = float(klines[-1][4])  # Close price

            # Calculate indicators
            indicators_engine = TechnicalIndicators(klines)
            indicators = indicators_engine.get_current_values()
            market_regime = indicators_engine.get_market_regime()
            indicators['market_regime'] = market_regime

            # Detect patterns
            pattern_engine = PatternRecognition(indicators_engine.df)
            pattern_summary = pattern_engine.get_pattern_summary()
            pattern_list = pattern_summary.get('pattern_list', [])

            patterns = {
                'pattern_summary': pattern_summary,
                'pattern_list': pattern_list
            }

            # Generate signal
            signal = self.signal_gen.generate_signal(
                symbol, indicators, patterns, current_price
            )

            # Save signal to database if generated
            if signal:
                signal_id = self.db.save_signal(signal)

                # Also save as prediction for later evaluation
                self.db.save_prediction({
                    'signal_id': signal_id,
                    'symbol': symbol,
                    'action': signal['action'],
                    'entry_price': signal['entry_price'],
                    'target_price': signal.get('target_price'),
                    'stop_price': signal.get('stop_price'),
                    'entry_time': datetime.now().isoformat(),
                    'state': signal.get('state')
                })

            # Return analysis results
            return {
                'symbol': symbol,
                'signal': signal,
                'rsi': indicators.get('rsi'),
                'divergences': indicators.get('divergences', []),
                'pattern_count': pattern_summary.get('total_patterns', 0),
                'market_regime': market_regime
            }

        except Exception as e:
            # Silently fail individual symbols to not disrupt scan
            return None

    def _empty_summary(self) -> Dict:
        """Return empty scan summary"""
        return {
            'symbols_scanned': 0,
            'signals_generated': 0,
            'avg_confidence': 0.0,
            'patterns_found': 0,
            'divergences_found': 0,
            'duration_seconds': 0.0,
            'errors': 0,
            'metadata': {}
        }

    def continuous_scan(self, interval_minutes: int = config.SCAN_INTERVAL_MINUTES,
                        reporter: Optional['Reporter'] = None,
                        warmup_interval: Optional[int] = None,
                        warmup_scans: int = 0):
        """
        Continuously scan market at specified interval
        Optionally streams each scan summary through Reporter for on-screen visibility
        """
        self.scan_running = True
        print(f"Starting continuous market scanning every {interval_minutes} minutes")

        if warmup_interval and warmup_scans > 0:
            print(f"Warmup phase: {warmup_scans} scan(s) at {warmup_interval}-minute interval")

        print("Press Ctrl+C to stop\n")

        completed_scans = 0

        while self.scan_running:
            try:
                # Run scan
                summary = self.scan_market()
                completed_scans += 1

                if reporter:
                    try:
                        reporter.print_scan_report(summary, self)
                    except Exception as rep_err:
                        print(f"Reporter error: {rep_err}")

                # Decay epsilon after each scan
                self.signal_gen.agent.decay_epsilon()

                # Save Q-table periodically
                self.signal_gen.agent.save_q_table()

                # Save episode data
                q_stats = self.signal_gen.agent.get_statistics()
                self.db.save_episode({
                    'epsilon': q_stats['epsilon'],
                    'total_signals': summary['signals_generated'],
                    'avg_confidence': summary['avg_confidence'],
                    'q_table_size': q_stats['q_table_size'],
                    'metadata': {}
                })

                next_interval = self.get_next_interval(
                    interval_minutes=interval_minutes,
                    completed_scans=completed_scans,
                    warmup_interval=warmup_interval,
                    warmup_scans=warmup_scans
                )

                # Wait for next scan
                if self.scan_running:
                    print(f"Next scan in {next_interval} minutes...")
                    time.sleep(next_interval * 60)

            except KeyboardInterrupt:
                print("\nStopping market scanner...")
                self.scan_running = False
                break
            except Exception as e:
                print(f"Scan error: {e}")
                if self.scan_running:
                    print("Retrying in 1 minute...")
                    time.sleep(60)

    def stop_scanning(self):
        """Stop continuous scanning"""
        self.scan_running = False

    @staticmethod
    def get_next_interval(interval_minutes: int, completed_scans: int,
                          warmup_interval: Optional[int] = None,
                          warmup_scans: int = 0) -> int:
        """Return the delay before the next scan."""
        if warmup_interval and warmup_scans > 0 and completed_scans < warmup_scans:
            return warmup_interval
        return interval_minutes

    def get_top_signals(self, scan_summary: Dict, limit: int = config.TOP_SIGNALS_COUNT) -> List[Dict]:
        """Get top signals from scan summary sorted by confidence"""
        signals = scan_summary.get('metadata', {}).get('signals', [])

        # Sort by confidence descending
        sorted_signals = sorted(signals, key=lambda s: s['confidence'], reverse=True)

        return sorted_signals[:limit]

    def get_extreme_rsi_symbols(self, scan_summary: Dict) -> List[Dict]:
        """Get symbols with extreme RSI values"""
        return scan_summary.get('metadata', {}).get('extreme_rsi', [])

    def get_divergence_symbols(self, scan_summary: Dict) -> List[str]:
        """Get symbols with divergences"""
        signals = scan_summary.get('metadata', {}).get('signals', [])
        divergence_symbols = []

        for signal in signals:
            if signal.get('indicators', {}).get('divergences'):
                divergence_symbols.append(signal['symbol'])

        return divergence_symbols
