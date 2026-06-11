"""
Reporting and visualization system
Human-readable reports for market scans
"""
import json
from typing import Dict, List
from datetime import datetime
import config
from src.indicators import TALIB_AVAILABLE


class Reporter:
    """Generate human-readable reports"""

    def __init__(self, database):
        self.db = database

    @staticmethod
    def _format_number(value, decimals: int = 1, default: str = "n/a") -> str:
        """Format optional numeric values for console reports."""
        if value is None:
            return default
        try:
            return f"{float(value):.{decimals}f}"
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _format_price(value, default: str = "n/a") -> str:
        """Format optional price values for console reports."""
        if value is None:
            return default
        try:
            return f"${float(value):.4f}"
        except (TypeError, ValueError):
            return default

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
                confidence_pct = int(signal.get('confidence', 0.0) * 100)
                display_confidence = 5 + (confidence_pct * 0.9)

                action_emoji = "📈" if signal.get('action') == 'LONG' else "📉"

                print(f"\n{i}. {action_emoji} {signal.get('symbol', 'UNKNOWN')} - {signal.get('action', 'UNKNOWN')}")
                print(
                    f"   Confidence: {display_confidence:.1f}% | "
                    f"Entry: {self._format_price(signal.get('entry_price'))}"
                )
                print(
                    f"   Target: {self._format_price(signal.get('target_price'))} | "
                    f"Stop: {self._format_price(signal.get('stop_price'))}"
                )

                # Key indicators
                ind = signal.get('indicators', {})
                print(
                    f"   RSI: {self._format_number(ind.get('rsi'))} | "
                    f"Stoch: {self._format_number(ind.get('stoch_k'))} | "
                    f"KDJ-J: {self._format_number(ind.get('kdj_j'))} | "
                    f"ADX: {self._format_number(ind.get('adx'))}"
                )

                # Patterns
                patterns = signal.get('metadata', {}).get('pattern_list', [])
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
        cursor = conn.cursor()

        cursor.execute("""
            SELECT technique_name, uses, wins, losses, win_rate, confidence_boost
            FROM technique_stats
            WHERE uses > 5
            ORDER BY win_rate DESC
            LIMIT 20
        """)

        techniques = cursor.fetchall()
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
        cursor = conn.cursor()

        cursor.execute("""
            SELECT pattern_name, occurrences, wins, losses, win_rate
            FROM pattern_stats
            WHERE occurrences >= 3
            ORDER BY win_rate DESC
            LIMIT 20
        """)

        patterns = cursor.fetchall()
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

    def print_plain_summary(self):
        """Print a short, plain-language summary for the latest scan and evaluation history."""
        conn = self.db._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT MAX(timestamp) AS latest_timestamp FROM signals")
        latest_timestamp = cursor.fetchone()["latest_timestamp"]

        latest_signal = None
        if latest_timestamp:
            cursor.execute("""
                SELECT id, timestamp, symbol, action, confidence, entry_price,
                       target_price, stop_price, indicators, patterns, metadata
                FROM signals
                WHERE timestamp = ?
                ORDER BY confidence DESC
                LIMIT 1
            """, (latest_timestamp,))
            row = cursor.fetchone()
            latest_signal = dict(row) if row else None

        cursor.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN outcome = 'LOSS' THEN 1 ELSE 0 END) AS losses,
                SUM(CASE WHEN outcome = 'NEUTRAL' THEN 1 ELSE 0 END) AS neutral,
                AVG(realized_pnl) AS avg_pnl
            FROM predictions
            WHERE eval_time IS NOT NULL
        """)
        evaluation = dict(cursor.fetchone())

        cursor.execute("""
            SELECT symbol,
                   COUNT(*) AS total,
                   SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN outcome = 'LOSS' THEN 1 ELSE 0 END) AS losses,
                   AVG(realized_pnl) AS avg_pnl
            FROM predictions
            WHERE eval_time IS NOT NULL
            GROUP BY symbol
            HAVING total >= 3
            ORDER BY avg_pnl DESC
            LIMIT 5
        """)
        top_symbols = [dict(row) for row in cursor.fetchall()]
        conn.close()

        print("\n" + "="*80)
        print("SADE OZET")
        print("="*80)
        print(f"\nTA-Lib durumu: {'AKTIF' if TALIB_AVAILABLE else 'PASIF / fallback hesaplama'}")
        print(
            "Aktif kalite filtreleri: "
            f"risk/odul >= 1:{config.MIN_RISK_REWARD}, "
            f"en az {config.MIN_SIGNAL_CONFLUENCE} teknik onay, "
            "yon celiskisi kontrolu"
        )
        print(
            "Skor modu: "
            + (
                "klasik oscillator agirliklari acik"
                if config.USE_LEGACY_OSCILLATOR_SCORING
                else "adaptif trend/akis modu; klasik RSI-Stoch-Bollinger agirliklari kapali"
            )
        )

        if not latest_signal:
            print("\nHenuz sinyal yok. Once tarama calistirin: python main.py --single-scan")
            print("\n" + "="*80)
            return

        indicators = self._load_json(latest_signal.get("indicators"), {})
        patterns = self._load_json(latest_signal.get("patterns"), {})
        pattern_list = patterns.get("pattern_list", [])
        confidence = float(latest_signal.get("confidence") or 0.0)
        risk_reward = self._risk_reward(latest_signal)
        verdict = self._confidence_label(confidence)

        print("\nEN IYI SON TAHMIN")
        print("-"*80)
        print(f"Sembol: {latest_signal['symbol']}")
        print(f"Yon: {self._action_label(latest_signal['action'])}")
        print(f"Guven: {confidence*100:.1f}% ({verdict})")
        print(f"Giris: {self._format_price(latest_signal.get('entry_price'))}")
        print(f"Hedef: {self._format_price(latest_signal.get('target_price'))}")
        print(f"Stop: {self._format_price(latest_signal.get('stop_price'))}")
        print(f"Risk/Odul: {risk_reward}")
        print(f"Son tarama zamani: {latest_signal['timestamp']}")

        reasons = self._plain_reasons(latest_signal["action"], indicators, pattern_list)
        if reasons:
            print("\nNeden bu aday?")
            for reason in reasons:
                print(f"- {reason}")

        total = evaluation.get("total") or 0
        wins = evaluation.get("wins") or 0
        losses = evaluation.get("losses") or 0
        neutral = evaluation.get("neutral") or 0
        decided = wins + losses
        win_rate = wins / decided if decided else 0.0
        avg_pnl = evaluation.get("avg_pnl") or 0.0

        print("\nBACKTEST / GECMIS DEGERLENDIRME")
        print("-"*80)
        print(f"Degerlendirilen tahmin: {total:,}")
        print(f"Kazanan: {wins:,} | Kaybeden: {losses:,} | Notr: {neutral:,}")
        print(f"Kazanma orani (notr haric): {win_rate*100:.1f}%")
        print(f"Ortalama P/L: {avg_pnl*100:.2f}%")
        print(f"Yorum: {self._performance_comment(win_rate, avg_pnl)}")

        if top_symbols:
            print("\nGECMISTE DAHA IYI CALISAN SEMBOLLER")
            for row in top_symbols:
                print(
                    f"- {row['symbol']}: {row['total']} islem, "
                    f"ortalama P/L {float(row['avg_pnl'] or 0.0)*100:.2f}%"
                )

        print("\nNot: Bu finansal tavsiye degildir. Sinyaller risklidir; stop kullanmadan islem acmayin.")
        print("\n" + "="*80 + "\n")

    @staticmethod
    def _load_json(raw_value, default):
        if not raw_value:
            return default
        try:
            return json.loads(raw_value)
        except (TypeError, json.JSONDecodeError):
            return default

    @staticmethod
    def _action_label(action: str) -> str:
        if action == "LONG":
            return "LONG / yukari bekliyor"
        if action == "SHORT":
            return "SHORT / asagi bekliyor"
        return action or "Bilinmiyor"

    @staticmethod
    def _confidence_label(confidence: float) -> str:
        if confidence >= 0.70:
            return "guclu"
        if confidence >= 0.50:
            return "orta"
        return "zayif, dikkatli ol"

    @staticmethod
    def _risk_reward(signal: Dict) -> str:
        try:
            entry = float(signal["entry_price"])
            target = float(signal["target_price"])
            stop = float(signal["stop_price"])
        except (TypeError, ValueError, KeyError):
            return "n/a"

        reward = abs(target - entry)
        risk = abs(entry - stop)
        if risk == 0:
            return "n/a"

        return f"1:{reward / risk:.2f}"

    @staticmethod
    def _plain_reasons(action: str, indicators: Dict, pattern_list: List[str]) -> List[str]:
        reasons = []
        rsi = indicators.get("rsi")
        stoch_k = indicators.get("stoch_k")
        bb_position = indicators.get("bb_position")
        divergences = indicators.get("divergences") or []

        if rsi is not None:
            if config.USE_LEGACY_OSCILLATOR_SCORING and rsi < 30:
                reasons.append(f"RSI dusuk ({rsi:.1f}); piyasa asiri satim bolgesine yakin.")
            elif config.USE_LEGACY_OSCILLATOR_SCORING and rsi > 70:
                reasons.append(f"RSI yuksek ({rsi:.1f}); piyasa asiri alim bolgesine yakin.")

        if stoch_k is not None:
            if config.USE_LEGACY_OSCILLATOR_SCORING and stoch_k < 20:
                reasons.append(f"Stochastic dusuk ({stoch_k:.1f}); tepki yukselisi ihtimali ariyor.")
            elif config.USE_LEGACY_OSCILLATOR_SCORING and stoch_k > 80:
                reasons.append(f"Stochastic yuksek ({stoch_k:.1f}); geri cekilme ihtimali ariyor.")

        if bb_position is not None:
            if config.USE_LEGACY_OSCILLATOR_SCORING and bb_position < 0.2:
                reasons.append("Fiyat Bollinger alt bolgesine yakin.")
            elif config.USE_LEGACY_OSCILLATOR_SCORING and bb_position > 0.8:
                reasons.append("Fiyat Bollinger ust bolgesine yakin.")

        if divergences:
            reasons.append(f"Diverjans var: {', '.join(divergences)}.")

        plus_di = indicators.get("plus_di")
        minus_di = indicators.get("minus_di")
        if plus_di is not None and minus_di is not None:
            if action == "LONG" and plus_di > minus_di:
                reasons.append(f"+DI, -DI ustunde ({plus_di:.1f} > {minus_di:.1f}); trend yonu yukariyi destekliyor.")
            elif action == "SHORT" and minus_di > plus_di:
                reasons.append(f"-DI, +DI ustunde ({minus_di:.1f} > {plus_di:.1f}); trend yonu asagiyi destekliyor.")

        aroon_osc = indicators.get("aroon_osc")
        if aroon_osc is not None and abs(aroon_osc) >= 35:
            reasons.append(f"AROON oscillator {aroon_osc:.1f}; trend zamanlamasi sinyale destek veriyor.")

        obv_slope = indicators.get("obv_slope")
        if obv_slope is not None:
            if action == "LONG" and obv_slope > 0:
                reasons.append("OBV egimi pozitif; hacim akisi yukari yonu destekliyor.")
            elif action == "SHORT" and obv_slope < 0:
                reasons.append("OBV egimi negatif; hacim akisi asagi yonu destekliyor.")

        if pattern_list:
            reasons.append(f"Formasyonlar: {', '.join(pattern_list[:3])}.")

        if not reasons:
            reasons.append(f"Model bu taramada en yuksek skoru {action} yonunde verdi.")

        return reasons

    @staticmethod
    def _performance_comment(win_rate: float, avg_pnl: float) -> str:
        if avg_pnl > 0 and win_rate >= 0.52:
            return "Gecmis performans pozitif gorunuyor, ama yine de risk var."
        if win_rate >= 0.50 and avg_pnl <= 0:
            return "Kazanan sayisi fena degil, fakat ortalama getiri negatif; sinyalleri tek basina kullanma."
        if win_rate < 0.50:
            return "Gecmis performans zayif; daha fazla filtre veya strateji iyilestirmesi gerekiyor."
        return "Kararsiz tablo; kucuk pozisyon ve stop disiplini gerekir."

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
