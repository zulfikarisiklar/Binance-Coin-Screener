import argparse

import pytest

from main import non_negative_int, positive_int
from src.scanner import MarketScanner


def test_warmup_interval_selection():
    assert MarketScanner.get_next_interval(15, completed_scans=1, warmup_interval=5, warmup_scans=3) == 5
    assert MarketScanner.get_next_interval(15, completed_scans=2, warmup_interval=5, warmup_scans=3) == 5
    assert MarketScanner.get_next_interval(15, completed_scans=3, warmup_interval=5, warmup_scans=3) == 15
    assert MarketScanner.get_next_interval(15, completed_scans=1, warmup_interval=5, warmup_scans=0) == 15


def test_scan_summary_helpers_sort_and_extract_metadata():
    scanner = MarketScanner(None, None, None)
    summary = {
        "metadata": {
            "signals": [
                {"symbol": "LOW", "confidence": 0.4, "indicators": {}},
                {"symbol": "HIGH", "confidence": 0.9, "indicators": {"divergences": ["bullish_divergence"]}},
            ],
            "extreme_rsi": [{"symbol": "RSI", "rsi": 20}],
        }
    }

    assert scanner.get_top_signals(summary, limit=1)[0]["symbol"] == "HIGH"
    assert scanner.get_extreme_rsi_symbols(summary) == [{"symbol": "RSI", "rsi": 20}]
    assert scanner.get_divergence_symbols(summary) == ["HIGH"]


def test_cli_integer_validators():
    assert positive_int("1") == 1
    assert non_negative_int("0") == 0

    with pytest.raises(argparse.ArgumentTypeError):
        positive_int("0")

    with pytest.raises(argparse.ArgumentTypeError):
        non_negative_int("-1")
