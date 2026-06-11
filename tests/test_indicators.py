from src.indicators import TechnicalIndicators


def test_talib_enriched_indicators_are_exposed():
    klines = []
    base = 100.0
    for i in range(220):
        close = base + (i * 0.2)
        open_price = close - 0.1
        high = close + 1.0
        low = close - 1.0
        volume = 1000 + i
        klines.append([
            1_700_000_000_000 + i * 60_000,
            str(open_price),
            str(high),
            str(low),
            str(close),
            str(volume),
            1_700_000_060_000 + i * 60_000,
            str(volume * close),
            100,
            str(volume / 2),
            str(volume * close / 2),
            "0",
        ])

    current = TechnicalIndicators(klines).get_current_values()

    for key in [
        "plus_di",
        "minus_di",
        "aroon_osc",
        "sar",
        "linearreg_slope",
        "obv_slope",
        "natr",
        "ppo",
        "trix",
        "ultosc",
        "cmo",
    ]:
        assert key in current
        assert isinstance(current[key], float)
