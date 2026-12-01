"""FMZ strategy 554997: Coinglass + long/short-ratio altcoin perpetual basket, v11.1.

    raw_pull.py         raw Coinglass / Binance files for a time window
    pack.py             raw files -> data pack; pack + parameters -> FMZ source
    backtest.py         FMZ cloud backtests (4 groups), integrity check, metrics
    strategy_source.py  the strategy as FMZ runs it, with a placeholder where the pack goes

strategy_source.py is not imported: it is text for pack.build_source() and must stay byte-exact, because
with the original pack it has to give the source saved on FMZ (tests/test_fmz_basket.py checks this).
"""
