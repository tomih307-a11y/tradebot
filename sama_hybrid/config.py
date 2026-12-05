"""SAMA Momentum Hybrid v1.0 - frozen configuration (Phase 0).

Pure data. No logic, no indicators, no I/O. Every number the strategy
specification (SPEC_v1.md) uses lives here, so nothing is hard-coded elsewhere.

RULES
- Values may only change through a logged amendment (SPEC_v1.md section 17),
  made BEFORE any profitability result is looked at.
- No value here is proven profitable. They are research hypotheses.
- The SHA-256 of the canonical JSON of CONFIG is recorded in config.lock
  (method: SPEC_v1.md section 16).
- Costs/slippage are used only by the later virtual tracker, never by the
  signal logic.
"""

CONFIG = {
    "version": "1.0-spec",

    # ------------------------------------------------------------- data
    "timeframes_sec": {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400},
    "mexc_intervals": {"5m": "Min5", "15m": "Min15", "1h": "Min60", "4h": "Hour4"},
    "min_bars_per_timeframe": 250,
    "closed_candles_only": True,

    # ------------------------------------------------------- indicators
    "indicators": {
        "ema_fast": 20,
        "ema_slow": 50,
        "rsi_len": 14,
        "atr_len": 14,
        "macd": [12, 26, 9],
        "volume_sma_len": 20,       # avgV20 excludes the current bar (D3)
    },

    # --------------------------------------------------------- universe
    "liquidity": {
        "min_amount24_usdt": 1000000,   # traded turnover, NOT order-book depth
    },
    "classification": {
        "noncrypto_auto_exclude": False,  # P10: tag only; exclusion needs user-approved list
    },

    # ------------------------------------------------------------- FAST
    "fast": {
        "impulse_candles": 3,             # D2
        "impulse_min_atr": 1.5,
        "vol_1h_mult": 1.5,
        "rsi_long_min": 55,
        "rsi_short_max": 45,
        "breakout_lookback_15m": 4,
        "vol_15m_mult": 1.2,
        "max_dist_from_ema20_atr": 1.5,   # F9, interpretation C (absolute distance) - P1
        "ema20_slope_bars_4h": 1,         # D1
    },

    # --------------------------------------------------------- PULLBACK
    "pullback": {
        "require_4h_trend": True,         # D5
        "correction_depth_min_atr": 0.3,
        "correction_depth_max_atr": 1.0,
        "correction_max_bars_1h": 12,     # D6
        "correction_min_bars_1h": 1,
        "peak_buffer_atr": 0.0,           # P2 (0 = strict >); n_resets is logged
        "resume_hc_min_bars_15m": 4,
        "resume_vol_15m_mult": 1.2,
        "resume_rsi_pivot": 50,           # D7
        "chase_max_atr": 0.5,             # X_max, initial hypothesis
    },

    # ----------------------------------------------------------- levels
    "levels": {
        "stop_margin_atr_fast": 0.25,
        "stop_margin_atr_pullback": 0.25,
        "fast_stop_base_bars_15m": 5,     # bars t-4..t
        "risk_min_atr": 0.5,              # D10
        "risk_max_atr": 3.0,              # D10
        "entry_worse_cap_r": 0.25,        # D9 / P4: worse side cap, in R_ref
        "target1_r": 2.0,
        "target2_r": 3.0,
    },

    # -------------------------------------------------------- lifecycle
    "lifecycle": {
        "entry_model": "next_15m_open",
        "horizon_bars_15m": 24,           # D13
        "same_bar_priority": "stop_first",
        "partial_close": False,
        "move_stop": False,
        "cross_type_suppression": True,   # P8 (suppressed signals are shadow-tracked)
    },

    # ---------------------------------------------------------- scoring
    # u = mean of n(x; a, b); n = clip((x-a)/(b-a), 0, 1)  (b < a => lower is better)
    # S_i = W_i * (floor + (1-floor) * u_i)    (P5, option A). S = sum S_i.
    # Ordering measure only. NOT a probability and NOT evidence of profitability.
    "scoring": {
        "floor": 0.5,
        "min_score": 65,
        "grade_cuts": {"A+": 85, "A": 75, "B": 65},
        "weights": {
            "trend_4h": 20, "impulse_1h": 25, "volume": 15,
            "rsi_macd": 15, "confirm_15m": 15, "entry_risk": 10,
        },
        "metrics": {
            "trend_4h": {
                "ema_gap_atr4h": [0.0, 1.0],
                "close_vs_ema20_atr4h": [0.0, 1.0],
                "ema20_slope_atr4h": [0.0, 0.10],
            },
            "impulse_1h": {"move_atr1h": [1.5, 3.0]},
            "volume": {"vol_1h_ratio": [1.5, 3.0], "vol_15m_ratio": [1.2, 2.4]},
            "rsi_macd": {"rsi_dist_from_50": [5.0, 20.0], "hist_delta_atr1h": [0.0, 0.05]},
            "confirm_15m": {
                "fast": {"clv01": [0.5, 1.0]},
                "pullback": {"clv01": [0.5, 1.0], "rsi15_dist_from_50": [0.0, 20.0]},
            },
            "entry_risk": {
                "risk_atr1h": [3.0, 0.5],
                "fast_dist_ema20_atr1h": [1.5, 0.0],
                "pullback_chase_atr1h": [0.5, 0.0],
            },
        },
        "overlap_score": "min",           # P6
    },

    # ----------------------------------------------- tracker costs (later)
    "costs": {
        "fee_per_side_scenarios": {"taker_0.02pct": 0.0002, "taker_0.08pct": 0.0008},
        "slippage_per_side": 0.0005,
    },

    # ------------------------------------------------------------ guard
    "research_guard": {
        "sealed_window_utc": ["2026-09-23", "2026-11-29"],
        "sealed_window_use_for_tuning": False,
        "tune_after_seeing_results": False,
    },
}
