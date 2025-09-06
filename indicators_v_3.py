"""
indicators_v3.py – výpočty indikátorů pro Maestro (komplet)
===========================================================

Všechno v jednom: RSI/MACD/ATR/ADX/Stoch/MFI/CCI/Williams%R, OBV/CMF, VWAP,
Keltner, Donchian, Supertrend, Price Action, swingové S/R + breakouty,
**pullback_depth_atr**, **HTF bias**, **chop_penalty**, a helper
`build_features_for_index` kompatibilní s `Indicators` z `maestro_smart_v2.py`.

Očekávané sloupce DataFrame: 'open','high','low','close','volume'
Volitelně: 'session' (reset VWAPu), 'date' (pivoty podle dní)

Použití:
    from indicators_v3 import build_features_for_index
    feats = build_features_for_index(df, i, session_col="session", day_col="date", htf_rule="1h")
    ind = Indicators(**feats)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# =============================
# Pomocné klouzavé funkce
# =============================

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=1).mean()


# =============================
# Volatilita / pásma
# =============================

def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df['close'].shift(1)
    tr1 = df['high'] - df['low']
    tr2 = (df['high'] - prev_close).abs()
    tr3 = (df['low'] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1/n, adjust=False, min_periods=1).mean()


def bbw(df: pd.DataFrame, n: int = 20, num_std: float = 2.0) -> pd.Series:
    mid = sma(df['close'], n)
    std = df['close'].rolling(n, min_periods=1).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid.replace(0, np.nan)
    return width.fillna(0.0)


# =============================
# Trend / momentum
# =============================

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/n, adjust=False, min_periods=1).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ef = ema(close, fast); es = ema(close, slow)
    line = ef - es
    signal_line = ema(line, signal)
    hist = line - signal_line
    return line, signal_line, hist


def adx_di(df: pd.DataFrame, n: int = 14):
    up_move = df['high'].diff()
    down_move = -df['low'].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = true_range(df)
    atr_n = tr.ewm(alpha=1/n, adjust=False, min_periods=1).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1/n, adjust=False, min_periods=1).mean() / atr_n.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1/n, adjust=False, min_periods=1).mean() / atr_n.replace(0, np.nan))
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx = dx.ewm(alpha=1/n, adjust=False, min_periods=1).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def stochastic(df: pd.DataFrame, k: int = 14, d: int = 3, smooth_k: int = 3):
    ll = df['low'].rolling(k, min_periods=1).min()
    hh = df['high'].rolling(k, min_periods=1).max()
    raw_k = 100 * (df['close'] - ll) / (hh - ll).replace(0, np.nan)
    k_sm = raw_k.rolling(smooth_k, min_periods=1).mean()
    d_sm = k_sm.rolling(d, min_periods=1).mean()
    return k_sm.fillna(50.0), d_sm.fillna(50.0)


def mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df['high'] + df['low'] + df['close']) / 3.0
    raw_money = tp * df['volume']
    delta_tp = tp.diff()
    pos = raw_money.where(delta_tp > 0, 0.0)
    neg = raw_money.where(delta_tp < 0, 0.0)
    pos_n = pos.rolling(n, min_periods=1).sum()
    neg_n = neg.rolling(n, min_periods=1).sum()
    mr = pos_n / neg_n.replace(0, np.nan)
    out = 100 - (100 / (1 + mr))
    return out.fillna(50.0)


def cci(df: pd.DataFrame, n: int = 20, c: float = 0.015) -> pd.Series:
    tp = (df['high'] + df['low'] + df['close']) / 3.0
    ma = tp.rolling(n, min_periods=1).mean()
    md = (tp - ma).abs().rolling(n, min_periods=1).mean()
    out = (tp - ma) / (c * md.replace(0, np.nan))
    return out.fillna(0.0)


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hh = df['high'].rolling(n, min_periods=1).max()
    ll = df['low'].rolling(n, min_periods=1).min()
    out = -100 * (hh - df['close']) / (hh - ll).replace(0, np.nan)
    return out.clip(-100, 0).fillna(-50.0)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0.0))
    return (volume * direction).fillna(0.0).cumsum()


def obv_slope(close: pd.Series, volume: pd.Series, lookback: int = 20) -> pd.Series:
    series = obv(close, volume)
    return (series - series.shift(lookback)) / lookback


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    mfm = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low']).replace(0, np.nan)
    mfv = mfm * df['volume']
    return (mfv.rolling(n, min_periods=1).sum() / df['volume'].rolling(n, min_periods=1).sum().replace(0, np.nan)).fillna(0.0)


# =============================
# VWAP / Donchian / Keltner / Supertrend
# =============================

def vwap_intraday(df: pd.DataFrame, session_col: str | None = None) -> pd.Series:
    tp = (df['high'] + df['low'] + df['close']) / 3.0
    if session_col is None:
        cum_v = df['volume'].cumsum()
        cum_pv = (tp * df['volume']).cumsum()
        return (cum_pv / cum_v.replace(0, np.nan)).ffill().fillna(df['close'])
    grp = df.groupby(df[session_col])
    return grp.apply(lambda g: ( (g['volume'] * ((g['high'] + g['low'] + g['close'])/3)).cumsum() / g['volume'].cumsum().replace(0, np.nan) )).reset_index(level=0, drop=True)


def vwap_distance_xatr(df: pd.DataFrame, atr_series: pd.Series, session_col: str | None = None) -> pd.Series:
    v = vwap_intraday(df, session_col=session_col)
    return (df['close'] - v) / atr_series.replace(0, np.nan)


def keltner_channels(df: pd.DataFrame, ema_n: int = 20, atr_mult: float = 2.0):
    mid = ema(df['close'], ema_n)
    a = atr(df, n=ema_n)
    upper = mid + atr_mult * a
    lower = mid - atr_mult * a
    return mid, upper, lower


def close_rel_kc(df: pd.DataFrame, ema_n: int = 20, atr_mult: float = 2.0) -> pd.Series:
    mid, up, lo = keltner_channels(df, ema_n, atr_mult)
    width = (up - lo)
    rel = ((df['close'] - lo) / width.replace(0, np.nan)) * 2 - 1
    return rel.clip(-1, 1).fillna(0.0)


def donchian_break_sign(df: pd.DataFrame, lookback: int = 20) -> pd.Series:
    hh = df['high'].rolling(lookback, min_periods=1).max().shift(1)
    ll = df['low'].rolling(lookback, min_periods=1).min().shift(1)
    above = (df['close'] > hh).astype(int)
    below = (df['close'] < ll).astype(int) * -1
    sign = above + below  # +1, 0, -1
    return sign.fillna(0).astype(int)


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0):
    a = atr(df, period)
    hl2 = (df['high'] + df['low']) / 2.0
    upperband = hl2 + multiplier * a
    lowerband = hl2 - multiplier * a
    direction = pd.Series(0, index=df.index, dtype=int)
    st = pd.Series(0.0, index=df.index)
    for i in range(1, len(df)):
        cu, cl = upperband.iloc[i], lowerband.iloc[i]
        pst, pdir = st.iloc[i-1], direction.iloc[i-1]
        if pdir >= 0:
            cl = max(cl, pst)
        else:
            cu = min(cu, pst)
        if df['close'].iloc[i] > cu:
            direction.iloc[i] = +1; st.iloc[i] = cl
        elif df['close'].iloc[i] < cl:
            direction.iloc[i] = -1; st.iloc[i] = cu
        else:
            direction.iloc[i] = pdir; st.iloc[i] = cl if pdir >= 0 else cu
    distance = (df['close'] - st).abs() / a.replace(0, np.nan)
    return direction, distance.fillna(0.0)


# =============================
# Price Action / Struktura trhu / Pivoty
# =============================

def detect_engulfing(df: pd.DataFrame):
    prev_o, prev_c = df['open'].shift(1), df['close'].shift(1)
    bull = (df['close'] > df['open']) & (prev_c < prev_o) & (df['close'] >= prev_o) & (df['open'] <= prev_c)
    bear = (df['close'] < df['open']) & (prev_c > prev_o) & (df['close'] <= prev_o) & (df['open'] >= prev_c)
    return bull.fillna(False), bear.fillna(False)


def detect_pinbar(df: pd.DataFrame, body_max_ratio: float = 0.33):
    body = (df['close'] - df['open']).abs()
    rng = (df['high'] - df['low']).replace(0, np.nan)
    upper_wick = df['high'] - df[['open','close']].max(axis=1)
    lower_wick = df[['open','close']].min(axis=1) - df['low']
    small_body = (body / rng) <= body_max_ratio
    bull = small_body & (lower_wick > 2 * body) & (upper_wick < body)
    bear = small_body & (upper_wick > 2 * body) & (lower_wick < body)
    return bull.fillna(False), bear.fillna(False)


def simple_market_structure(df: pd.DataFrame, swing_lb: int = 3):
    swing_high = (df['high'] == df['high'].rolling(swing_lb, center=True, min_periods=1).max())
    swing_low  = (df['low']  == df['low'].rolling(swing_lb, center=True, min_periods=1).min())
    state = pd.Series("NEUTRAL", index=df.index, dtype=object)
    last_hi_val = np.nan
    last_lo_val = np.nan
    for i in range(len(df)):
        if swing_high.iloc[i]:
            if not np.isnan(last_hi_val) and df['high'].iloc[i] > last_hi_val:
                state.iloc[i] = "HH/HL"
            last_hi_val = df['high'].iloc[i]
        if swing_low.iloc[i]:
            if not np.isnan(last_lo_val) and df['low'].iloc[i] < last_lo_val:
                state.iloc[i] = "LH/LL"
            last_lo_val = df['low'].iloc[i]
    return state.fillna("NEUTRAL")


def classic_pivots(prev_high: float, prev_low: float, prev_close: float):
    P = (prev_high + prev_low + prev_close) / 3.0
    R1 = 2*P - prev_low; S1 = 2*P - prev_high
    R2 = P + (prev_high - prev_low); S2 = P - (prev_high - prev_low)
    return P, R1, R2, S1, S2


def pivot_features(df: pd.DataFrame, i: int, day_col: str | None = None, atr_val: float | None = None):
    if day_col is None:
        return 9999.0, 9999.0, 0
    cur_day = df[day_col].iloc[i] if isinstance(i, int) else df[day_col].iloc[-1]
    prev_mask = df[day_col] < cur_day
    if not prev_mask.any():
        return 9999.0, 9999.0, 0
    prev_day = df[day_col][prev_mask].iloc[-1]
    prev_df = df[df[day_col] == prev_day]
    prev_high = prev_df['high'].max(); prev_low = prev_df['low'].min(); prev_close = prev_df['close'].iloc[-1]
    P,R1,R2,S1,S2 = classic_pivots(prev_high, prev_low, prev_close)
    price = df['close'].iloc[i] if isinstance(i, int) else df['close'].iloc[-1]
    ups = [x for x in [R1,R2] if x >= price]
    downs = [x for x in [S1,S2] if x <= price]
    dist_up = min([abs(x - price) for x in ups]) if ups else 9999.0
    dist_dn = min([abs(price - x) for x in downs]) if downs else 9999.0
    thr = (atr_val if atr_val is not None else 0.0) * 0.5
    cluster = sum(1 for x in [R1,R2,S1,S2,P] if abs(x - price) <= thr) if thr > 0 else 0
    return dist_up, dist_dn, cluster

# =============================
# S/R engine + chop penalizace
# =============================

def swing_points(df: pd.DataFrame, lb: int = 3):
    swing_hi = (df['high'] == df['high'].rolling(lb, center=True, min_periods=1).max())
    swing_lo = (df['low']  == df['low'].rolling(lb, center=True, min_periods=1).min())
    highs = df.loc[swing_hi, 'high']
    lows  = df.loc[swing_lo, 'low']
    return highs, lows


def sr_from_swings(df: pd.DataFrame, atr_series: pd.Series, *, swing_lb: int = 3, lookback: int = 200):
    highs, lows = swing_points(df, swing_lb)
    highs = highs.iloc[-lookback:]
    lows  = lows.iloc[-lookback:]
    price = df['close'].iloc[-1]
    res_candidates = highs[highs >= price]
    sup_candidates = lows[lows <= price]
    res_level = float(res_candidates.min()) if len(res_candidates) else float('inf')
    sup_level = float(sup_candidates.max()) if len(sup_candidates) else float('-inf')
    dist_up = res_level - price if res_level != float('inf') else 9999.0
    dist_dn = price - sup_level if sup_level != float('-inf') else 9999.0
    prev_close = df['close'].iloc[-2] if len(df) > 1 else price
    breakout_up = (res_level != float('inf')) and (price > res_level) and (prev_close <= res_level)
    breakout_down = (sup_level != float('-inf')) and (price < sup_level) and (prev_close >= sup_level)
    return dist_up, dist_dn, breakout_up, breakout_down


def compute_chop_penalty(df: pd.DataFrame, bbw_series: pd.Series) -> float:
    bbw_last = float(bbw_series.iloc[-1]) if len(bbw_series) else 0.0
    sub = df.iloc[-14:] if len(df) >= 14 else df
    rng = (sub['high'].max() - sub['low'].min())
    atr_last = float(atr(df).iloc[-1]) if len(df) else 0.0
    ratio = (rng / atr_last) if atr_last > 0 else 0.0
    pen = 0.0
    if bbw_last < 0.12: pen -= 0.25
    if ratio < 2.0: pen -= 0.20
    if ratio < 1.2: pen -= 0.15
    return max(-0.6, pen)

# =============================
# Pullback depth (v ×ATR)
# =============================

def compute_pullback_depth_atr(df: pd.DataFrame, atr_series: pd.Series, swing_lb: int = 3, window: int = 100) -> float:
    if len(df) < 10:
        return 0.0
    ef = ema(df['close'], 12)
    es = ema(df['close'], 26)
    uptrend = ef.iloc[-1] > es.iloc[-1]
    downtrend = ef.iloc[-1] < es.iloc[-1]
    a_last = float(atr_series.iloc[-1] or 1e-9)
    highs, lows = swing_points(df.iloc[-window:], swing_lb)
    if uptrend and len(highs):
        last_hi_idx = highs.index[-1]
        hi_val = float(highs.iloc[-1])
        low_since = float(df.loc[last_hi_idx:, 'low'].min())
        depth = max(0.0, hi_val - low_since) / a_last
        return float(depth)
    if downtrend and len(lows):
        last_lo_idx = lows.index[-1]
        lo_val = float(lows.iloc[-1])
        high_since = float(df.loc[last_lo_idx:, 'high'].max())
        depth = max(0.0, high_since - lo_val) / a_last
        return float(depth)
    return 0.0

# =============================
# HTF bias
# =============================

def htf_bias_from_df(htf_df: pd.DataFrame, ema_fast: int = 20, ema_slow: int = 50) -> int:
    if htf_df is None or len(htf_df) < max(ema_fast, ema_slow) // 2:
        return 0
    ef = ema(htf_df['close'], ema_fast)
    es = ema(htf_df['close'], ema_slow)
    if ef.iloc[-1] > es.iloc[-1]:
        return +1
    if ef.iloc[-1] < es.iloc[-1]:
        return -1
    return 0


def htf_bias_from_resample(df: pd.DataFrame, rule: str = '1h', ema_fast: int = 20, ema_slow: int = 50) -> int:
    if not hasattr(df.index, 'inferred_type') or 'datetime' not in str(df.index.inferred_type):
        return 0
    o = df['open'].resample(rule).first()
    h = df['high'].resample(rule).max()
    l = df['low'].resample(rule).min()
    c = df['close'].resample(rule).last()
    v = df['volume'].resample(rule).sum()
    htf = pd.DataFrame({'open': o, 'high': h, 'low': l, 'close': c, 'volume': v}).dropna()
    if len(htf) == 0:
        return 0
    return htf_bias_from_df(htf, ema_fast=ema_fast, ema_slow=ema_slow)

# =============================
# Helper: sestavení feature dictu pro Maestro
# =============================

def build_features_for_index(df: pd.DataFrame, i: int, *,
                             macd_fast=12, macd_slow=26, macd_signal=9,
                             stoch_k=14, stoch_d=3, stoch_smooth=3,
                             adx_len=14, rsi_len=14, mfi_len=14, cci_len=20, willr_len=14,
                             bb_len=20, bb_std=2.0,
                             kc_ema=20, kc_atr_mult=2.0,
                             donchian_lb=20,
                             supertrend_period=10, supertrend_mult=3.0,
                             session_col: str | None = None,
                             day_col: str | None = None,
                             htf_rule: str | None = None,
                             htf_df: pd.DataFrame | None = None) -> dict:
    """Vrátí dict s klíči odpovídajícími `Indicators` pro index i."""
    sub = df.iloc[:i+1]
    a = atr(sub)
    bb_w = bbw(sub, bb_len, bb_std)
    rsi_v = rsi(sub['close'], rsi_len)
    macd_line, macd_sig, macd_hist = macd(sub['close'], macd_fast, macd_slow, macd_signal)
    adx_v, di_p, di_m = adx_di(sub, adx_len)
    st_k, st_d = stochastic(sub, stoch_k, stoch_d, stoch_smooth)
    mfi_v = mfi(sub, mfi_len)
    cci_v = cci(sub, cci_len)
    wpr_v = williams_r(sub, willr_len)
    obv_sl = obv_slope(sub['close'], sub['volume'])
    cmf_v = cmf(sub)
    vwap_dist = vwap_distance_xatr(sub, a, session_col=session_col)
    rel_kc = close_rel_kc(sub, kc_ema, kc_atr_mult)
    don_sig = donchian_break_sign(sub, donchian_lb)
    st_dir, st_dist = supertrend(sub, supertrend_period, supertrend_mult)
    bull_eng, bear_eng = detect_engulfing(sub)
    bull_pin, bear_pin = detect_pinbar(sub)
    ms_state = simple_market_structure(sub).iloc[-1]

    # S/R engine + pullback + HTF bias + chop
    sr_up, sr_dn, brk_up, brk_dn = sr_from_swings(sub, a)
    pb_depth = compute_pullback_depth_atr(sub, a)
    if htf_df is not None:
        htf_bias_val = htf_bias_from_df(htf_df)
    elif htf_rule is not None:
        htf_bias_val = htf_bias_from_resample(sub, rule=htf_rule)
    else:
        htf_bias_val = 0
    chop_pen = compute_chop_penalty(sub, bb_w)

    # Normalizace objemu na průměr (bez NaN/0)
    vol_ma = sma(sub['volume'], 20).iloc[-1]
    if not np.isfinite(vol_ma) or vol_ma == 0:
        vol_ma = 1.0
    vol_rel = sub['volume'].iloc[-1] / vol_ma

    # Pivoty (volitelné, pokud máš day_col)
    if day_col is not None and day_col in sub.columns:
        dist_up_p, dist_dn_p, piv_cluster = pivot_features(
            sub, i=sub.index[-1] if hasattr(sub.index, 'dtype') else -1,
            day_col=day_col, atr_val=a.iloc[-1]
        )
        piv_up, piv_dn, piv_clu = float(dist_up_p), float(dist_dn_p), int(piv_cluster)
    else:
        piv_up, piv_dn, piv_clu = 9999.0, 9999.0, 0

    # === Regime detection (TREND / RANGE / SQUEEZE) ===
    try:
        bbw_cur = float(bb_w.iloc[-1])
    except Exception:
        bbw_cur = 0.0
    try:
        bbw_med = float(bb_w.rolling(100, min_periods=20).median().iloc[-1])
        if not np.isfinite(bbw_med) or bbw_med == 0.0:
            bbw_med = max(bbw_cur, 1e-9)
    except Exception:
        bbw_med = max(bbw_cur, 1e-9)

    try:
        chop_val = float(chop_pen)
    except Exception:
        chop_val = 0.0

    try:
        macd_hist_val = float(macd_hist.iloc[-1])
    except Exception:
        macd_hist_val = 0.0
    try:
        ema_fast_val = float(ema(sub['close'], 12).iloc[-1])
        ema_slow_val = float(ema(sub['close'], 26).iloc[-1])
    except Exception:
        ema_fast_val = ema_slow_val = 0.0
    try:
        adx_val = float(adx_v.iloc[-1])
    except Exception:
        adx_val = 0.0

    is_squeeze_rel = bbw_cur < 0.6 * bbw_med
    is_squeeze_abs = bbw_cur < 0.0012  # ~0.12%
    is_squeeze = is_squeeze_rel or is_squeeze_abs

    dir_mom_ok = (ema_fast_val > ema_slow_val and macd_hist_val > 0) or (ema_fast_val < ema_slow_val and macd_hist_val < 0)

    if chop_val <= -0.3:
        regime = "RANGE"
    elif is_squeeze:
        regime = "SQUEEZE"
    elif adx_val >= 18 and dir_mom_ok:
        regime = "TREND"
    else:
        regime = "RANGE"

    feats = dict(
        # Trend / momentum
        rsi=float(rsi_v.iloc[-1]),
        macd=float(macd_line.iloc[-1]),
        macd_hist=float(macd_hist.iloc[-1]),
        ema_fast=float(ema(sub['close'], 12).iloc[-1]),
        ema_slow=float(ema(sub['close'], 26).iloc[-1]),

        # Volatilita / šířka BB
        bbw=float(bb_w.iloc[-1]),
        atr=float(a.iloc[-1] or 1e-6),

        # Objem
        volume=float(vol_rel),

        # S/R ze swingů
        sr_distance_up=float(sr_up),
        sr_distance_down=float(sr_dn),
        breakout_up=bool(brk_up),
        breakout_down=bool(brk_dn),

        # HTF bias
        htf_bias=int(htf_bias_val),

        # Konsolidace
        chop_penalty=float(chop_pen),

        # Spread – pokud nemáš data, nech 0
        spread=0.0,
        median_spread=0.0,

        # Exit pomůcka
        atr_move_back=0.0,

        # Nové indikátory
        adx=float(adx_v.iloc[-1]),
        di_plus=float(di_p.iloc[-1]),
        di_minus=float(di_m.iloc[-1]),
        stoch_k=float(st_k.iloc[-1]),
        stoch_d=float(st_d.iloc[-1]),
        mfi=float(mfi_v.iloc[-1]),
        cci=float(cci_v.iloc[-1]),
        willr=float(wpr_v.iloc[-1]),
        obv_slope=float(obv_sl.iloc[-1] if pd.notna(obv_sl.iloc[-1]) else 0.0),
        cmf=float(cmf_v.iloc[-1]),
        vwap_distance=float(vwap_dist.iloc[-1]),
        close_rel_kc=float(rel_kc.iloc[-1]),
        donchian_break_len=int(don_sig.iloc[-1]),
        supertrend_dir=int(st_dir.iloc[-1]),
        supertrend_distance=float(st_dist.iloc[-1]),
        ms_state=str(ms_state),
        pullback_depth_atr=float(pb_depth),
        pinbar_bull=bool(bull_pin.iloc[-1]),
        pinbar_bear=bool(bear_pin.iloc[-1]),
        engulf_bull=bool(bull_eng.iloc[-1]),
        engulf_bear=bool(bear_eng.iloc[-1]),
        pivot_distance_up=float(piv_up),
        pivot_distance_down=float(piv_dn),
        pivot_cluster_count=int(piv_clu),
        regime=str(regime),
    )
    return feats

