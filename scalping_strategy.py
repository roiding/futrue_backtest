"""日内剥头皮策略 v2：多模式价格行为 + 逐品种参数优化。

核心改进：
1. 6种PA模式：Pin Bar / Engulfing / Inside Bar Breakout / Order Block / FVG / Break-Retest
2. 止盈止损按bar内high/low触发（不等收盘价）
3. 品种池扩大到保证金<1万，每品种独立参数优化
"""

from __future__ import annotations

import logging
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import KLINE_DIR, DURATION_MAP

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 配置
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ContractConfig:
    symbol: str = "KQ.m@CZCE.MA"
    name: str = "甲醇"
    multiplier: float = 10
    tick_size: float = 1
    tick_value: float = 10
    commission_per_trade: float = 2
    margin_rate: float = 0.09
    slippage_ticks: float = 0


@dataclass
class StrategyConfig:
    # ── S/R & 结构检测 ──
    swing_lookback: int = 5
    sr_window: int = 200
    sr_cluster_atr: float = 1.0
    sr_min_touches: int = 2
    sr_proximity_atr: float = 0.5

    # ── 形态参数 ──
    pin_wick_ratio: float = 2.0
    pin_body_max_ratio: float = 0.33
    engulf_body_ratio: float = 1.3
    min_candle_atr: float = 0.3
    ib_breakout_buffer_ticks: int = 1   # Inside Bar突破确认：超过母线高/低N跳
    ob_min_move_atr: float = 2.0        # Order Block：后续推动 ≥ N×ATR
    fvg_min_gap_atr: float = 0.3        # FVG：缺口宽度 ≥ N×ATR

    # ── 启用的模式 ──
    enable_pin_bar: bool = True
    enable_engulfing: bool = True
    enable_inside_bar: bool = True
    enable_order_block: bool = True
    enable_fvg: bool = True
    enable_break_retest: bool = True

    # ── 趋势过滤（5m，仅非MTF模式使用） ──
    trend_sma_period: int = 50

    # ── MTF 多时间框架参数 ──
    htf_trend_sma_period: int = 20       # 1h SMA周期（20根≈1个月交易时间）
    mtf_sr_swing_lookback: int = 5       # 15m swing检测回看
    mtf_sr_window: int = 200             # 15m S/R区域窗口
    mtf_sr_cluster_atr: float = 1.5      # 15m S/R聚类距离
    mtf_sr_min_touches: int = 2          # 15m S/R最少触碰次数
    mtf_sr_proximity_atr: float = 0.8    # 入场时价格到15m zone的最大距离（5m ATR单位）

    # ── 出场 ──
    rr_ratio: float = 2.5
    min_stop_atr: float = 1.0
    trail_activate_r: float = 1.5
    trail_distance_r: float = 1.0
    max_hold_bars: int = 80
    close_buffer_minutes: int = 15

    # ── ATR & Volume ──
    atr_period: int = 14
    vol_ma_period: int = 20
    vol_ratio_min: float = 0.7

    # ── 风控 ──
    daily_max_loss: float = 500
    initial_capital: float = 50000

    @property
    def warmup_bars(self) -> int:
        return max(self.sr_window, self.atr_period, self.vol_ma_period,
                   self.trend_sma_period) + self.swing_lookback + 1


# ═══════════════════════════════════════════════════════════════════════════════
# 2. 技术工具
# ═══════════════════════════════════════════════════════════════════════════════

def sma(data: np.ndarray, period: int) -> np.ndarray:
    out = np.full_like(data, np.nan, dtype=np.float64)
    if len(data) < period:
        return out
    cs = np.cumsum(data)
    out[period - 1:] = (cs[period - 1:] - np.concatenate([[0], cs[:-period]])) / period
    return out


def atr_calc(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(high), np.nan, dtype=np.float64)
    if len(high) < 2:
        return out
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(np.abs(high[1:] - close[:-1]),
                               np.abs(low[1:] - close[:-1])))
    tr = np.concatenate([[high[0] - low[0]], tr])
    if len(tr) < period:
        return out
    out[period - 1] = np.mean(tr[:period])
    for i in range(period, len(tr)):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def resample_to_5min(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().set_index("datetime")
    r = df.resample("5min", label="right", closed="right").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna(subset=["open"]).reset_index()
    if "symbol" in df.columns:
        r["symbol"] = df["symbol"].iloc[0]
    return r


# ═══════════════════════════════════════════════════════════════════════════════
# 3. S/R & Swing 检测
# ═══════════════════════════════════════════════════════════════════════════════

def find_swing_points(high: np.ndarray, low: np.ndarray, n: int):
    length = len(high)
    sh, sl = [], []
    for i in range(n, length - n):
        if all(high[i] > high[i - j] and high[i] > high[i + j] for j in range(1, n + 1)):
            sh.append((i, high[i]))
        if all(low[i] < low[i - j] and low[i] < low[i + j] for j in range(1, n + 1)):
            sl.append((i, low[i]))
    return sh, sl


def build_sr_zones(swing_points, current_bar, window, cluster_dist, min_touches):
    recent = [(idx, p) for idx, p in swing_points if current_bar - window <= idx <= current_bar]
    if not recent:
        return []
    recent.sort(key=lambda x: x[1])
    zones, used = [], [False] * len(recent)
    for i in range(len(recent)):
        if used[i]:
            continue
        cp, cb = [recent[i][1]], [recent[i][0]]
        used[i] = True
        for j in range(i + 1, len(recent)):
            if not used[j] and abs(recent[j][1] - np.mean(cp)) <= cluster_dist:
                cp.append(recent[j][1])
                cb.append(recent[j][0])
                used[j] = True
        if len(cp) >= min_touches:
            zones.append({"price": np.mean(cp), "touches": len(cp), "last_bar": max(cb)})
    return zones


def find_nearest_zone(price, zones, max_dist):
    best, best_d = None, float("inf")
    for z in zones:
        d = abs(price - z["price"])
        if d < max_dist and d < best_d:
            best, best_d = z, d
    return best


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 价格行为模式检测（6种）
# ═══════════════════════════════════════════════════════════════════════════════

def detect_pin_bar(o, h, l, c, zone_price, atr_val, cfg) -> int:
    body = abs(c - o)
    rng = h - l
    if rng < cfg.min_candle_atr * atr_val or rng == 0 or body == 0:
        return 0
    uw, lw = h - max(o, c), min(o, c) - l
    if lw >= cfg.pin_wick_ratio * body and body <= cfg.pin_body_max_ratio * rng and c >= zone_price:
        return 1
    if uw >= cfg.pin_wick_ratio * body and body <= cfg.pin_body_max_ratio * rng and c <= zone_price:
        return -1
    return 0


def detect_engulfing(o0, c0, o1, h1, l1, c1, zone_price, atr_val, cfg) -> int:
    b0, b1 = abs(c0 - o0), abs(c1 - o1)
    if h1 - l1 < cfg.min_candle_atr * atr_val or b0 == 0:
        return 0
    if b1 < b0 * cfg.engulf_body_ratio:
        return 0
    if c0 < o0 and c1 > o1 and c1 >= o0 and o1 <= c0 and c1 >= zone_price:
        return 1
    if c0 > o0 and c1 < o1 and c1 <= o0 and o1 >= c0 and c1 <= zone_price:
        return -1
    return 0


def detect_inside_bar(h_prev, l_prev, h_curr, l_curr, close_curr, zone_price, atr_val, cfg) -> int:
    """Inside Bar: 当前K线高低完全在前一根内部。方向由收盘与zone关系决定。
    实际入场在下一根突破母线高/低时确认（回测引擎处理）。"""
    if h_curr >= h_prev or l_curr <= l_prev:
        return 0
    rng = h_prev - l_prev
    if rng < cfg.min_candle_atr * atr_val:
        return 0
    # 在支撑位附近 → 看涨inside bar，在阻力位附近 → 看跌
    if close_curr >= zone_price:
        return 1
    else:
        return -1


def find_order_blocks(open_arr, high_arr, low_arr, close_arr, atr_arr, i, lookback, cfg):
    """在 [i-lookback, i] 范围内寻找有效的Order Block。

    看涨OB：最后一根阴线后出现强劲上涨（≥ ob_min_move_atr × ATR）
    看跌OB：最后一根阳线后出现强劲下跌
    返回最近的一个OB: {"type": 1/-1, "high": .., "low": ..., "bar": ...} 或 None
    """
    if i < lookback + 3:
        return None
    best_ob = None
    for j in range(max(0, i - lookback), i - 2):
        a = atr_arr[j]
        if np.isnan(a) or a == 0:
            continue
        # 看涨OB：j是阴线，j+1开始连续上涨
        if close_arr[j] < open_arr[j]:
            move = high_arr[j + 1:i + 1].max() - close_arr[j]
            if move >= cfg.ob_min_move_atr * a:
                best_ob = {"type": 1, "high": high_arr[j], "low": low_arr[j], "bar": j, "mid": (high_arr[j] + low_arr[j]) / 2}
        # 看跌OB：j是阳线，j+1开始连续下跌
        if close_arr[j] > open_arr[j]:
            move = close_arr[j] - low_arr[j + 1:i + 1].min()
            if move >= cfg.ob_min_move_atr * a:
                best_ob = {"type": -1, "high": high_arr[j], "low": low_arr[j], "bar": j, "mid": (high_arr[j] + low_arr[j]) / 2}
    return best_ob


def find_fvg(high_arr, low_arr, close_arr, atr_arr, i, cfg):
    """检测 i-2, i-1, i 三根K线是否形成FVG。

    看涨FVG：第3根低点 > 第1根高点（价格跳空上涨）
    看跌FVG：第1根低点 > 第3根高点（价格跳空下跌）
    """
    if i < 2:
        return None
    a = atr_arr[i]
    if np.isnan(a) or a == 0:
        return None
    # 看涨FVG
    gap_up = low_arr[i] - high_arr[i - 2]
    if gap_up >= cfg.fvg_min_gap_atr * a:
        return {"type": 1, "top": low_arr[i], "bottom": high_arr[i - 2],
                "mid": (low_arr[i] + high_arr[i - 2]) / 2}
    # 看跌FVG
    gap_down = low_arr[i - 2] - high_arr[i]
    if gap_down >= cfg.fvg_min_gap_atr * a:
        return {"type": -1, "top": low_arr[i - 2], "bottom": high_arr[i],
                "mid": (low_arr[i - 2] + high_arr[i]) / 2}
    return None


def detect_break_retest(close_arr, high_arr, low_arr, atr_arr, i, zones, cfg) -> Optional[dict]:
    """Break-Retest: 价格突破一个S/R zone后回踩该zone，形成入场机会。

    检测逻辑：
    1. 在最近N根bar内，价格从zone一侧突破到另一侧
    2. 当前bar回踩到zone附近
    3. 收盘在突破方向（确认回踩成功）
    """
    if i < 20:
        return None
    a = atr_arr[i]
    if np.isnan(a):
        return None
    proximity = cfg.sr_proximity_atr * a

    for z in zones:
        zp = z["price"]
        # 检查当前bar是否接近zone
        if abs(close_arr[i] - zp) > proximity:
            continue
        # 回看20根bar，检查是否有突破
        lookback_start = max(0, i - 20)
        was_below = any(close_arr[k] < zp - proximity for k in range(lookback_start, i - 3))
        was_above = any(close_arr[k] > zp + proximity for k in range(lookback_start, i - 3))
        # 最近几根bar在zone另一侧（突破后）
        recent_above = all(close_arr[k] > zp - proximity for k in range(i - 3, i))
        recent_below = all(close_arr[k] < zp + proximity for k in range(i - 3, i))

        # 从下方突破后回踩（看涨break-retest）
        if was_below and recent_above and close_arr[i] > zp:
            return {"type": 1, "zone_price": zp}
        # 从上方跌破后回踩（看跌break-retest）
        if was_above and recent_below and close_arr[i] < zp:
            return {"type": -1, "zone_price": zp}
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# 5. 交易日划分
# ═══════════════════════════════════════════════════════════════════════════════

def assign_trading_day(df):
    """划分交易日。北京时间 21:00~次日凌晨属于下一交易日的夜盘。"""
    df = df.copy()
    dt = df["datetime"]
    hour = dt.dt.hour
    # 夜盘：21:00及以后，或凌晨0:00~02:30（属于前一天晚上开始的夜盘）
    is_night_evening = hour >= 21           # 当天21:00之后
    is_night_morning = hour < 3             # 次日凌晨（夜盘延续）
    is_night = is_night_evening | is_night_morning

    trading_date = dt.dt.date
    # 夜盘21:00之后的bar → 下一自然日为交易日
    night_evening_dates = pd.to_datetime(dt[is_night_evening].dt.date) + pd.Timedelta(days=1)
    # 凌晨的bar → 当天自然日即为交易日（它们已经属于当天了）
    night_morning_dates = pd.to_datetime(dt[is_night_morning].dt.date)

    result = pd.to_datetime(pd.Series(trading_date, index=df.index))
    result[is_night_evening] = night_evening_dates
    result[is_night_morning] = night_morning_dates

    # 如果交易日落在周末，顺延到周一
    wd = result.dt.weekday
    result = result + pd.to_timedelta((wd >= 5).astype(int) * (7 - wd), unit="D")

    df["trading_day"] = result.dt.date
    return df


def get_session_end_times(df):
    return df.groupby("trading_day")["datetime"].max().to_dict()


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 回测引擎（修正版：bar内high/low触发SL/TP）
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Trade:
    entry_bar: int
    entry_time: pd.Timestamp
    entry_price: float
    direction: int
    stop_loss: float
    take_profit: float
    signal_type: str = ""
    exit_bar: int = 0
    exit_time: pd.Timestamp = None
    exit_price: float = 0.0
    exit_reason: str = ""
    pnl: float = 0.0
    bars_held: int = 0


@dataclass
class Position:
    direction: int = 0
    entry_price: float = 0.0
    entry_bar: int = 0
    entry_time: pd.Timestamp = None
    stop_loss: float = 0.0
    take_profit: float = 0.0
    risk: float = 0.0
    highest_since_entry: float = 0.0
    lowest_since_entry: float = 999999.0
    signal_type: str = ""


def compute_base_data(df, cfg):
    df = df.copy()
    h = df["high"].values.astype(np.float64)
    l = df["low"].values.astype(np.float64)
    c = df["close"].values.astype(np.float64)
    v = df["volume"].values.astype(np.float64)
    df["atr"] = atr_calc(h, l, c, cfg.atr_period)
    df["vol_ma"] = sma(v, cfg.vol_ma_period)
    df["trend_sma"] = sma(c, cfg.trend_sma_period)
    return df


def prepare_mtf_data(symbol, df_5m, cfg):
    """预计算多时间框架数据，映射到5m bar索引。

    加载1h和15m数据，计算：
    - htf_trend: 1h趋势方向 (1=上涨, -1=下跌, 0=无数据)
    - mtf_zones: 每根5m bar对应的15m S/R zone列表
    - mtf_atr: 15m ATR映射到5m bar

    Returns:
        dict with keys: htf_trend, mtf_zones, mtf_atr
    """
    n_5m = len(df_5m)
    dt_5m = df_5m["datetime"].values  # numpy datetime64

    # ── 加载1h数据 ──
    df_1h = load_data(symbol, duration_seconds=DURATION_MAP["1h"])
    h1_close = df_1h["close"].values.astype(np.float64)
    h1_high = df_1h["high"].values.astype(np.float64)
    h1_low = df_1h["low"].values.astype(np.float64)
    h1_dt = df_1h["datetime"].values
    h1_sma = sma(h1_close, cfg.htf_trend_sma_period)

    # ── 加载15m数据 ──
    df_15m = load_data(symbol, duration_seconds=DURATION_MAP["15m"])
    m15_high = df_15m["high"].values.astype(np.float64)
    m15_low = df_15m["low"].values.astype(np.float64)
    m15_close = df_15m["close"].values.astype(np.float64)
    m15_dt = df_15m["datetime"].values
    m15_atr = atr_calc(m15_high, m15_low, m15_close, cfg.atr_period)

    # 15m swing points（全量预计算）
    m15_sh, m15_sl = find_swing_points(m15_high, m15_low, cfg.mtf_sr_swing_lookback)
    m15_all_swings = m15_sh + m15_sl

    # ── 映射到5m bar ──
    htf_trend = np.zeros(n_5m, dtype=np.int8)
    mtf_zones = [[] for _ in range(n_5m)]
    mtf_atr_arr = np.full(n_5m, np.nan, dtype=np.float64)

    # 用searchsorted做高效映射
    # 对每根5m bar，找最近已完成的1h bar（dt <= 5m bar dt 的最后一根，再-1确保完成）
    h1_idx_map = np.searchsorted(h1_dt, dt_5m, side="right") - 1  # 最近的 <= dt_5m
    m15_idx_map = np.searchsorted(m15_dt, dt_5m, side="right") - 1

    # 1h趋势映射
    for i in range(n_5m):
        h1_i = h1_idx_map[i] - 1  # -1确保引用已完成bar
        if h1_i >= 0 and h1_i < len(h1_sma) and not np.isnan(h1_sma[h1_i]):
            if h1_close[h1_i] > h1_sma[h1_i]:
                htf_trend[i] = 1
            elif h1_close[h1_i] < h1_sma[h1_i]:
                htf_trend[i] = -1

    # 15m S/R zone映射（每3根5m bar才重算一次，缓存复用）
    last_m15_idx = -1
    cached_zones = []
    cached_m15_atr = np.nan

    for i in range(n_5m):
        m15_i = m15_idx_map[i] - 1  # -1确保引用已完成bar
        if m15_i < 0:
            continue

        # 映射15m ATR
        if m15_i < len(m15_atr):
            mtf_atr_arr[i] = m15_atr[m15_i]

        # 只在15m bar index变化时重算zones
        if m15_i != last_m15_idx:
            last_m15_idx = m15_i
            cluster_dist = cfg.mtf_sr_cluster_atr * (m15_atr[m15_i] if m15_i < len(m15_atr) and not np.isnan(m15_atr[m15_i]) else 1.0)
            cached_zones = build_sr_zones(
                m15_all_swings, m15_i, cfg.mtf_sr_window,
                cluster_dist, cfg.mtf_sr_min_touches
            )
            cached_m15_atr = m15_atr[m15_i] if m15_i < len(m15_atr) else np.nan

        mtf_zones[i] = cached_zones

    # ── 裁剪回测窗口到三个周期交集 ──
    start_dt = max(h1_dt[0], m15_dt[0], dt_5m[0])
    valid_mask = dt_5m >= start_dt

    return {
        "htf_trend": htf_trend,
        "mtf_zones": mtf_zones,
        "mtf_atr": mtf_atr_arr,
        "valid_mask": valid_mask,
    }


def run_backtest(df, contract, strategy, mtf_data=None):
    trades = []
    pos = Position()
    capital = strategy.initial_capital
    daily_pnl = 0.0
    current_trading_day = None
    daily_loss_triggered = False

    use_mtf = mtf_data is not None

    cost_per_trade = (contract.commission_per_trade * 2 +
                      contract.slippage_ticks * contract.tick_value * 2)

    warmup = strategy.warmup_bars
    n = len(df)

    dt_arr = df["datetime"].values
    open_arr = df["open"].values.astype(np.float64)
    high_arr = df["high"].values.astype(np.float64)
    low_arr = df["low"].values.astype(np.float64)
    close_arr = df["close"].values.astype(np.float64)
    vol_arr = df["volume"].values.astype(np.float64)
    atr_arr = df["atr"].values.astype(np.float64)
    vol_ma_arr = df["vol_ma"].values.astype(np.float64)
    trend_arr = df["trend_sma"].values.astype(np.float64)
    tday_arr = df["trading_day"].values

    equity = np.full(n, np.nan)
    equity[0] = capital
    session_ends = get_session_end_times(df)

    # MTF arrays
    if use_mtf:
        htf_trend_arr = mtf_data["htf_trend"]
        mtf_zones_list = mtf_data["mtf_zones"]
        mtf_atr_arr = mtf_data["mtf_atr"]
        valid_mask = mtf_data["valid_mask"]
    else:
        htf_trend_arr = None
        mtf_zones_list = None
        mtf_atr_arr = None
        valid_mask = None

    sh, sl = find_swing_points(high_arr, low_arr, strategy.swing_lookback)
    all_swings = sh + sl

    for i in range(n):
        bar_time = pd.Timestamp(dt_arr[i])
        bar_o, bar_h, bar_l, bar_c = open_arr[i], high_arr[i], low_arr[i], close_arr[i]
        bar_vol = vol_arr[i]
        a = atr_arr[i]
        vm = vol_ma_arr[i]
        tsma = trend_arr[i]
        tday = tday_arr[i]

        if tday != current_trading_day:
            current_trading_day = tday
            daily_pnl = 0.0
            daily_loss_triggered = False

        if i < warmup or np.isnan(a) or np.isnan(vm) or np.isnan(tsma):
            equity[i] = capital
            continue

        session_end = session_ends.get(tday)
        near_close = (session_end is not None and
                      (session_end - bar_time).total_seconds() / 60 <= strategy.close_buffer_minutes)

        # ═════ 出场逻辑（bar内 high/low 精确触发）═════
        if pos.direction != 0:
            bars_held = i - pos.entry_bar
            if pos.direction == 1:
                pos.highest_since_entry = max(pos.highest_since_entry, bar_h)
            else:
                pos.lowest_since_entry = min(pos.lowest_since_entry, bar_l)

            exit_price = 0.0
            exit_reason = ""

            if pos.direction == 1:
                # 多头：bar_l触及止损，bar_h触及止盈
                # 同一根bar内SL和TP都可能触及，优先SL（保守假设）
                if bar_l <= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "止损"
                elif bar_h >= pos.take_profit:
                    exit_price = pos.take_profit
                    exit_reason = "止盈"
            else:
                if bar_h >= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "止损"
                elif bar_l <= pos.take_profit:
                    exit_price = pos.take_profit
                    exit_reason = "止盈"

            # 移动止损
            if (not exit_reason and pos.risk > 0
                    and strategy.trail_activate_r > 0 and strategy.trail_distance_r > 0):
                if pos.direction == 1:
                    float_r = (pos.highest_since_entry - pos.entry_price) / pos.risk
                    if float_r >= strategy.trail_activate_r:
                        ts = pos.highest_since_entry - strategy.trail_distance_r * pos.risk
                        ts = max(ts, pos.entry_price)
                        if bar_l <= ts:
                            exit_price = ts
                            exit_reason = "移动止损"
                else:
                    float_r = (pos.entry_price - pos.lowest_since_entry) / pos.risk
                    if float_r >= strategy.trail_activate_r:
                        ts = pos.lowest_since_entry + strategy.trail_distance_r * pos.risk
                        ts = min(ts, pos.entry_price)
                        if bar_h >= ts:
                            exit_price = ts
                            exit_reason = "移动止损"

            # 超时
            if not exit_reason and bars_held >= strategy.max_hold_bars:
                exit_price = bar_c
                exit_reason = "超时平仓"
            # 收盘
            if not exit_reason and session_end is not None and bar_time >= session_end:
                exit_price = bar_c
                exit_reason = "收盘平仓"

            if exit_reason:
                raw_pnl = ((exit_price - pos.entry_price) * contract.multiplier
                           if pos.direction == 1 else
                           (pos.entry_price - exit_price) * contract.multiplier)
                net_pnl = raw_pnl - cost_per_trade
                trades.append(Trade(
                    entry_bar=pos.entry_bar, entry_time=pos.entry_time,
                    entry_price=pos.entry_price, direction=pos.direction,
                    stop_loss=pos.stop_loss, take_profit=pos.take_profit,
                    signal_type=pos.signal_type, exit_bar=i, exit_time=bar_time,
                    exit_price=exit_price, exit_reason=exit_reason,
                    pnl=net_pnl, bars_held=bars_held,
                ))
                capital += net_pnl
                daily_pnl += net_pnl
                if daily_pnl <= -strategy.daily_max_loss:
                    daily_loss_triggered = True
                pos = Position()

        # ═════ 入场逻辑 ═════
        if pos.direction == 0 and not near_close and not daily_loss_triggered and i >= 2:
            if bar_vol < vm * strategy.vol_ratio_min:
                equity[i] = capital
                continue

            # MTF模式下跳过未覆盖的bar
            if use_mtf and not valid_mask[i]:
                equity[i] = capital
                continue

            if use_mtf:
                # 1h趋势方向
                htf_dir = htf_trend_arr[i]
                is_uptrend = htf_dir == 1
                is_downtrend = htf_dir == -1

                # 15m S/R zones
                zones = mtf_zones_list[i]
                proximity = strategy.mtf_sr_proximity_atr * a
                zone = find_nearest_zone(bar_c, zones, proximity)
            else:
                is_uptrend = bar_c > tsma
                is_downtrend = bar_c < tsma

                cluster_dist = strategy.sr_cluster_atr * a
                zones = build_sr_zones(all_swings, i, strategy.sr_window,
                                       cluster_dist, strategy.sr_min_touches)
                proximity = strategy.sr_proximity_atr * a
                zone = find_nearest_zone(bar_c, zones, proximity)

            signal, sig_type = 0, ""
            sl_price = 0.0  # 自定义止损位

            # ── Pattern 1: Pin Bar ──
            if signal == 0 and strategy.enable_pin_bar and zone:
                p = detect_pin_bar(bar_o, bar_h, bar_l, bar_c, zone["price"], a, strategy)
                if p == 1 and is_uptrend:
                    signal, sig_type, sl_price = 1, "pin_bar", bar_l - contract.tick_size
                elif p == -1 and is_downtrend:
                    signal, sig_type, sl_price = -1, "pin_bar", bar_h + contract.tick_size

            # ── Pattern 2: Engulfing ──
            if signal == 0 and strategy.enable_engulfing and zone:
                e = detect_engulfing(open_arr[i-1], close_arr[i-1],
                                     bar_o, bar_h, bar_l, bar_c, zone["price"], a, strategy)
                if e == 1 and is_uptrend:
                    signal, sig_type = 1, "engulfing"
                    sl_price = min(low_arr[i-1], bar_l) - contract.tick_size
                elif e == -1 and is_downtrend:
                    signal, sig_type = -1, "engulfing"
                    sl_price = max(high_arr[i-1], bar_h) + contract.tick_size

            # ── Pattern 3: Inside Bar Breakout ──
            if signal == 0 and strategy.enable_inside_bar and zone:
                ib = detect_inside_bar(high_arr[i-1], low_arr[i-1], bar_h, bar_l,
                                       bar_c, zone["price"], a, strategy)
                if ib == 1 and is_uptrend and bar_c > high_arr[i-1]:
                    signal, sig_type = 1, "inside_bar"
                    sl_price = low_arr[i-1] - contract.tick_size
                elif ib == -1 and is_downtrend and bar_c < low_arr[i-1]:
                    signal, sig_type = -1, "inside_bar"
                    sl_price = high_arr[i-1] + contract.tick_size

            # ── Pattern 4: Order Block ──
            # MTF模式下也要求在zone附近
            if signal == 0 and strategy.enable_order_block and (zone or not use_mtf):
                ob = find_order_blocks(open_arr, high_arr, low_arr, close_arr,
                                       atr_arr, i, 50, strategy)
                if ob is not None:
                    ob_prox = strategy.sr_proximity_atr * a
                    if ob["type"] == 1 and is_uptrend and abs(bar_c - ob["mid"]) < ob_prox:
                        signal, sig_type = 1, "order_block"
                        sl_price = ob["low"] - contract.tick_size
                    elif ob["type"] == -1 and is_downtrend and abs(bar_c - ob["mid"]) < ob_prox:
                        signal, sig_type = -1, "order_block"
                        sl_price = ob["high"] + contract.tick_size

            # ── Pattern 5: Fair Value Gap ──
            # MTF模式下也要求在zone附近
            if signal == 0 and strategy.enable_fvg and (zone or not use_mtf):
                fvg = find_fvg(high_arr, low_arr, close_arr, atr_arr, i, strategy)
                if fvg is not None:
                    if fvg["type"] == 1 and is_uptrend:
                        signal, sig_type = 1, "fvg"
                        sl_price = fvg["bottom"] - contract.tick_size
                    elif fvg["type"] == -1 and is_downtrend:
                        signal, sig_type = -1, "fvg"
                        sl_price = fvg["top"] + contract.tick_size

            # ── Pattern 6: Break-Retest ──
            if signal == 0 and strategy.enable_break_retest and zones:
                br = detect_break_retest(close_arr, high_arr, low_arr, atr_arr, i, zones, strategy)
                if br is not None:
                    if br["type"] == 1 and is_uptrend:
                        signal, sig_type = 1, "break_retest"
                        sl_price = bar_l - contract.tick_size
                    elif br["type"] == -1 and is_downtrend:
                        signal, sig_type = -1, "break_retest"
                        sl_price = bar_h + contract.tick_size

            # ── 建仓 ──
            if signal != 0:
                entry_price = bar_c
                min_sl = strategy.min_stop_atr * a

                if signal == 1:
                    sl = min(sl_price, entry_price - min_sl)
                    risk = entry_price - sl
                    if risk <= 0:
                        equity[i] = capital
                        continue
                    tp = entry_price + strategy.rr_ratio * risk
                    pos = Position(direction=1, entry_price=entry_price, entry_bar=i,
                                   entry_time=bar_time, stop_loss=sl, take_profit=tp,
                                   risk=risk, highest_since_entry=bar_h,
                                   lowest_since_entry=bar_l, signal_type=sig_type)
                else:
                    sl = max(sl_price, entry_price + min_sl)
                    risk = sl - entry_price
                    if risk <= 0:
                        equity[i] = capital
                        continue
                    tp = entry_price - strategy.rr_ratio * risk
                    pos = Position(direction=-1, entry_price=entry_price, entry_bar=i,
                                   entry_time=bar_time, stop_loss=sl, take_profit=tp,
                                   risk=risk, highest_since_entry=bar_h,
                                   lowest_since_entry=bar_l, signal_type=sig_type)

        equity[i] = capital
        if pos.direction == 1:
            equity[i] += (bar_c - pos.entry_price) * contract.multiplier
        elif pos.direction == -1:
            equity[i] += (pos.entry_price - bar_c) * contract.multiplier

    equity_df = pd.DataFrame({
        "datetime": df["datetime"].values,
        "trading_day": df["trading_day"].values,
        "equity": pd.Series(equity).ffill().values,
    })
    return trades, equity_df


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 绩效
# ═══════════════════════════════════════════════════════════════════════════════

def calc_metrics(trades, equity_df, initial_capital):
    if not trades:
        return {"total_trades": 0}
    pnls = np.array([t.pnl for t in trades])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    tt = len(trades)
    wc = len(wins)
    wr = wc / tt
    aw = np.mean(wins) if len(wins) > 0 else 0
    al = np.mean(losses) if len(losses) > 0 else 0
    plr = abs(aw / al) if al != 0 else float("inf")
    gp = np.sum(wins) if len(wins) > 0 else 0
    gl = abs(np.sum(losses)) if len(losses) > 0 else 0
    pf = gp / gl if gl > 0 else float("inf")
    eq = equity_df["equity"].values
    valid = eq[~np.isnan(eq)]
    pk = np.maximum.accumulate(valid)
    dd = pk - valid
    mdd = np.max(dd) if len(dd) > 0 else 0
    td = equity_df["trading_day"].nunique()
    de = equity_df.groupby("trading_day")["equity"].last()
    dr = de.pct_change().dropna()
    sr = np.sqrt(252) * dr.mean() / dr.std() if len(dr) > 1 and dr.std() > 0 else 0
    exit_reasons, signal_types = {}, {}
    for t in trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1
        signal_types[t.signal_type] = signal_types.get(t.signal_type, 0) + 1
    lt = [t for t in trades if t.direction == 1]
    st = [t for t in trades if t.direction == -1]
    return {
        "total_trades": tt, "win_count": wc, "loss_count": len(losses),
        "win_rate": wr, "avg_win": aw, "avg_loss": al,
        "profit_loss_ratio": plr, "profit_factor": pf,
        "total_pnl": np.sum(pnls), "avg_pnl": np.mean(pnls),
        "max_drawdown": mdd, "max_drawdown_pct": mdd / initial_capital * 100,
        "avg_bars_held": np.mean([t.bars_held for t in trades]),
        "trading_days": td, "avg_trades_per_day": tt / td if td > 0 else 0,
        "sharpe_ratio": sr, "exit_reasons": exit_reasons,
        "signal_types": signal_types,
        "long_trades": len(lt), "short_trades": len(st),
        "long_pnl": sum(t.pnl for t in lt), "short_pnl": sum(t.pnl for t in st),
        "final_capital": equity_df["equity"].iloc[-1],
    }


def print_report(metrics, contract, strategy):
    print(f"\n{'=' * 60}")
    print(f"  {contract.name} ({contract.symbol})")
    print(f"{'=' * 60}")
    if metrics["total_trades"] == 0:
        print("  无交易记录")
        return
    m = metrics
    print(f"  盈亏: {m['total_pnl']:>+,.0f} | 交易: {m['total_trades']} | "
          f"胜率: {m['win_rate']*100:.1f}% | 盈亏比: {m['profit_loss_ratio']:.2f} | "
          f"PF: {m['profit_factor']:.2f} | Sharpe: {m['sharpe_ratio']:.2f}")
    print(f"  平均盈利: {m['avg_win']:.0f} | 平均亏损: {m['avg_loss']:.0f} | "
          f"最大回撤: {m['max_drawdown']:.0f} ({m['max_drawdown_pct']:.1f}%)")
    print(f"  日均: {m['avg_trades_per_day']:.1f}笔 | 持仓: {m['avg_bars_held']:.1f}bar | "
          f"多/空: {m['long_trades']}/{m['short_trades']}")
    print(f"  信号: {m['signal_types']}")
    print(f"  出场: {m['exit_reasons']}")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. 品种池（保证金 < 10000 RMB）
# ═══════════════════════════════════════════════════════════════════════════════

CONTRACTS = [
    ContractConfig("KQ.m@CZCE.MA", "甲醇", 10, 1, 10, 2, 0.09, 1),
    ContractConfig("KQ.m@CZCE.FG", "玻璃", 20, 1, 20, 3, 0.09, 1),
    ContractConfig("KQ.m@CZCE.SA", "纯碱", 20, 1, 20, 3.5, 0.09, 1),
    ContractConfig("KQ.m@CZCE.TA", "PTA", 5, 2, 10, 3, 0.09, 1),
    ContractConfig("KQ.m@CZCE.RM", "菜粕", 10, 1, 10, 1.5, 0.08, 1),
    ContractConfig("KQ.m@CZCE.UR", "尿素", 20, 1, 20, 5, 0.07, 1),
    ContractConfig("KQ.m@CZCE.OI", "菜油", 10, 1, 10, 2, 0.09, 1),
    ContractConfig("KQ.m@CZCE.SR", "白糖", 10, 1, 10, 3, 0.09, 1),
    ContractConfig("KQ.m@CZCE.CF", "棉花", 5, 5, 25, 4.3, 0.09, 1),
    ContractConfig("KQ.m@DCE.pp", "PP", 5, 1, 5, 1, 0.09, 1),
    ContractConfig("KQ.m@DCE.m", "豆粕", 10, 1, 10, 1.5, 0.08, 1),
    ContractConfig("KQ.m@DCE.v", "PVC", 5, 5, 25, 1, 0.08, 1),
    ContractConfig("KQ.m@DCE.l", "塑料", 5, 5, 25, 1, 0.08, 1),
    ContractConfig("KQ.m@DCE.c", "玉米", 10, 1, 10, 1.2, 0.08, 1),
    ContractConfig("KQ.m@DCE.eg", "乙二醇", 10, 1, 10, 3, 0.09, 1),
    ContractConfig("KQ.m@SHFE.rb", "螺纹钢", 10, 1, 10, 4, 0.10, 1),
    ContractConfig("KQ.m@SHFE.fu", "燃油", 10, 1, 10, 2, 0.10, 1),
    ContractConfig("KQ.m@SHFE.ru", "橡胶", 10, 5, 50, 3, 0.10, 1),
    ContractConfig("KQ.m@SHFE.bu", "沥青", 10, 1, 10, 2, 0.10, 1),
    ContractConfig("KQ.m@SHFE.sp", "纸浆", 10, 2, 20, 2, 0.10, 1),
]


# ═══════════════════════════════════════════════════════════════════════════════
# 9. 逐品种参数优化
# ═══════════════════════════════════════════════════════════════════════════════

PARAM_GRID = {
    "rr_ratio": [2.0, 2.5, 3.0],
    "min_stop_atr": [0.8, 1.0, 1.5],
    "htf_trend_sma_period": [15, 20, 30],
    "mtf_sr_proximity_atr": [0.5, 0.8, 1.0],
    "mtf_sr_cluster_atr": [1.0, 1.5, 2.0],
}


def optimize_single(contract, base_cfg=None, verbose=False):
    """对单品种网格搜索最优参数，返回 (best_cfg, best_metrics)。"""
    try:
        df = load_data(contract.symbol)
    except (FileNotFoundError, Exception):
        return None, None

    if base_cfg is None:
        base_cfg = StrategyConfig()
    if len(df) < base_cfg.warmup_bars + 50:
        return None, None

    df = assign_trading_day(df)

    keys = list(PARAM_GRID.keys())
    vals = list(PARAM_GRID.values())
    combos = list(itertools.product(*vals))

    best_pf, best_cfg, best_metrics = 0, None, None
    total = len(combos)

    # 预计算MTF数据（1h/15m只加载一次）
    # 不同combo可能有不同的htf_trend_sma_period和mtf_sr参数，
    # 所以按参数组合缓存mtf_data
    mtf_cache = {}

    for idx, combo in enumerate(combos):
        cfg = StrategyConfig()
        for k, v in zip(keys, combo):
            setattr(cfg, k, v)

        # MTF缓存key：影响mtf_data的参数
        mtf_key = (cfg.htf_trend_sma_period, cfg.mtf_sr_swing_lookback,
                   cfg.mtf_sr_window, cfg.mtf_sr_cluster_atr, cfg.mtf_sr_min_touches)
        if mtf_key not in mtf_cache:
            try:
                mtf_cache[mtf_key] = prepare_mtf_data(contract.symbol, df, cfg)
            except (FileNotFoundError, Exception):
                mtf_cache[mtf_key] = None
        mtf_data = mtf_cache[mtf_key]

        dfx = compute_base_data(df.copy(), cfg)
        trades, eq_df = run_backtest(dfx, contract, cfg, mtf_data=mtf_data)
        m = calc_metrics(trades, eq_df, cfg.initial_capital)
        if m["total_trades"] < 5:
            continue
        score = m["profit_factor"] if m["profit_factor"] != float("inf") else 10
        if score > best_pf:
            best_pf = score
            best_cfg = cfg
            best_metrics = m

    if verbose:
        if best_metrics:
            print(f"  {contract.name:<6s}: PF={best_pf:.2f}, "
                  f"trades={best_metrics['total_trades']}, "
                  f"WR={best_metrics['win_rate']*100:.1f}%, "
                  f"PnL={best_metrics['total_pnl']:+.0f}", flush=True)
        else:
            print(f"  {contract.name:<6s}: 无有效参数组合", flush=True)
    return best_cfg, best_metrics


# ═══════════════════════════════════════════════════════════════════════════════
# 10. 组合运行
# ═══════════════════════════════════════════════════════════════════════════════

TIMEFRAMES = ["1h", "15m", "5m"]


def download_all():
    from data_manager import DataManager
    from tq_client import TqClient
    dm = DataManager()
    for c in CONTRACTS:
        print(f"\n下载 {c.name} ({c.symbol})...")
        for tf in TIMEFRAMES:
            try:
                with TqClient() as client:
                    df = dm.get_kline(c.symbol, DURATION_MAP[tf], client=client,
                                      min_bars=999999)
                print(f"  {tf}: {len(df)} 条")
            except Exception as e:
                print(f"  {tf} 失败: {e}")


def load_data(symbol, duration_seconds=300):
    from data_manager import DataManager
    dm = DataManager()
    df = dm.get_kline(symbol, duration_seconds)
    if df.empty:
        # 本地无缓存，自动拉取
        from tq_client import TqClient
        with TqClient() as client:
            df = dm.get_kline(symbol, duration_seconds, client=client,
                              min_bars=999999)
    if df.empty:
        raise FileNotFoundError(f"无数据: {symbol} {duration_seconds}s")
    # tqsdk返回的datetime为UTC，转为北京时间（UTC+8）
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(
        "Asia/Shanghai").dt.tz_localize(None)
    return df


def run_portfolio(optimize=False, download=False, contracts=None):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    if contracts is None:
        contracts = CONTRACTS
    if download:
        download_all()

    print("\n" + "=" * 70)
    print("  多品种价格行为剥头皮" + ("（参数优化模式）" if optimize else ""))
    print("=" * 70)

    all_trades = []
    symbol_results = []
    symbol_configs = {}

    for contract in contracts:
        if optimize:
            cfg, m = optimize_single(contract, verbose=True)
            if cfg is None:
                print(f"  {contract.name}: 无数据或优化失败")
                continue
            symbol_configs[contract.symbol] = cfg
        else:
            try:
                df = load_data(contract.symbol)
            except FileNotFoundError:
                continue
            cfg = StrategyConfig()
            if len(df) < cfg.warmup_bars + 50:
                continue
            df = compute_base_data(df, cfg)
            df = assign_trading_day(df)
            try:
                mtf_data = prepare_mtf_data(contract.symbol, df, cfg)
            except (FileNotFoundError, Exception):
                mtf_data = None
            trades, eq_df = run_backtest(df, contract, cfg, mtf_data=mtf_data)
            m = calc_metrics(trades, eq_df, cfg.initial_capital)
            for t in trades:
                all_trades.append((contract.name, t))
            symbol_results.append({"name": contract.name, "metrics": m, "config": cfg})
            if m["total_trades"] > 0:
                print(f"  {contract.name:<6s} | 交易{m['total_trades']:>3d} | "
                      f"胜率{m['win_rate']*100:>5.1f}% | 盈亏比{m['profit_loss_ratio']:>5.2f} | "
                      f"PF{m['profit_factor']:>5.2f} | PnL{m['total_pnl']:>+8.0f} | "
                      f"信号: {m['signal_types']}")
            else:
                print(f"  {contract.name:<6s} | 无交易")
            continue

        # optimize模式需要重新跑回测来收集trades
        try:
            df = load_data(contract.symbol)
        except FileNotFoundError:
            continue
        df = compute_base_data(df, cfg)
        df = assign_trading_day(df)
        try:
            mtf_data = prepare_mtf_data(contract.symbol, df, cfg)
        except (FileNotFoundError, Exception):
            mtf_data = None
        trades, eq_df = run_backtest(df, contract, cfg, mtf_data=mtf_data)
        m = calc_metrics(trades, eq_df, cfg.initial_capital)
        for t in trades:
            all_trades.append((contract.name, t))
        symbol_results.append({"name": contract.name, "metrics": m, "config": cfg})
        if m["total_trades"] > 0:
            print(f"  {contract.name:<6s} | 交易{m['total_trades']:>3d} | "
                  f"胜率{m['win_rate']*100:>5.1f}% | 盈亏比{m['profit_loss_ratio']:>5.2f} | "
                  f"PF{m['profit_factor']:>5.2f} | PnL{m['total_pnl']:>+8.0f}")

    if not all_trades:
        print("  无交易")
        return

    # 汇总
    all_pnls = np.array([t.pnl for _, t in all_trades])
    wins = all_pnls[all_pnls > 0]
    losses = all_pnls[all_pnls <= 0]
    tt = len(all_pnls)
    wr = len(wins) / tt if tt > 0 else 0
    aw = np.mean(wins) if len(wins) else 0
    al = np.mean(losses) if len(losses) else 0
    plr = abs(aw / al) if al != 0 else float("inf")
    gp = np.sum(wins) if len(wins) else 0
    gl = abs(np.sum(losses)) if len(losses) else 0
    pf = gp / gl if gl > 0 else float("inf")
    td = max((r["metrics"].get("trading_days", 0) for r in symbol_results
              if r["metrics"]["total_trades"] > 0), default=1)
    sig_types, exit_reasons = {}, {}
    for _, t in all_trades:
        sig_types[t.signal_type] = sig_types.get(t.signal_type, 0) + 1
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # 只选PF > 1的品种
    good = [r for r in symbol_results
            if r["metrics"]["total_trades"] >= 5 and r["metrics"]["profit_factor"] > 1.0]
    good_pnl = sum(r["metrics"]["total_pnl"] for r in good)
    good_trades = sum(r["metrics"]["total_trades"] for r in good)

    print(f"\n{'=' * 70}")
    print(f"  组合汇总（全部 {len(symbol_results)} 品种）")
    print(f"{'=' * 70}")
    print(f"  交易: {tt} | 日均: {tt/td:.1f} | 总PnL: {np.sum(all_pnls):+,.0f}")
    print(f"  胜率: {wr*100:.1f}% | 盈亏比: {plr:.2f} | PF: {pf:.2f}")
    print(f"  平均盈利: {aw:.0f} | 平均亏损: {al:.0f}")
    print(f"  信号: {sig_types}")
    print(f"  出场: {exit_reasons}")

    if good:
        print(f"\n  {'─' * 50}")
        print(f"  精选品种 (PF>1.0): {[r['name'] for r in good]}")
        print(f"  精选PnL: {good_pnl:+,.0f} | 精选交易: {good_trades}")
    print(f"{'=' * 70}")

    # CSV
    records = []
    for sn, t in all_trades:
        records.append({
            "品种": sn, "入场时间": t.entry_time,
            "方向": "多" if t.direction == 1 else "空",
            "信号": t.signal_type, "入场价": t.entry_price,
            "止损": round(t.stop_loss, 2), "止盈": round(t.take_profit, 2),
            "出场时间": t.exit_time, "出场价": round(t.exit_price, 2),
            "出场原因": t.exit_reason, "持仓K线": t.bars_held,
            "盈亏": round(t.pnl, 2),
        })
    pd.DataFrame(records).to_csv(
        Path(__file__).parent / "portfolio_trades.csv",
        index=False, encoding="utf-8-sig")
    print(f"\n  交易明细: portfolio_trades.csv")

    # 资金曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import platform
        if platform.system() == "Darwin":
            plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "STHeiti"]
        else:
            plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        sorted_t = sorted(all_trades, key=lambda x: x[1].exit_time)
        cum = np.cumsum([t.pnl for _, t in sorted_t])
        eq = StrategyConfig().initial_capital + cum
        fig, ax = plt.subplots(figsize=(16, 6))
        ax.plot([t.exit_time for _, t in sorted_t], eq, color="#2196F3", lw=1.2)
        ax.set_title(f"组合资金曲线 ({len(symbol_results)}品种)", fontsize=13)
        ax.set_ylabel("资金 (RMB)")
        ax.grid(True, alpha=0.3)
        plt.savefig(str(Path(__file__).parent / "portfolio_equity.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  资金曲线: portfolio_equity.png")
    except Exception:
        pass

    return symbol_results


# ═══════════════════════════════════════════════════════════════════════════════
# 11. 优化后最佳参数（持久化）
# ═══════════════════════════════════════════════════════════════════════════════

OPTIMIZED_PARAMS = {
    "KQ.m@CZCE.MA": {"rr_ratio": 2.0, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@CZCE.FG": {"rr_ratio": 2.0, "min_stop_atr": 0.8, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@CZCE.RM": {"rr_ratio": 2.5, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@CZCE.UR": {"rr_ratio": 2.0, "min_stop_atr": 0.8, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@CZCE.OI": {"rr_ratio": 2.0, "min_stop_atr": 0.8, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@CZCE.SR": {"rr_ratio": 2.5, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@DCE.pp": {"rr_ratio": 2.0, "min_stop_atr": 0.8, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@DCE.m": {"rr_ratio": 2.0, "min_stop_atr": 1.0, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@DCE.v": {"rr_ratio": 2.0, "min_stop_atr": 0.8, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@DCE.l": {"rr_ratio": 2.5, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@DCE.c": {"rr_ratio": 2.0, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@DCE.eg": {"rr_ratio": 2.0, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@SHFE.ru": {"rr_ratio": 2.5, "min_stop_atr": 1.0, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@SHFE.bu": {"rr_ratio": 2.0, "min_stop_atr": 0.8, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
    "KQ.m@SHFE.sp": {"rr_ratio": 2.5, "min_stop_atr": 1.5, "htf_trend_sma_period": 20, "mtf_sr_proximity_atr": 0.8, "mtf_sr_cluster_atr": 1.5},
}

# 精选品种：优化后PF > 1.0的16个品种
REFINED_CONTRACTS = [c for c in CONTRACTS if c.symbol in OPTIMIZED_PARAMS]


def run_refined():
    """使用优化后的参数运行精选品种组合。"""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    print("\n" + "=" * 70)
    print("  精选组合（16品种 × 独立优化参数）")
    print("=" * 70)

    all_trades = []
    symbol_results = []

    for contract in REFINED_CONTRACTS:
        try:
            df = load_data(contract.symbol)
        except FileNotFoundError:
            continue
        params = OPTIMIZED_PARAMS[contract.symbol]
        cfg = StrategyConfig(**params)
        if len(df) < cfg.warmup_bars + 50:
            continue
        df = compute_base_data(df, cfg)
        df = assign_trading_day(df)
        try:
            mtf_data = prepare_mtf_data(contract.symbol, df, cfg)
        except (FileNotFoundError, Exception):
            mtf_data = None
        trades, eq_df = run_backtest(df, contract, cfg, mtf_data=mtf_data)
        m = calc_metrics(trades, eq_df, cfg.initial_capital)
        for t in trades:
            all_trades.append((contract.name, t))
        symbol_results.append({"name": contract.name, "metrics": m, "config": cfg})
        if m["total_trades"] > 0:
            print(f"  {contract.name:<6s} | 交易{m['total_trades']:>3d} | "
                  f"胜率{m['win_rate']*100:>5.1f}% | 盈亏比{m['profit_loss_ratio']:>5.2f} | "
                  f"PF{m['profit_factor']:>5.2f} | PnL{m['total_pnl']:>+8.0f} | "
                  f"信号: {m['signal_types']}", flush=True)

    if not all_trades:
        print("  无交易")
        return

    all_pnls = np.array([t.pnl for _, t in all_trades])
    wins = all_pnls[all_pnls > 0]
    losses = all_pnls[all_pnls <= 0]
    tt = len(all_pnls)
    wr = len(wins) / tt if tt > 0 else 0
    aw = np.mean(wins) if len(wins) else 0
    al = np.mean(losses) if len(losses) else 0
    plr = abs(aw / al) if al != 0 else float("inf")
    gp = np.sum(wins) if len(wins) else 0
    gl = abs(np.sum(losses)) if len(losses) else 0
    pf = gp / gl if gl > 0 else float("inf")
    td = max((r["metrics"].get("trading_days", 0) for r in symbol_results
              if r["metrics"]["total_trades"] > 0), default=1)

    sig_types, exit_reasons = {}, {}
    for _, t in all_trades:
        sig_types[t.signal_type] = sig_types.get(t.signal_type, 0) + 1
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    print(f"\n{'=' * 70}")
    print(f"  精选组合汇总（{len(symbol_results)} 品种）")
    print(f"{'=' * 70}")
    print(f"  交易: {tt} | 日均: {tt/td:.1f} | 总PnL: {np.sum(all_pnls):+,.0f}")
    print(f"  胜率: {wr*100:.1f}% | 盈亏比: {plr:.2f} | PF: {pf:.2f}")
    print(f"  平均盈利: {aw:.0f} | 平均亏损: {al:.0f}")
    print(f"  最大单笔盈利: {np.max(all_pnls):.0f} | 最大单笔亏损: {np.min(all_pnls):.0f}")
    print(f"  信号: {sig_types}")
    print(f"  出场: {exit_reasons}")
    print(f"{'=' * 70}")

    # CSV
    records = []
    for sn, t in all_trades:
        records.append({
            "品种": sn, "入场时间": t.entry_time,
            "方向": "多" if t.direction == 1 else "空",
            "信号": t.signal_type, "入场价": t.entry_price,
            "止损": round(t.stop_loss, 2), "止盈": round(t.take_profit, 2),
            "出场时间": t.exit_time, "出场价": round(t.exit_price, 2),
            "出场原因": t.exit_reason, "持仓K线": t.bars_held,
            "盈亏": round(t.pnl, 2),
        })
    pd.DataFrame(records).to_csv(
        Path(__file__).parent / "portfolio_trades.csv",
        index=False, encoding="utf-8-sig")
    print(f"\n  交易明细: portfolio_trades.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import platform
        if platform.system() == "Darwin":
            plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "STHeiti"]
        else:
            plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        sorted_t = sorted(all_trades, key=lambda x: x[1].exit_time)
        cum = np.cumsum([t.pnl for _, t in sorted_t])
        eq = StrategyConfig().initial_capital + cum
        fig, ax = plt.subplots(figsize=(16, 6))
        ax.plot([t.exit_time for _, t in sorted_t], eq, color="#2196F3", lw=1.2)
        ax.axhline(StrategyConfig().initial_capital, color="gray", ls="--", alpha=0.5)
        ax.set_title(f"精选组合资金曲线 ({len(symbol_results)}品种, 独立优化)", fontsize=13)
        ax.set_ylabel("资金 (RMB)")
        ax.grid(True, alpha=0.3)
        pk = np.maximum.accumulate(eq)
        dd = pk - eq
        mdd = np.max(dd)
        mdd_pct = mdd / StrategyConfig().initial_capital * 100
        ax.text(0.02, 0.95, f"总PnL: {np.sum(all_pnls):+,.0f}  PF: {pf:.2f}  WR: {wr*100:.1f}%  MaxDD: {mdd:,.0f} ({mdd_pct:.1f}%)",
                transform=ax.transAxes, fontsize=10, va="top",
                bbox=dict(boxstyle="round", fc="wheat", alpha=0.8))
        plt.savefig(str(Path(__file__).parent / "portfolio_equity.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  资金曲线: portfolio_equity.png")
    except Exception:
        pass

    return symbol_results


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    args = sys.argv[1:]

    if "--download" in args:
        download_all()
    elif "--optimize" in args:
        run_portfolio(optimize=True)
    elif "--portfolio" in args:
        run_portfolio()
    elif "--refined" in args:
        run_refined()
    elif "--full" in args:
        run_portfolio(optimize=True, download=True)
    else:
        # 单品种默认甲醇
        logging.basicConfig(level=logging.INFO)
        contract = ContractConfig()
        cfg = StrategyConfig()
        df = load_data(contract.symbol)
        df = compute_base_data(df, cfg)
        df = assign_trading_day(df)
        try:
            mtf_data = prepare_mtf_data(contract.symbol, df, cfg)
        except (FileNotFoundError, Exception):
            mtf_data = None
        trades, eq_df = run_backtest(df, contract, cfg, mtf_data=mtf_data)
        m = calc_metrics(trades, eq_df, cfg.initial_capital)
        print_report(m, contract, cfg)
