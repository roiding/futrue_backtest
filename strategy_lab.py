"""多策略日内期货回测框架。

5种策略 × 20品种穷举优化，输出PF矩阵，找出哪些策略在哪些品种上有效。

策略列表：
1. ORB  - 开盘区间突破
2. VSQ  - 波动率收缩突破
3. VBO  - 成交量突破
4. SMO  - 日内时段动量（夜盘→白盘延续）
5. MRV  - 均值回归
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scalping_strategy import (
    ContractConfig, CONTRACTS, load_data, assign_trading_day,
    get_session_end_times, sma, atr_calc, Trade, Position, calc_metrics,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Bollinger Bands 工具
# ═══════════════════════════════════════════════════════════════════════════════

def bollinger_bands(close: np.ndarray, period: int, std_mult: float):
    """返回 (mid, upper, lower, bandwidth) 四个数组。"""
    mid = sma(close, period)
    n = len(close)
    std = np.full(n, np.nan, dtype=np.float64)
    for i in range(period - 1, n):
        std[i] = np.std(close[i - period + 1:i + 1], ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    bandwidth = (upper - lower) / np.where(mid > 0, mid, np.nan)
    return mid, upper, lower, bandwidth


# ═══════════════════════════════════════════════════════════════════════════════
# 2. 通用回测引擎
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest_generic(df, contract, params, signal_func):
    """通用回测引擎。

    signal_func(i, ctx) -> (signal, sl_price, sig_type) or (0, 0.0, "")
        signal: 1=做多, -1=做空, 0=无信号
        sl_price: 止损价
        sig_type: 信号类型名称

    params dict 必须包含:
        rr_ratio, min_stop_atr, trail_activate_r, trail_distance_r,
        max_hold_bars, close_buffer_minutes, initial_capital, daily_max_loss
    """
    trades = []
    pos = Position()
    capital = params.get("initial_capital", 50000)
    daily_pnl = 0.0
    current_trading_day = None
    daily_loss_triggered = False

    cost_per_trade = (contract.commission_per_trade * 2 +
                      contract.slippage_ticks * contract.tick_value * 2)

    rr_ratio = params.get("rr_ratio", 2.0)
    min_stop_atr = params.get("min_stop_atr", 1.0)
    trail_activate_r = params.get("trail_activate_r", 1.5)
    trail_distance_r = params.get("trail_distance_r", 1.0)
    max_hold_bars = params.get("max_hold_bars", 80)
    close_buffer_minutes = params.get("close_buffer_minutes", 15)
    daily_max_loss = params.get("daily_max_loss", 500)

    n = len(df)
    dt_arr = df["datetime"].values
    open_arr = df["open"].values.astype(np.float64)
    high_arr = df["high"].values.astype(np.float64)
    low_arr = df["low"].values.astype(np.float64)
    close_arr = df["close"].values.astype(np.float64)
    vol_arr = df["volume"].values.astype(np.float64)
    tday_arr = df["trading_day"].values

    atr_period = params.get("atr_period", 14)
    atr_arr = atr_calc(high_arr, low_arr, close_arr, atr_period)

    equity = np.full(n, np.nan)
    equity[0] = capital
    session_ends = get_session_end_times(df)

    # 构建 context 供 signal_func 使用
    ctx = {
        "open": open_arr, "high": high_arr, "low": low_arr,
        "close": close_arr, "volume": vol_arr, "atr": atr_arr,
        "datetime": dt_arr, "trading_day": tday_arr,
        "params": params, "contract": contract,
        "df": df,
    }

    # 预计算策略可能需要的指标
    # SMA
    sma_period = params.get("trend_sma_period", 50)
    ctx["trend_sma"] = sma(close_arr, sma_period)

    # Volume MA
    vol_ma_period = params.get("vol_ma_period", 20)
    ctx["vol_ma"] = sma(vol_arr, vol_ma_period)

    # Bollinger Bands
    bb_period = params.get("bb_period", 20)
    bb_std = params.get("bb_std", 2.0)
    bb_mid, bb_upper, bb_lower, bb_bw = bollinger_bands(close_arr, bb_period, bb_std)
    ctx["bb_mid"] = bb_mid
    ctx["bb_upper"] = bb_upper
    ctx["bb_lower"] = bb_lower
    ctx["bb_bandwidth"] = bb_bw

    # BB bandwidth percentile（用于 VSQ）
    squeeze_lookback = params.get("squeeze_lookback", 50)
    bb_bw_pctile = np.full(n, np.nan, dtype=np.float64)
    for i in range(squeeze_lookback - 1, n):
        window = bb_bw[i - squeeze_lookback + 1:i + 1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            bb_bw_pctile[i] = np.sum(valid < bb_bw[i]) / len(valid) * 100
    ctx["bb_bw_pctile"] = bb_bw_pctile

    # 每日状态跟踪（供 ORB / SMO 等使用）
    ctx["daily_traded"] = {}  # trading_day -> bool
    ctx["daily_orb"] = {}     # trading_day -> {"high": x, "low": x, "ready": bool, "bar_count": 0}
    ctx["daily_night_dir"] = {}  # trading_day -> 1/-1/0

    # 预计算夜盘方向（SMO策略需要）
    _precompute_night_direction(ctx, params)

    # 预计算每日开盘区间（ORB策略需要）
    _precompute_orb_ranges(ctx, params)

    warmup = max(atr_period, bb_period, vol_ma_period, sma_period,
                 squeeze_lookback, params.get("price_lookback", 20)) + 5

    for i in range(n):
        bar_time = pd.Timestamp(dt_arr[i])
        bar_h, bar_l, bar_c = high_arr[i], low_arr[i], close_arr[i]
        a = atr_arr[i]
        tday = tday_arr[i]

        if tday != current_trading_day:
            current_trading_day = tday
            daily_pnl = 0.0
            daily_loss_triggered = False

        if i < warmup or np.isnan(a):
            equity[i] = capital
            continue

        session_end = session_ends.get(tday)
        near_close = (session_end is not None and
                      (session_end - bar_time).total_seconds() / 60 <= close_buffer_minutes)

        # ═════ 出场逻辑 ═════
        if pos.direction != 0:
            bars_held = i - pos.entry_bar
            if pos.direction == 1:
                pos.highest_since_entry = max(pos.highest_since_entry, bar_h)
            else:
                pos.lowest_since_entry = min(pos.lowest_since_entry, bar_l)

            exit_price = 0.0
            exit_reason = ""

            if pos.direction == 1:
                if bar_l <= pos.stop_loss:
                    exit_price, exit_reason = pos.stop_loss, "止损"
                elif bar_h >= pos.take_profit:
                    exit_price, exit_reason = pos.take_profit, "止盈"
            else:
                if bar_h >= pos.stop_loss:
                    exit_price, exit_reason = pos.stop_loss, "止损"
                elif bar_l <= pos.take_profit:
                    exit_price, exit_reason = pos.take_profit, "止盈"

            # 移动止损
            if not exit_reason and pos.risk > 0 and trail_activate_r > 0:
                if pos.direction == 1:
                    float_r = (pos.highest_since_entry - pos.entry_price) / pos.risk
                    if float_r >= trail_activate_r:
                        ts = pos.highest_since_entry - trail_distance_r * pos.risk
                        ts = max(ts, pos.entry_price)
                        if bar_l <= ts:
                            exit_price, exit_reason = ts, "移动止损"
                else:
                    float_r = (pos.entry_price - pos.lowest_since_entry) / pos.risk
                    if float_r >= trail_activate_r:
                        ts = pos.lowest_since_entry + trail_distance_r * pos.risk
                        ts = min(ts, pos.entry_price)
                        if bar_h >= ts:
                            exit_price, exit_reason = ts, "移动止损"

            if not exit_reason and bars_held >= max_hold_bars:
                exit_price, exit_reason = bar_c, "超时平仓"
            if not exit_reason and session_end is not None and bar_time >= session_end:
                exit_price, exit_reason = bar_c, "收盘平仓"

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
                if daily_pnl <= -daily_max_loss:
                    daily_loss_triggered = True
                pos = Position()

        # ═════ 入场逻辑 ═════
        if pos.direction == 0 and not near_close and not daily_loss_triggered:
            signal, sl_price, sig_type = signal_func(i, ctx)

            if signal != 0:
                entry_price = bar_c
                min_sl = min_stop_atr * a

                if signal == 1:
                    sl = min(sl_price, entry_price - min_sl)
                    risk = entry_price - sl
                    if risk <= 0:
                        equity[i] = capital
                        continue
                    tp = entry_price + rr_ratio * risk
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
                    tp = entry_price - rr_ratio * risk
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
# 3. 预计算辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def _precompute_night_direction(ctx, params):
    """预计算每个交易日的夜盘方向（供SMO策略使用）。"""
    dt_arr = ctx["datetime"]
    tday_arr = ctx["trading_day"]
    open_arr = ctx["open"]
    close_arr = ctx["close"]
    n = len(dt_arr)
    night_dir = {}
    method = params.get("night_trend_method", "close_vs_open")

    # 收集每个交易日的夜盘bar
    day_night_bars = {}  # trading_day -> list of bar indices
    for i in range(n):
        t = pd.Timestamp(dt_arr[i])
        hour = t.hour
        is_night = hour >= 21 or hour < 3
        if is_night:
            td = tday_arr[i]
            if td not in day_night_bars:
                day_night_bars[td] = []
            day_night_bars[td].append(i)

    for td, bars in day_night_bars.items():
        if len(bars) < 2:
            night_dir[td] = 0
            continue
        first_bar = bars[0]
        last_bar = bars[-1]
        if method == "close_vs_open":
            if close_arr[last_bar] > open_arr[first_bar]:
                night_dir[td] = 1
            elif close_arr[last_bar] < open_arr[first_bar]:
                night_dir[td] = -1
            else:
                night_dir[td] = 0
        else:  # sma
            night_closes = close_arr[bars]
            avg = np.mean(night_closes)
            if close_arr[last_bar] > avg:
                night_dir[td] = 1
            elif close_arr[last_bar] < avg:
                night_dir[td] = -1
            else:
                night_dir[td] = 0

    ctx["daily_night_dir"] = night_dir


def _precompute_orb_ranges(ctx, params):
    """预计算每个交易日白盘（日盘）开盘区间。"""
    dt_arr = ctx["datetime"]
    tday_arr = ctx["trading_day"]
    high_arr = ctx["high"]
    low_arr = ctx["low"]
    n = len(dt_arr)
    orb_range_bars = params.get("orb_range_bars", 6)

    # 收集每个交易日的白盘bar（9:00-15:00）
    day_session_bars = {}
    for i in range(n):
        t = pd.Timestamp(dt_arr[i])
        hour = t.hour
        if 9 <= hour < 15:
            td = tday_arr[i]
            if td not in day_session_bars:
                day_session_bars[td] = []
            day_session_bars[td].append(i)

    orb_data = {}
    for td, bars in day_session_bars.items():
        if len(bars) < orb_range_bars:
            continue
        range_bars = bars[:orb_range_bars]
        orb_high = max(high_arr[b] for b in range_bars)
        orb_low = min(low_arr[b] for b in range_bars)
        orb_mid = (orb_high + orb_low) / 2
        # 区间形成完成的bar index
        ready_after = range_bars[-1]
        orb_data[td] = {
            "high": orb_high, "low": orb_low, "mid": orb_mid,
            "ready_after": ready_after,
        }

    ctx["daily_orb"] = orb_data


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 策略信号函数
# ═══════════════════════════════════════════════════════════════════════════════

def signal_orb(i, ctx):
    """策略1: 开盘区间突破 (Opening Range Breakout)。"""
    params = ctx["params"]
    tday = ctx["trading_day"][i]
    close = ctx["close"][i]
    atr_val = ctx["atr"][i]

    if np.isnan(atr_val) or atr_val == 0:
        return 0, 0.0, ""

    # 每日仅一次入场
    if ctx["daily_traded"].get(tday, False):
        return 0, 0.0, ""

    # 只在白盘交易（9:00-15:00）
    t = pd.Timestamp(ctx["datetime"][i])
    if not (9 <= t.hour < 15):
        return 0, 0.0, ""

    orb = ctx["daily_orb"].get(tday)
    if orb is None or i <= orb["ready_after"]:
        return 0, 0.0, ""

    orb_high = orb["high"]
    orb_low = orb["low"]
    orb_mid = orb["mid"]
    orb_width = orb_high - orb_low

    # 区间宽度过滤
    orb_atr_filter = params.get("orb_atr_filter", 0.5)
    if orb_width < orb_atr_filter * atr_val:
        return 0, 0.0, ""

    if close > orb_high:
        ctx["daily_traded"][tday] = True
        return 1, orb_mid, "ORB"
    elif close < orb_low:
        ctx["daily_traded"][tday] = True
        return -1, orb_mid, "ORB"

    return 0, 0.0, ""


def signal_vsq(i, ctx):
    """策略2: 波动率收缩突破 (Volatility Squeeze)。"""
    params = ctx["params"]
    close = ctx["close"][i]
    bb_upper = ctx["bb_upper"][i]
    bb_lower = ctx["bb_lower"][i]
    bb_mid = ctx["bb_mid"][i]
    pctile = ctx["bb_bw_pctile"][i]

    if any(np.isnan(v) for v in [bb_upper, bb_lower, bb_mid, pctile]):
        return 0, 0.0, ""

    squeeze_pctile = params.get("squeeze_pctile", 20)

    # 检查前一根bar是否处于squeeze状态
    if i < 1:
        return 0, 0.0, ""
    prev_pctile = ctx["bb_bw_pctile"][i - 1]
    if np.isnan(prev_pctile):
        return 0, 0.0, ""

    was_squeezed = prev_pctile <= squeeze_pctile
    now_expanding = pctile > squeeze_pctile

    if was_squeezed and now_expanding:
        if close > bb_upper:
            return 1, bb_mid, "VSQ"
        elif close < bb_lower:
            return -1, bb_mid, "VSQ"

    return 0, 0.0, ""


def signal_vbo(i, ctx):
    """策略3: 成交量突破 (Volume Breakout)。"""
    params = ctx["params"]
    close = ctx["close"][i]
    volume = ctx["volume"][i]
    vol_ma = ctx["vol_ma"][i]
    atr_val = ctx["atr"][i]

    if np.isnan(vol_ma) or vol_ma == 0 or np.isnan(atr_val):
        return 0, 0.0, ""

    vol_spike_ratio = params.get("vol_spike_ratio", 2.0)
    price_lookback = params.get("price_lookback", 20)

    if volume < vol_ma * vol_spike_ratio:
        return 0, 0.0, ""

    if i < price_lookback:
        return 0, 0.0, ""

    highest = np.max(ctx["high"][i - price_lookback:i])
    lowest = np.min(ctx["low"][i - price_lookback:i])
    min_stop = params["min_stop_atr"] * atr_val

    if close > highest:
        sl = close - min_stop
        return 1, sl, "VBO"
    elif close < lowest:
        sl = close + min_stop
        return -1, sl, "VBO"

    return 0, 0.0, ""


def signal_smo(i, ctx):
    """策略4: 日内时段动量 (Session Momentum)。"""
    params = ctx["params"]
    tday = ctx["trading_day"][i]
    close = ctx["close"][i]
    atr_val = ctx["atr"][i]

    if np.isnan(atr_val):
        return 0, 0.0, ""

    # 每日最多1笔
    if ctx["daily_traded"].get(("smo", tday), False):
        return 0, 0.0, ""

    # 只在白盘交易
    t = pd.Timestamp(ctx["datetime"][i])
    if not (9 <= t.hour < 15):
        return 0, 0.0, ""

    # 夜盘方向
    night_dir = ctx["daily_night_dir"].get(tday, 0)
    if night_dir == 0:
        return 0, 0.0, ""

    entry_delay_bars = params.get("entry_delay_bars", 3)
    confirm_bars = params.get("confirm_bars", 2)

    # 找到当天白盘开始的位置
    orb = ctx["daily_orb"].get(tday)
    if orb is None:
        return 0, 0.0, ""

    # 等待开盘delay结束
    if i <= orb["ready_after"]:
        return 0, 0.0, ""

    # 确认最近N根bar方向一致
    if i < confirm_bars:
        return 0, 0.0, ""

    confirmed = True
    for j in range(1, confirm_bars + 1):
        if night_dir == 1 and ctx["close"][i - j + 1] <= ctx["open"][i - j + 1]:
            confirmed = False
            break
        if night_dir == -1 and ctx["close"][i - j + 1] >= ctx["open"][i - j + 1]:
            confirmed = False
            break

    if not confirmed:
        return 0, 0.0, ""

    min_stop = params["min_stop_atr"] * atr_val

    if night_dir == 1:
        sl = close - min_stop
        ctx["daily_traded"][("smo", tday)] = True
        return 1, sl, "SMO"
    else:
        sl = close + min_stop
        ctx["daily_traded"][("smo", tday)] = True
        return -1, sl, "SMO"


def signal_mrv(i, ctx):
    """策略5: 均值回归 (Mean Reversion)。"""
    params = ctx["params"]
    close = ctx["close"][i]
    bb_upper = ctx["bb_upper"][i]
    bb_lower = ctx["bb_lower"][i]
    bb_mid = ctx["bb_mid"][i]
    atr_val = ctx["atr"][i]

    if any(np.isnan(v) for v in [bb_upper, bb_lower, bb_mid, atr_val]):
        return 0, 0.0, ""

    min_stop = params["min_stop_atr"] * atr_val
    revert_target = params.get("revert_target", "mid")

    if close < bb_lower:
        sl = close - min_stop
        return 1, sl, "MRV"
    elif close > bb_upper:
        sl = close + min_stop
        return -1, sl, "MRV"

    return 0, 0.0, ""


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MRV 自定义止盈回测引擎（覆盖默认rr_ratio止盈）
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest_mrv(df, contract, params):
    """MRV策略专用回测，止盈目标为BB中轨或对面轨道。"""
    revert_target = params.get("revert_target", "mid")

    # 先用通用引擎跑，但需要动态调整TP
    # 为简化实现，直接在通用引擎中用rr_ratio近似
    # MRV的rr_ratio设为较大值，然后在出场时检查BB目标
    # 更好的方案：复制引擎逻辑并修改TP计算

    trades = []
    pos = Position()
    capital = params.get("initial_capital", 50000)
    daily_pnl = 0.0
    current_trading_day = None
    daily_loss_triggered = False

    cost_per_trade = (contract.commission_per_trade * 2 +
                      contract.slippage_ticks * contract.tick_value * 2)

    min_stop_atr = params["min_stop_atr"]
    trail_activate_r = params.get("trail_activate_r", 1.5)
    trail_distance_r = params.get("trail_distance_r", 1.0)
    max_hold_bars = params.get("max_hold_bars", 80)
    close_buffer_minutes = params.get("close_buffer_minutes", 15)
    daily_max_loss = params.get("daily_max_loss", 500)
    atr_period = params.get("atr_period", 14)
    bb_period = params.get("bb_period", 20)
    bb_std = params.get("bb_std", 2.0)

    n = len(df)
    dt_arr = df["datetime"].values
    open_arr = df["open"].values.astype(np.float64)
    high_arr = df["high"].values.astype(np.float64)
    low_arr = df["low"].values.astype(np.float64)
    close_arr = df["close"].values.astype(np.float64)
    tday_arr = df["trading_day"].values
    atr_arr = atr_calc(high_arr, low_arr, close_arr, atr_period)
    bb_mid, bb_upper, bb_lower, _ = bollinger_bands(close_arr, bb_period, bb_std)

    equity = np.full(n, np.nan)
    equity[0] = capital
    session_ends = get_session_end_times(df)
    warmup = max(atr_period, bb_period) + 5

    for i in range(n):
        bar_time = pd.Timestamp(dt_arr[i])
        bar_h, bar_l, bar_c = high_arr[i], low_arr[i], close_arr[i]
        a = atr_arr[i]
        tday = tday_arr[i]

        if tday != current_trading_day:
            current_trading_day = tday
            daily_pnl = 0.0
            daily_loss_triggered = False

        if i < warmup or np.isnan(a):
            equity[i] = capital
            continue

        session_end = session_ends.get(tday)
        near_close = (session_end is not None and
                      (session_end - bar_time).total_seconds() / 60 <= close_buffer_minutes)

        # ═════ 出场 ═════
        if pos.direction != 0:
            bars_held = i - pos.entry_bar
            if pos.direction == 1:
                pos.highest_since_entry = max(pos.highest_since_entry, bar_h)
            else:
                pos.lowest_since_entry = min(pos.lowest_since_entry, bar_l)

            # 动态更新TP为当前BB目标
            if not np.isnan(bb_mid[i]):
                if revert_target == "mid":
                    if pos.direction == 1:
                        pos.take_profit = bb_mid[i]
                    else:
                        pos.take_profit = bb_mid[i]
                else:  # opposite
                    if pos.direction == 1:
                        pos.take_profit = bb_upper[i]
                    else:
                        pos.take_profit = bb_lower[i]

            exit_price = 0.0
            exit_reason = ""

            if pos.direction == 1:
                if bar_l <= pos.stop_loss:
                    exit_price, exit_reason = pos.stop_loss, "止损"
                elif bar_h >= pos.take_profit:
                    exit_price, exit_reason = pos.take_profit, "止盈"
            else:
                if bar_h >= pos.stop_loss:
                    exit_price, exit_reason = pos.stop_loss, "止损"
                elif bar_l <= pos.take_profit:
                    exit_price, exit_reason = pos.take_profit, "止盈"

            # 移动止损
            if not exit_reason and pos.risk > 0 and trail_activate_r > 0:
                if pos.direction == 1:
                    float_r = (pos.highest_since_entry - pos.entry_price) / pos.risk
                    if float_r >= trail_activate_r:
                        ts = pos.highest_since_entry - trail_distance_r * pos.risk
                        ts = max(ts, pos.entry_price)
                        if bar_l <= ts:
                            exit_price, exit_reason = ts, "移动止损"
                else:
                    float_r = (pos.entry_price - pos.lowest_since_entry) / pos.risk
                    if float_r >= trail_activate_r:
                        ts = pos.lowest_since_entry + trail_distance_r * pos.risk
                        ts = min(ts, pos.entry_price)
                        if bar_h >= ts:
                            exit_price, exit_reason = ts, "移动止损"

            if not exit_reason and bars_held >= max_hold_bars:
                exit_price, exit_reason = bar_c, "超时平仓"
            if not exit_reason and session_end is not None and bar_time >= session_end:
                exit_price, exit_reason = bar_c, "收盘平仓"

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
                if daily_pnl <= -daily_max_loss:
                    daily_loss_triggered = True
                pos = Position()

        # ═════ 入场 ═════
        if pos.direction == 0 and not near_close and not daily_loss_triggered:
            if not any(np.isnan(v) for v in [bb_upper[i], bb_lower[i], bb_mid[i], a]):
                min_stop = min_stop_atr * a
                if bar_c < bb_lower[i]:
                    sl = bar_c - min_stop
                    risk = bar_c - sl
                    if risk > 0:
                        tp = bb_mid[i] if revert_target == "mid" else bb_upper[i]
                        pos = Position(direction=1, entry_price=bar_c, entry_bar=i,
                                       entry_time=bar_time, stop_loss=sl, take_profit=tp,
                                       risk=risk, highest_since_entry=bar_h,
                                       lowest_since_entry=bar_l, signal_type="MRV")
                elif bar_c > bb_upper[i]:
                    sl = bar_c + min_stop
                    risk = sl - bar_c
                    if risk > 0:
                        tp = bb_mid[i] if revert_target == "mid" else bb_lower[i]
                        pos = Position(direction=-1, entry_price=bar_c, entry_bar=i,
                                       entry_time=bar_time, stop_loss=sl, take_profit=tp,
                                       risk=risk, highest_since_entry=bar_h,
                                       lowest_since_entry=bar_l, signal_type="MRV")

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
# 6. 策略定义
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class StrategyDef:
    name: str
    signal_func: object  # callable(i, ctx) -> (signal, sl, type)
    param_grid: dict
    use_custom_engine: bool = False  # True = 使用专用回测引擎


STRATEGIES = [
    StrategyDef(
        name="ORB",
        signal_func=signal_orb,
        param_grid={
            "orb_range_bars": [3, 6, 12],
            "orb_atr_filter": [0.5, 1.0],
            "rr_ratio": [2.0, 3.0, 4.0],
            "min_stop_atr": [0.5, 1.0],
        },
    ),
    StrategyDef(
        name="VSQ",
        signal_func=signal_vsq,
        param_grid={
            "bb_period": [20, 30],
            "bb_std": [2.0],
            "squeeze_lookback": [50, 100],
            "squeeze_pctile": [10, 20],
            "rr_ratio": [2.0, 3.0],
        },
    ),
    StrategyDef(
        name="VBO",
        signal_func=signal_vbo,
        param_grid={
            "vol_spike_ratio": [2.0, 3.0],
            "vol_ma_period": [20],
            "price_lookback": [10, 20],
            "rr_ratio": [2.0, 3.0],
            "min_stop_atr": [0.5, 1.0],
        },
    ),
    StrategyDef(
        name="SMO",
        signal_func=signal_smo,
        param_grid={
            "night_trend_method": ["close_vs_open", "sma"],
            "entry_delay_bars": [3, 6],
            "confirm_bars": [2, 3],
            "rr_ratio": [2.0, 3.0],
            "min_stop_atr": [0.5, 1.0],
        },
    ),
    StrategyDef(
        name="MRV",
        signal_func=signal_mrv,
        param_grid={
            "bb_period": [20, 30],
            "bb_std": [2.0, 2.5],
            "revert_target": ["mid", "opposite"],
            "min_stop_atr": [1.0, 1.5],
        },
        use_custom_engine=True,
    ),
]


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 单策略×单品种优化
# ═══════════════════════════════════════════════════════════════════════════════

# 策略不变的默认参数
BASE_PARAMS = {
    "atr_period": 14,
    "trail_activate_r": 1.5,
    "trail_distance_r": 1.0,
    "max_hold_bars": 80,
    "close_buffer_minutes": 15,
    "initial_capital": 50000,
    "daily_max_loss": 500,
    "trend_sma_period": 50,
    "vol_ma_period": 20,
    "min_stop_atr": 1.0,
    "rr_ratio": 2.0,
}


def optimize_strategy_contract(contract, strategy_def, verbose=False):
    """对单策略×单品种做网格优化。返回 (best_pf, best_params, best_metrics)。"""
    try:
        df = load_data(contract.symbol)
    except (FileNotFoundError, Exception):
        return 0, None, None

    df = assign_trading_day(df)

    if len(df) < 200:
        return 0, None, None

    grid = strategy_def.param_grid
    keys = list(grid.keys())
    vals = list(grid.values())
    combos = list(itertools.product(*vals))

    best_pf, best_params, best_metrics = 0, None, None

    for combo in combos:
        params = dict(BASE_PARAMS)
        for k, v in zip(keys, combo):
            params[k] = v

        # MRV 需要 rr_ratio（虽然实际用BB目标），给一个大值让通用引擎不干扰
        if strategy_def.name == "MRV" and "rr_ratio" not in params:
            params["rr_ratio"] = 10.0

        if strategy_def.use_custom_engine:
            trades, eq_df = run_backtest_mrv(df, contract, params)
        else:
            trades, eq_df = run_backtest_generic(df, contract, params,
                                                  strategy_def.signal_func)

        m = calc_metrics(trades, eq_df, params["initial_capital"])
        if m["total_trades"] < 5:
            continue
        score = m["profit_factor"] if m["profit_factor"] != float("inf") else 10
        if score > best_pf:
            best_pf = score
            best_params = dict(params)
            best_metrics = m

    if verbose:
        if best_metrics:
            print(f"    {contract.name:<6s}: PF={best_pf:.2f}, "
                  f"trades={best_metrics['total_trades']}, "
                  f"WR={best_metrics['win_rate']*100:.1f}%, "
                  f"PnL={best_metrics['total_pnl']:+.0f}", flush=True)
        else:
            print(f"    {contract.name:<6s}: 无有效参数", flush=True)

    return best_pf, best_params, best_metrics


# ═══════════════════════════════════════════════════════════════════════════════
# 8. 全策略×全品种优化器
# ═══════════════════════════════════════════════════════════════════════════════

def run_strategy_lab():
    """对每个策略×每个品种做参数优化，输出PF矩阵。"""
    results = {}  # {strategy_name: {contract_name: (best_pf, best_params, metrics)}}

    for strategy_def in STRATEGIES:
        n_combos = 1
        for v in strategy_def.param_grid.values():
            n_combos *= len(v)
        print(f"\n{'─' * 60}")
        print(f"  策略: {strategy_def.name}  ({n_combos} 参数组合/品种)")
        print(f"{'─' * 60}")

        results[strategy_def.name] = {}
        for contract in CONTRACTS:
            pf, params, metrics = optimize_strategy_contract(
                contract, strategy_def, verbose=True)
            results[strategy_def.name][contract.name] = (pf, params, metrics)

    # 输出PF矩阵
    print_pf_matrix(results)
    print_best_per_contract(results)

    return results


def print_pf_matrix(results):
    """输出 策略×品种 PF矩阵。"""
    strategy_names = list(results.keys())
    contract_names = [c.name for c in CONTRACTS]

    print(f"\n{'=' * 80}")
    print("  策略 × 品种  Profit Factor 矩阵")
    print(f"{'=' * 80}")

    # 表头
    header = f"{'品种':<8s}"
    for sn in strategy_names:
        header += f" {sn:>6s}"
    header += f" {'最佳':>6s}"
    print(header)
    print("─" * len(header))

    for cn in contract_names:
        row = f"{cn:<8s}"
        best_pf = 0
        best_strat = ""
        for sn in strategy_names:
            pf = results[sn].get(cn, (0, None, None))[0]
            if pf > 1.0:
                row += f" {pf:>6.2f}"
            elif pf > 0:
                row += f" {pf:>6.2f}"
            else:
                row += f" {'--':>6s}"
            if pf > best_pf:
                best_pf = pf
                best_strat = sn
        if best_pf > 1.0:
            row += f" {best_strat:>6s}"
        else:
            row += f" {'--':>6s}"
        # 高亮PF > 1.0的行
        marker = " *" if best_pf > 1.0 else ""
        print(row + marker)

    print(f"{'─' * len(header)}")
    print("  * 表示该品种存在PF > 1.0的策略")


def print_best_per_contract(results):
    """输出每个品种的最佳策略。"""
    print(f"\n{'=' * 70}")
    print("  每品种最佳策略")
    print(f"{'=' * 70}")

    winners = []
    for contract in CONTRACTS:
        cn = contract.name
        best_pf = 0
        best_strat = ""
        best_metrics = None
        for sn, contract_results in results.items():
            entry = contract_results.get(cn, (0, None, None))
            if entry[0] > best_pf:
                best_pf = entry[0]
                best_strat = sn
                best_metrics = entry[2]

        if best_pf > 1.0 and best_metrics:
            winners.append((cn, best_strat, best_pf, best_metrics))
            print(f"  {cn:<6s} | {best_strat:<4s} | PF={best_pf:.2f} | "
                  f"交易={best_metrics['total_trades']} | "
                  f"胜率={best_metrics['win_rate']*100:.1f}% | "
                  f"PnL={best_metrics['total_pnl']:+,.0f}")
        else:
            print(f"  {cn:<6s} | 无盈利策略 (best PF={best_pf:.2f})")

    print(f"\n  盈利品种: {len(winners)}/{len(CONTRACTS)}")
    if winners:
        total_pnl = sum(m["total_pnl"] for _, _, _, m in winners)
        print(f"  盈利品种合计PnL: {total_pnl:+,.0f}")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    args = sys.argv[1:]

    if "--single" in args:
        # 单品种单策略测试
        contract = CONTRACTS[0]  # 甲醇
        strategy_def = STRATEGIES[0]  # ORB
        print(f"单品种测试: {contract.name} × {strategy_def.name}")
        pf, params, metrics = optimize_strategy_contract(
            contract, strategy_def, verbose=True)
        if metrics:
            print(f"\n最优 PF={pf:.2f}, 交易={metrics['total_trades']}")
            print(f"参数: { {k: v for k, v in params.items() if k not in BASE_PARAMS} }")
    else:
        # 全量优化
        print("=" * 70)
        print("  多策略日内期货回测框架 - Strategy Lab")
        print(f"  {len(STRATEGIES)} 策略 × {len(CONTRACTS)} 品种")
        total_combos = sum(
            np.prod([len(v) for v in s.param_grid.values()])
            for s in STRATEGIES
        )
        print(f"  参数组合: {total_combos}/品种, "
              f"总回测: {int(total_combos) * len(CONTRACTS)}")
        print("=" * 70)

        results = run_strategy_lab()
