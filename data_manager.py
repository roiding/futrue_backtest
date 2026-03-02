"""数据管理器：本地 Parquet 缓存层，按需从 tqsdk 拉取并合并。"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import KLINE_DIR, TICK_DIR, OPTION_DIR, MAX_KLINE_LENGTH, MAX_TICK_LENGTH
from tq_client import TqClient

logger = logging.getLogger(__name__)


def _symbol_to_filename(symbol: str) -> str:
    """将合约代码转为安全文件名（替换不安全字符）。"""
    return symbol.replace("/", "_")


def _normalize_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """将 tqsdk 返回的 datetime 列统一转换为 pd.Timestamp（纳秒 → 时间戳）。"""
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def _read_parquet(path: Path) -> pd.DataFrame | None:
    """读取本地 Parquet 文件，不存在则返回 None。"""
    if path.exists():
        df = pd.read_parquet(path)
        logger.info("读取本地缓存: %s (%d 条)", path.name, len(df))
        return df
    return None


def _save_parquet(df: pd.DataFrame, path: Path):
    """保存 DataFrame 到 Parquet 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("写入缓存: %s (%d 条)", path.name, len(df))


def _merge_and_dedup(old: pd.DataFrame | None, new: pd.DataFrame,
                     key: str = "datetime") -> pd.DataFrame:
    """合并新旧数据，按 key 去重并排序。"""
    if old is not None and not old.empty:
        merged = pd.concat([old, new], ignore_index=True)
    else:
        merged = new.copy()
    merged = merged.drop_duplicates(subset=[key], keep="last")
    merged = merged.sort_values(key).reset_index(drop=True)
    return merged


class DataManager:
    """数据管理器：透明缓存层，优先读本地，缺失时从 tqsdk 拉取。

    使用方式：
        dm = DataManager()

        # 仅读本地缓存（不连接 tqsdk）
        df = dm.get_kline("SHFE.cu2501", 86400)

        # 指定 client 时会在缓存不足时自动拉取
        with TqClient() as client:
            df = dm.get_kline("SHFE.cu2501", 86400, client=client)
    """

    def __init__(self, kline_dir: Path = KLINE_DIR, tick_dir: Path = TICK_DIR,
                 option_dir: Path = OPTION_DIR):
        self.kline_dir = kline_dir
        self.tick_dir = tick_dir
        self.option_dir = option_dir

    # -------------------------------------------------------------------------
    # K线数据
    # -------------------------------------------------------------------------

    def _kline_path(self, symbol: str, duration_seconds: int) -> Path:
        fname = f"{_symbol_to_filename(symbol)}_{duration_seconds}s.parquet"
        return self.kline_dir / fname

    def get_kline(
        self,
        symbol: str,
        duration_seconds: int,
        start_date: str | pd.Timestamp = None,
        end_date: str | pd.Timestamp = None,
        client: TqClient = None,
        min_bars: int = 0,
    ) -> pd.DataFrame:
        """获取K线数据，优先使用本地缓存。

        Args:
            symbol: 合约代码，如 "SHFE.cu2501"
            duration_seconds: K线周期（秒）
            start_date: 起始日期（含），如 "2024-01-01"
            end_date: 结束日期（含），如 "2024-12-31"
            client: TqClient 实例，为 None 时仅读本地缓存
            min_bars: 最少需要的K线数量，缓存不足时触发拉取

        Returns:
            按日期范围筛选后的 DataFrame
        """
        path = self._kline_path(symbol, duration_seconds)
        cached = _read_parquet(path)

        need_fetch = self._need_fetch(cached, start_date, end_date, min_bars)

        if need_fetch and client is not None:
            logger.info("从 tqsdk 拉取K线: %s %ds", symbol, duration_seconds)
            raw = client.get_kline(symbol, duration_seconds, length=MAX_KLINE_LENGTH)
            raw = _normalize_datetime(raw)
            # 过滤掉 tqsdk 填充的空行（datetime 为 NaT 或 volume 为 0 的占位行）
            if "volume" in raw.columns:
                raw = raw.dropna(subset=["datetime"])
                raw = raw[raw["volume"] > 0].copy()
            cached = _merge_and_dedup(cached, raw, key="datetime")
            _save_parquet(cached, path)
        elif need_fetch:
            logger.warning("本地缓存不足且未提供 client，返回现有数据: %s", symbol)

        if cached is None:
            return pd.DataFrame()

        return self._filter_by_date(cached, start_date, end_date)

    # -------------------------------------------------------------------------
    # Tick数据
    # -------------------------------------------------------------------------

    def _tick_path(self, symbol: str) -> Path:
        fname = f"{_symbol_to_filename(symbol)}.parquet"
        return self.tick_dir / fname

    def get_tick(
        self,
        symbol: str,
        start_date: str | pd.Timestamp = None,
        end_date: str | pd.Timestamp = None,
        client: TqClient = None,
    ) -> pd.DataFrame:
        """获取Tick数据，优先使用本地缓存。

        Args:
            symbol: 合约代码
            start_date: 起始日期（含）
            end_date: 结束日期（含）
            client: TqClient 实例

        Returns:
            按日期范围筛选后的 DataFrame
        """
        path = self._tick_path(symbol)
        cached = _read_parquet(path)

        need_fetch = self._need_fetch(cached, start_date, end_date)

        if need_fetch and client is not None:
            logger.info("从 tqsdk 拉取Tick: %s", symbol)
            raw = client.get_tick(symbol, length=MAX_TICK_LENGTH)
            raw = _normalize_datetime(raw)
            raw = raw.dropna(subset=["datetime"])
            cached = _merge_and_dedup(cached, raw, key="datetime")
            _save_parquet(cached, path)
        elif need_fetch:
            logger.warning("本地缓存不足且未提供 client，返回现有数据: %s", symbol)

        if cached is None:
            return pd.DataFrame()

        return self._filter_by_date(cached, start_date, end_date)

    # -------------------------------------------------------------------------
    # 期权链
    # -------------------------------------------------------------------------

    def _option_chain_path(self, underlying_symbol: str) -> Path:
        fname = f"{_symbol_to_filename(underlying_symbol)}_chain.parquet"
        return self.option_dir / fname

    def get_option_chain(
        self,
        underlying_symbol: str,
        client: TqClient = None,
        expired: bool = False,
    ) -> pd.DataFrame:
        """获取期权链合约列表，支持本地缓存。

        Args:
            underlying_symbol: 标的合约代码
            client: TqClient 实例
            expired: 是否包含已过期合约

        Returns:
            包含期权合约信息的 DataFrame
        """
        path = self._option_chain_path(underlying_symbol)
        cached = _read_parquet(path)

        if client is not None:
            logger.info("从 tqsdk 查询期权链: %s", underlying_symbol)
            option_list = client.query_all_options(underlying_symbol, expired=expired)
            records = []
            for opt_class, symbols in option_list.items():
                for sym in symbols:
                    records.append({"symbol": sym, "option_class": opt_class})
            if records:
                new_df = pd.DataFrame(records)
                if cached is not None:
                    cached = pd.concat([cached, new_df], ignore_index=True)
                    cached = cached.drop_duplicates(subset=["symbol"], keep="last")
                else:
                    cached = new_df
                _save_parquet(cached, path)

        if cached is None:
            return pd.DataFrame()
        return cached

    # -------------------------------------------------------------------------
    # 工具方法
    # -------------------------------------------------------------------------

    @staticmethod
    def _need_fetch(cached: pd.DataFrame | None, start_date, end_date,
                    min_bars: int = 0) -> bool:
        """判断是否需要从 tqsdk 拉取数据。"""
        if cached is None or cached.empty:
            return True
        # 缓存条数不足
        if min_bars > 0 and len(cached) < min_bars:
            return True
        if start_date is None and end_date is None:
            return False
        start = pd.Timestamp(start_date) if start_date else None
        end = pd.Timestamp(end_date) if end_date else None
        cache_min = cached["datetime"].min()
        cache_max = cached["datetime"].max()
        if start and start < cache_min:
            return True
        if end and end > cache_max:
            return True
        return False

    @staticmethod
    def _filter_by_date(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
        """按日期范围筛选 DataFrame。"""
        if start_date is None and end_date is None:
            return df
        mask = pd.Series(True, index=df.index)
        if start_date:
            mask &= df["datetime"] >= pd.Timestamp(start_date)
        if end_date:
            end_ts = pd.Timestamp(end_date)
            # 如果只给了日期（无时间），扩展到当天结束
            if end_ts == end_ts.normalize():
                end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            mask &= df["datetime"] <= end_ts
        return df[mask].reset_index(drop=True)

    def list_cached_symbols(self, data_type: str = "kline") -> list[str]:
        """列出本地已缓存的合约。

        Args:
            data_type: "kline", "tick", 或 "option"
        """
        dir_map = {"kline": self.kline_dir, "tick": self.tick_dir, "option": self.option_dir}
        target_dir = dir_map.get(data_type)
        if target_dir is None or not target_dir.exists():
            return []
        return [f.stem for f in target_dir.glob("*.parquet")]

    def cache_info(self, symbol: str, duration_seconds: int = None,
                   data_type: str = "kline") -> dict | None:
        """查看某个缓存文件的信息（时间范围、条数）。"""
        if data_type == "kline" and duration_seconds:
            path = self._kline_path(symbol, duration_seconds)
        elif data_type == "tick":
            path = self._tick_path(symbol)
        else:
            return None

        df = _read_parquet(path)
        if df is None:
            return None
        return {
            "symbol": symbol,
            "data_type": data_type,
            "count": len(df),
            "start": df["datetime"].min(),
            "end": df["datetime"].max(),
            "file_size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        }
