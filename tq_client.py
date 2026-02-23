"""tqsdk 连接封装：单例管理、上下文管理器、基础数据接口。"""

from __future__ import annotations

import os
from contextlib import contextmanager

from dotenv import load_dotenv
from tqsdk import TqApi, TqAuth

from config import MAX_KLINE_LENGTH, MAX_TICK_LENGTH

load_dotenv()


class TqClient:
    """封装 TqApi 连接，提供上下文管理器和数据拉取接口。

    仅用于拉取历史数据并缓存到本地，不涉及实时行情推送。
    """

    def __init__(self, user: str = None, password: str = None):
        self._user = user or os.getenv("TQ_USER")
        self._password = password or os.getenv("TQ_PASSWORD")
        if not self._user or not self._password:
            raise ValueError("请设置 TQ_USER 和 TQ_PASSWORD 环境变量或传入参数")
        self._api: TqApi | None = None

    @property
    def api(self) -> TqApi:
        if self._api is None:
            raise RuntimeError("TqApi 未连接，请在 with 语句中使用")
        return self._api

    def connect(self) -> TqClient:
        """建立连接。"""
        auth = TqAuth(self._user, self._password)
        self._api = TqApi(auth=auth)
        return self

    def close(self):
        """关闭连接。"""
        if self._api is not None:
            self._api.close()
            self._api = None

    def __enter__(self) -> TqClient:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def get_kline(self, symbol: str, duration_seconds: int, length: int = MAX_KLINE_LENGTH):
        """拉取K线历史数据，返回 pandas DataFrame 的副本。

        get_kline_serial 返回时历史数据已填充，无需 wait_update。

        Args:
            symbol: 合约代码，如 "SHFE.cu2501"
            duration_seconds: K线周期（秒），如 60, 300, 86400
            length: 拉取数量，默认为免费版最大值 8964
        """
        klines = self.api.get_kline_serial(symbol, duration_seconds, data_length=length)
        return klines.copy()

    def get_tick(self, symbol: str, length: int = MAX_TICK_LENGTH):
        """拉取Tick历史数据，返回 pandas DataFrame 的副本。

        Args:
            symbol: 合约代码
            length: 拉取数量，默认为免费版最大值 10000
        """
        ticks = self.api.get_tick_serial(symbol, data_length=length)
        return ticks.copy()

    def get_quote(self, symbol: str):
        """获取行情快照。"""
        return self.api.get_quote(symbol)

    def query_options(self, underlying_symbol: str, option_class: str = None,
                      expired: bool = False):
        """查询期权合约列表。

        Args:
            underlying_symbol: 标的合约代码，如 "SHFE.cu2501"
            option_class: 期权类型 "CALL" / "PUT"，None表示全部
            expired: 是否包含已过期合约
        """
        return self.api.query_options(underlying_symbol, option_class=option_class,
                                      expired=expired)

    def query_all_options(self, underlying_symbol: str, expired: bool = False):
        """查询标的的全部看涨和看跌期权。"""
        calls = self.query_options(underlying_symbol, option_class="CALL", expired=expired)
        puts = self.query_options(underlying_symbol, option_class="PUT", expired=expired)
        return {"CALL": calls, "PUT": puts}


@contextmanager
def create_client(user: str = None, password: str = None):
    """便捷工厂函数，创建并管理 TqClient 生命周期。"""
    client = TqClient(user, password)
    try:
        client.connect()
        yield client
    finally:
        client.close()
