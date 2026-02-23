"""期权工具：查询期权链、计算Greeks、计算隐含波动率。"""

import logging

import pandas as pd

from tq_client import TqClient
from data_manager import DataManager

logger = logging.getLogger(__name__)


def query_options(client: TqClient, underlying_symbol: str,
                  option_class: str = None, expired: bool = False) -> list[str]:
    """查询某标的的期权合约列表。

    Args:
        client: TqClient 实例
        underlying_symbol: 标的合约，如 "SHFE.cu2501"
        option_class: "CALL" / "PUT"，None 表示全部
        expired: 是否包含已过期

    Returns:
        期权合约代码列表
    """
    return client.query_options(underlying_symbol, option_class=option_class, expired=expired)


def get_option_quotes(client: TqClient, option_symbols: list[str]) -> pd.DataFrame:
    """批量获取期权合约行情快照。

    Args:
        client: TqClient 实例
        option_symbols: 期权合约代码列表

    Returns:
        包含各期权行情信息的 DataFrame
    """
    records = []
    for sym in option_symbols:
        quote = client.get_quote(sym)
        records.append({
            "symbol": sym,
            "last_price": quote.last_price,
            "bid_price1": quote.bid_price1,
            "ask_price1": quote.ask_price1,
            "volume": quote.volume,
            "open_interest": quote.open_interest,
            "strike_price": getattr(quote, "strike_price", None),
            "expire_datetime": getattr(quote, "expire_datetime", None),
            "option_class": getattr(quote, "option_class", None),
        })
    return pd.DataFrame(records)


def calc_greeks(client: TqClient, option_symbol: str, underlying_symbol: str) -> dict:
    """计算期权希腊字母（Delta, Gamma, Theta, Vega, Rho）。

    使用 tqsdk 内置的 OPTION_GREEKS 指标。

    Args:
        client: TqClient 实例
        option_symbol: 期权合约代码
        underlying_symbol: 标的合约代码

    Returns:
        包含希腊字母的字典
    """
    from tqsdk import tafunc
    from tqsdk.ta import OPTION_GREEKS

    option_quote = client.get_quote(option_symbol)
    underlying_quote = client.get_quote(underlying_symbol)
    option_kline = client.api.get_kline_serial(option_symbol, 86400, data_length=1)
    underlying_kline = client.api.get_kline_serial(underlying_symbol, 86400, data_length=1)
    client.api.wait_update()

    greeks = OPTION_GREEKS(option_kline, underlying_kline, option_quote, underlying_quote)
    client.api.wait_update()

    return {
        "delta": greeks["delta"].iloc[-1],
        "gamma": greeks["gamma"].iloc[-1],
        "theta": greeks["theta"].iloc[-1],
        "vega": greeks["vega"].iloc[-1],
        "rho": greeks["rho"].iloc[-1],
    }


def calc_implied_volatility(client: TqClient, option_symbol: str,
                            underlying_symbol: str) -> float:
    """计算期权隐含波动率。

    使用 tqsdk 内置的 OPTION_IMPV 指标。

    Args:
        client: TqClient 实例
        option_symbol: 期权合约代码
        underlying_symbol: 标的合约代码

    Returns:
        隐含波动率值
    """
    from tqsdk.ta import OPTION_IMPV

    option_quote = client.get_quote(option_symbol)
    underlying_quote = client.get_quote(underlying_symbol)
    option_kline = client.api.get_kline_serial(option_symbol, 86400, data_length=1)
    underlying_kline = client.api.get_kline_serial(underlying_symbol, 86400, data_length=1)
    client.api.wait_update()

    impv = OPTION_IMPV(option_kline, underlying_kline, option_quote, underlying_quote)
    client.api.wait_update()

    return impv["impv"].iloc[-1]


def batch_download_option_klines(
    client: TqClient,
    dm: DataManager,
    underlying_symbol: str,
    duration_seconds: int = 86400,
    option_class: str = None,
) -> dict[str, pd.DataFrame]:
    """批量下载某标的所有期权合约的K线数据（复用 DataManager 缓存）。

    Args:
        client: TqClient 实例
        dm: DataManager 实例
        underlying_symbol: 标的合约代码
        duration_seconds: K线周期
        option_class: "CALL" / "PUT"，None 表示全部

    Returns:
        {合约代码: K线 DataFrame} 字典
    """
    symbols = query_options(client, underlying_symbol, option_class=option_class)
    logger.info("获取到 %d 个期权合约，开始下载K线", len(symbols))
    result = {}
    for i, sym in enumerate(symbols):
        logger.info("[%d/%d] 下载 %s", i + 1, len(symbols), sym)
        df = dm.get_kline(sym, duration_seconds, client=client)
        result[sym] = df
    return result
