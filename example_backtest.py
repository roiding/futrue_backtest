"""使用示例：演示数据下载、缓存和期权查询功能。"""

import logging

from config import DURATION_MAP
from data_manager import DataManager
from tq_client import TqClient

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
logger.addHandler(_handler)


def demo_kline():
    """演示K线数据下载与缓存。"""
    dm = DataManager()
    symbol = "KQ.m@SHFE.cu"

    # 先查看本地已缓存的数据
    cached = dm.list_cached_symbols("kline")
    logger.info("本地已缓存K线: %s", cached)

    # 每个品种/周期独立连接拉取，避免 tqsdk 内部状态冲突
    logger.info("=== 下载 %s 日线 ===", symbol)
    with TqClient() as client:
        df_daily = dm.get_kline(symbol, DURATION_MAP["1d"], client=client)
    logger.info("日线数据: %d 条, 范围: %s ~ %s",
                 len(df_daily), df_daily["datetime"].min(), df_daily["datetime"].max())

    logger.info("=== 下载 %s 1分钟线 ===", symbol)
    with TqClient() as client:
        df_1m = dm.get_kline(symbol, DURATION_MAP["1m"], client=client)
    logger.info("1分钟线数据: %d 条, 范围: %s ~ %s",
                 len(df_1m), df_1m["datetime"].min(), df_1m["datetime"].max())

    # 不连接 tqsdk，直接读本地缓存
    logger.info("=== 直接读取本地缓存（不连接tqsdk）===")
    df_local = dm.get_kline(symbol, DURATION_MAP["1d"])
    logger.info("本地缓存日线: %d 条", len(df_local))

    # 查看缓存信息
    info = dm.cache_info(symbol, DURATION_MAP["1d"])
    logger.info("缓存详情: %s", info)


def demo_tick():
    """演示Tick数据下载与缓存。"""
    dm = DataManager()
    symbol = "KQ.m@SHFE.cu"

    with TqClient() as client:
        logger.info("=== 下载 %s Tick数据 ===", symbol)
        df_tick = dm.get_tick(symbol, client=client)
    logger.info("Tick数据: %d 条", len(df_tick))


def demo_options():
    """演示期权链查询。"""
    dm = DataManager()
    underlying = "SHFE.cu2504"

    with TqClient() as client:
        logger.info("=== 查询 %s 期权链 ===", underlying)
        option_df = dm.get_option_chain(underlying, client=client)
    logger.info("期权合约数: %d", len(option_df))
    if not option_df.empty:
        logger.info("前5个合约:\n%s", option_df.head())


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("期货期权量化交易分析框架 - 使用示例")
    logger.info("=" * 60)

    # 逐个演示，可按需注释
    demo_kline()
    # demo_tick()
    # demo_options()
