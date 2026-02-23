"""配置模块：路径、默认参数、K线周期映射。"""

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 数据缓存目录
DATA_DIR = PROJECT_ROOT / "data"
KLINE_DIR = DATA_DIR / "kline"
TICK_DIR = DATA_DIR / "tick"
OPTION_DIR = DATA_DIR / "option"

# 确保目录存在
for d in [KLINE_DIR, TICK_DIR, OPTION_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# K线周期映射（人类可读 → 秒数）
DURATION_MAP = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "1d": 86400,
}

# tqsdk 免费版限制
MAX_KLINE_LENGTH = 8964   # get_kline_serial 最大K线数量
MAX_TICK_LENGTH = 10000   # get_tick_serial 最大tick数量

# 默认K线周期（秒）
DEFAULT_KLINE_DURATION = 86400  # 日线
