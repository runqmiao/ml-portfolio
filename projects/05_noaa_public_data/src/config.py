# -*- coding: utf-8 -*-
"""集中放路径、站点清单、海域框这类"改一处就够"的东西。

图里的坑位对应：
  - 「下载：一律先取子集」  -> BBOX / 年份都写在这里，改这里就能换研究区
  - 「空间域：统一经纬度方向与范围」-> BBOX 用 -180~180 的经度约定，读入时统一
"""
from pathlib import Path

# ---------------- 路径 ----------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
for _p in (DATA_RAW, DATA_PROC, FIG):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------- P1 潮位站网 ----------------
# 选站逻辑：太平洋岛礁/群岛站网。夏威夷群岛内部空间相关性强（多站协变量才有意义），
# 关岛两站相邻（约 10 km），作为"邻近站"对照；整体工况（台风、孤立站、断电断网）
# 与南海岛礁站、海上平台潮位站相似。
STATIONS = {
    "1611400": ("Nawiliwili", 21.9544, -159.3561),   # Kauai
    "1612340": ("Honolulu", 21.3067, -157.8670),     # Oahu
    "1612480": ("Mokuoloe", 21.4331, -157.7900),     # Oahu 东侧
    "1615680": ("Kahului", 20.8950, -156.4667),      # Maui
    "1617433": ("Kawaihae", 20.0366, -155.8294),     # Big Island 西
    "1617760": ("Hilo", 19.7303, -155.0550),         # Big Island 东
    "1630000": ("Apra_Harbor", 13.4434, 144.6564),   # Guam
    "1631428": ("Pago_Bay", 13.4300, 144.7800),      # Guam 东侧
}

# 逐时水位：2010-2024（15 年，够覆盖多次台风/风暴过程与一次完整 ENSO 循环）
WL_YEARS = (2010, 2024)
# 气象协变量：2015-2024（气压/风/气温/水温）
MET_YEARS = (2015, 2024)
# 需要下载的气象要素 -> CO-OPS product 名
MET_PRODUCTS = {
    "air_pressure": "air_pressure",
    "wind": "wind",
    "air_temperature": "air_temperature",
}

# ---------------- P2 海温场 ----------------
# 南海北部 + 珠江口外海 + 台湾海峡南部。中广核广东海上风电、中远海运航线都在这块。
BBOX = dict(lon=(105.0, 122.0), lat=(5.0, 23.0))
# OISST v2.1 是 0.25° 日平均，1981-09 至今
OISST_URL = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-"
             "interpolation/v2.1/access/avhrr/{ym}/oisst-avhrr-v02r01.{ymd}.nc")
OISST_YEARS = (2020, 2021)

# ---------------- 实验常量 ----------------
SEED = 42
# 时间切分比例（一定要按时间顺序切，见 README「坑位对照」第 3 条）
SPLIT = (0.70, 0.15, 0.15)
# 切分之间留白，避免滑窗跨界造成信息泄漏
EMBARGO = 72          # 小时