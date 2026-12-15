# -*- coding: utf-8 -*-
"""
src —— 可复用的功能模块

这个包（package）里放"会被多个脚本反复调用"的东西：
    metrics.py   评估指标

step1~step8 这些脚本是【教学主线】，一个脚本跑一步、能独立运行；
src 里是【共享零件】，不单独运行，只被 import。
把这两类东西分开，是项目开始变大的第一个信号。

引用方式（在项目根目录下的脚本里）::

    from src.metrics import 评估
"""
