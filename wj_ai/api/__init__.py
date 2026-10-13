# -*- coding: utf-8 -*-
"""
wj_ai API模块

提供基于FastAPI的Web服务接口。
"""

from wj_ai.api.server import WJServer, create_app

__all__ = [
    "WJServer",
    "create_app",
]
