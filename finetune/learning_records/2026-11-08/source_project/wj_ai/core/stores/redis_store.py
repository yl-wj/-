# -*- coding: utf-8 -*-
"""Redis Tracker存储。

使用Redis保存对话状态，并为每个会话设置自动过期时间。
"""

from __future__ import annotations

import inspect
import json
import logging
from typing import Any, Iterable, Optional, Text

from wj_ai.core.domain import Domain
from wj_ai.core.stores.tracker_store import TrackerStore
from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.shared.exceptions import (
    TrackerSerializationError,
    TrackerStoreException,
)

logger = logging.getLogger(__name__)


class RedisTrackerStore(TrackerStore):
    """基于Redis的Tracker存储。"""

    def __init__(
        self,
        domain: Optional[Domain] = None,
        url: str = "redis://localhost:6379/0",
        key_prefix: str = "tracker:",
        session_expiration_time: int = 3600,
        client: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """初始化Redis存储。

        Args:
            domain: Domain实例
            url: Redis连接URL
            key_prefix: Redis键前缀
            session_expiration_time: 会话过期时间(秒)，小于等于0时不过期
            client: 可选的Redis客户端，便于测试和复用连接
            **kwargs: Redis客户端额外参数
        """
        super().__init__(domain)
        self.url = url
        self.key_prefix = key_prefix
        self.session_expiration_time = int(session_expiration_time)
        self._client = client
        self._client_kwargs = kwargs

    def _get_key(self, sender_id: Text) -> str:
        """生成会话键。"""
        return f"{self.key_prefix}{sender_id}"

    async def _get_client(self):
        """延迟创建Redis异步客户端。"""
        if self._client is None:
            try:
                from redis.asyncio import Redis  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError(
                    "使用Redis存储需要安装redis包。"
                    "请运行: pip install redis"
                ) from exc

            self._client = Redis.from_url(
                self.url,
                decode_responses=True,
                **self._client_kwargs,
            )
        return self._client

    async def save(self, tracker: DialogueStateTracker) -> None:
        """保存Tracker，并刷新会话过期时间。"""
        try:
            client = await self._get_client()
            payload = json.dumps(
                tracker.to_dict(),
                ensure_ascii=False,
            )
            if self.session_expiration_time > 0:
                await client.set(
                    self._get_key(tracker.sender_id),
                    payload,
                    ex=self.session_expiration_time,
                )
            else:
                await client.set(self._get_key(tracker.sender_id), payload)
        except TrackerStoreException:
            raise
        except Exception as exc:
            raise TrackerStoreException(
                f"保存Tracker到Redis失败: {exc}"
            ) from exc

    async def retrieve(self, sender_id: Text) -> Optional[DialogueStateTracker]:
        """从Redis加载Tracker。"""
        try:
            client = await self._get_client()
            payload = await client.get(self._get_key(sender_id))
            if payload is None:
                return None
            if isinstance(payload, bytes):
                payload = payload.decode("utf-8")

            tracker_data = json.loads(payload)
            domain_slots = self.domain.slots if self.domain else None
            return DialogueStateTracker.from_dict(tracker_data, domain_slots)
        except json.JSONDecodeError as exc:
            raise TrackerSerializationError(
                f"解析Redis Tracker JSON失败: {exc}"
            ) from exc
        except TrackerStoreException:
            raise
        except Exception as exc:
            raise TrackerStoreException(
                f"从Redis加载Tracker失败: {exc}"
            ) from exc

    async def delete(self, sender_id: Text) -> None:
        """删除Tracker。"""
        try:
            client = await self._get_client()
            await client.delete(self._get_key(sender_id))
        except TrackerStoreException:
            raise
        except Exception as exc:
            raise TrackerStoreException(
                f"从Redis删除Tracker失败: {exc}"
            ) from exc

    async def keys(self) -> Iterable[Text]:
        """使用SCAN获取所有sender_id。"""
        try:
            client = await self._get_client()
            sender_ids = []
            async for key in client.scan_iter(match=f"{self.key_prefix}*"):
                if isinstance(key, bytes):
                    key = key.decode("utf-8")
                sender_ids.append(key[len(self.key_prefix):])
            return sender_ids
        except TrackerStoreException:
            raise
        except Exception as exc:
            raise TrackerStoreException(
                f"获取Redis sender_id列表失败: {exc}"
            ) from exc

    async def exists(self, sender_id: Text) -> bool:
        """检查会话是否存在于Redis。"""
        try:
            client = await self._get_client()
            return bool(await client.exists(self._get_key(sender_id)))
        except TrackerStoreException:
            raise
        except Exception as exc:
            raise TrackerStoreException(
                f"检查Redis Tracker失败: {exc}"
            ) from exc

    async def close(self) -> None:
        """关闭Redis客户端。"""
        client = self._client
        self._client = None
        if client is None:
            return

        close_method = getattr(client, "aclose", None) or getattr(
            client,
            "close",
            None,
        )
        if close_method is None:
            return

        result = close_method()
        if inspect.isawaitable(result):
            await result


__all__ = ["RedisTrackerStore"]
