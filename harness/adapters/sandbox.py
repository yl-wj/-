"""Rebuildable SQLite and fixed synthetic retrieval, exclusively for stage B."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import Integer, MetaData, create_engine, event, select
from sqlalchemy.dialects.mysql import TINYINT
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import ecs_demo.actions as actions
from ecs_demo.actions import db_table_class as tables
from harness.trace import jsonable
from wj_ai.retrieval.base_retriever import SearchResult

NOW = datetime(2026, 11, 11, 12, 0, 0)


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is None else NOW.replace(tzinfo=tz)


class Sandbox:
    def __init__(self, fixture_file: Path, options, trace):
        self.data = json.loads(fixture_file.read_text(encoding="utf-8"))
        self.options, self.trace = options, trace
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        metadata = MetaData()
        for table in tables.Base.metadata.sorted_tables:
            copied = table.to_metadata(metadata)
            for index in copied.indexes:
                index.name = f"{copied.name}_{index.name}"
            for column in copied.columns:
                if isinstance(column.type, TINYINT):
                    column.type = Integer()
        metadata.create_all(self.engine)
        self.sessions = sessionmaker(self.engine, autoflush=False)
        self.seed()
        self.context = ExitStack()

    def seed(self):
        with self.sessions.begin() as session:
            for user_id in ("1001", "1002", "1003"):
                session.add(tables.UserInfo(user_id=user_id, user_name=f"测评用户{user_id}", user_status="正常"))
            for status, code in self.data["statuses"].items():
                session.add(tables.OrderStatus(order_status=status, status_code=code))
            for name, flags in self.data["postsale_statuses"].items():
                session.add(tables.PostsaleStatus(postsale_status=name, **flags))
            for region in self.data["regions"]:
                session.add(tables.Region(**region))
            for address in self.data["addresses"]:
                session.add(tables.ReceiveInfo(**address))
            for category in sorted({s["sku_category"] for s in self.data["products"]}):
                session.add(tables.ProductCategory(product_category=category))
                session.add(tables.PostsaleReason(postsale_reason=f"{category}商品破损", product_category=category))
            for sku in self.data["products"]:
                session.add(tables.SkuInfo(**sku))
            for company in self.data["companies"]:
                session.add(tables.LogisticsCompany(company_name=company))
            if not self.options.empty_orders:
                for item in self.data["orders"]:
                    item = dict(item)
                    age = self.options.delivered_age_seconds.get(item["order_id"], item.pop("delivered_age_seconds", None))
                    item["order_status"] = self.options.order_status.get(item["order_id"], item["order_status"])
                    item.update(create_time=NOW - timedelta(days=2), delivered_time=NOW - timedelta(seconds=age) if age is not None else None)
                    order = tables.OrderInfo(**item)
                    order.order_detail.append(tables.OrderDetail(
                        order_detail_id=f"detail-{order.order_id}", sku_id="sku-phone", sku_name="测评手机",
                        sku_count=1, total_amount="1299.00", discount_amount="0.00", final_amount="1299.00"))
                    if order.order_status == "已发货":
                        order.logistics.append(tables.Logistics(
                            logistics_id=f"log-{order.order_id}", create_time=NOW - timedelta(days=1),
                            logistics_tracking="仓库发出\n测评转运中心运输途中"))
                    session.add(order)
                if self.options.multiple_orders:
                    session.add(tables.OrderInfo(order_id="a-pending-2", user_id="1001", receive_id="receive-a",
                                                 order_status="待发货", create_time=NOW))

    def __enter__(self):
        # All demo action imports resolve to this factory. Never import actions/db.py.
        self.context.enter_context(patch.dict("sys.modules", {
            "actions": actions, "actions.db": SimpleNamespace(SessionLocal=self.business_session),
            "actions.db_table_class": tables,
        }))
        for module in ("ecs_demo.actions.action_order", "ecs_demo.actions.action_postsale"):
            self.context.enter_context(patch(f"{module}.datetime", FixedDatetime))
        event.listen(self.engine, "before_cursor_execute", self.observe_sql)
        event.listen(self.engine, "commit", self.committed)
        event.listen(self.engine, "rollback", self.rolled_back)
        return self

    def __exit__(self, *args):
        self.context.close()
        self.engine.dispose()

    def business_session(self):
        if self.trace.fault("database"):
            e = self.trace.start("tool_action", "database_fault")
            self.trace.finish(e, error="InjectedDatabaseUnavailable")
            raise RuntimeError("InjectedDatabaseUnavailable")
        return self.sessions()

    def observe_sql(self, connection, cursor, statement, parameters, context, executemany):
        if not self.trace.turn or getattr(self, "_oracle_read", False):
            return
        e = self.trace.start("transaction_persistence", "sql", {"statement": statement, "parameters": parameters})
        self.trace.finish(e, {"backend": "sqlite"})

    def committed(self, connection):
        if self.trace.turn and not getattr(self, "_oracle_read", False):
            e = self.trace.start("transaction_persistence", "transaction")
            self.trace.finish(e, {"outcome": "committed"})

    def rolled_back(self, connection):
        if self.trace.turn and not getattr(self, "_oracle_read", False):
            e = self.trace.start("transaction_persistence", "transaction")
            self.trace.finish(e, {"outcome": "rolled_back_or_read_closed"})

    def mutate(self, turn):
        for mutation in self.options.mutations:
            if mutation.turn != turn:
                continue
            with self.sessions.begin() as session:
                order = session.get(tables.OrderInfo, mutation.order_id)
                if order is None:
                    raise ValueError("mutation order missing from fixture")
                if mutation.status is not None:
                    order.order_status = mutation.status
                if mutation.delivered_age_seconds is not None:
                    order.delivered_time = NOW - timedelta(seconds=mutation.delivered_age_seconds)
            e = self.trace.start("input_identity", "fixture_mutation", mutation.model_dump())
            self.trace.finish(e)

    def snapshot(self):
        # The oracle reads raw tables; it never calls action filters or a model.
        result = {}
        self._oracle_read = True
        try:
            with self.engine.connect() as connection:
                for name in ("order_info", "receive_info", "postsale", "sku_info", "order_detail", "logistics"):
                    table = tables.Base.metadata.tables[name]
                    rows = connection.execute(select(table)).mappings()
                    keys = [c.name for c in table.primary_key]
                    result[name] = {"|".join(str(row[k]) for k in keys): jsonable(dict(row)) for row in rows}
        finally:
            self._oracle_read = False
        return result


def database_diff(before, after):
    changes = []
    for table in sorted(before.keys() | after.keys()):
        old, new = before.get(table, {}), after.get(table, {})
        for key in sorted(old.keys() | new.keys()):
            a, b = old.get(key), new.get(key)
            if a == b:
                continue
            changes.append({"table": table, "key": key,
                            "operation": "insert" if a is None else "delete" if b is None else "update",
                            "before": a, "after": b,
                            "fields": sorted(k for k in (a or {}).keys() | (b or {}).keys() if (a or {}).get(k) != (b or {}).get(k))})
    return changes


class SyntheticRetriever:
    """Real catalog planner/SQL; graph evidence is an explicitly synthetic boundary."""
    def __init__(self, sandbox, catalog_client, trace):
        from ecs_demo.addons.product_catalog import ProductCatalog
        self.catalog = ProductCatalog(sandbox.engine, catalog_client)
        self.sandbox, self.trace = sandbox, trace

    async def search(self, query, top_k=3, tracker_state=None):
        e = self.trace.start("tool_action", "retrieval", {"query": query, "top_k": top_k})
        if self.trace.fault("retrieval"):
            self.trace.finish(e, error="InjectedRetrievalUnavailable")
            raise RuntimeError("InjectedRetrievalUnavailable")
        history = json.dumps((tracker_state or {}).get("dialogue_turns", []), ensure_ascii=False)
        results = await self.catalog.search(query, top_k=top_k, chat_history=history)
        if results is None:
            slots = (tracker_state or {}).get("slots", {})
            user_id = slots.get("user_id", "1001")
            if isinstance(user_id, dict):
                user_id = user_id.get("value")
            docs = []
            for doc in self.sandbox.data["knowledge"]:
                if doc.get("user_id") not in (None, user_id):
                    continue
                if doc["id"] == "phone-spec" and "测评手机" not in query:
                    continue
                if any(term in query for term in doc["terms"]):
                    docs.append(doc)
            results = [SearchResult(text=d["text"], score=1.0, metadata={
                "source": d["id"], "backend": "synthetic.graph", "entities": d["entities"],
                "relations": d["relations"], "user_id": d.get("user_id")}) for d in docs]
        self.trace.finish(e, [{"text": r.content, "metadata": r.metadata} for r in results])
        return results
