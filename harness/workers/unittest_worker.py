"""把逐用例结果转换为 JSON；离线工作进程禁止访问外部网络和数据库。"""

from __future__ import annotations

import argparse
import io
import json
import logging
import socket
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self.current = None

    def startTest(self, test):
        super().startTest(test)
        self.started = time.perf_counter()
        self.current = {"id": test.id(), "status": "passed", "details": []}

    def stopTest(self, test):
        self.current["duration_ms"] = round((time.perf_counter() - self.started) * 1000, 3)
        self.records.append(self.current)
        self.current = None
        super().stopTest(test)

    def mark(self, status, detail, test=None):
        if self.current is None:
            self.records.append({"id": test.id() if test else "worker_error", "status": status,
                                 "details": [detail], "duration_ms": 0})
        else:
            self.current["status"] = status
            self.current["details"].append(detail)

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.mark("failed", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self.mark("error", self._exc_info_to_string(err, test), test)

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.mark("skipped", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.mark("expected_failure", self._exc_info_to_string(err, test))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.mark("unexpected_success", "expected failure unexpectedly passed")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.mark("failed", f"{subtest.id()}\n{self._exc_info_to_string(err, test)}")


def offline_boundaries(stack):
    violations = []
    local = threading.local()
    original_socketpair = socket.socketpair

    def event_loop_socketpair(*args, **kwargs):
        # Windows 的 asyncio 用 localhost socketpair 唤醒事件循环。
        # 仅在创建这对内部 socket 的调用期间放行，不开放业务 TCP 请求。
        local.creating_socketpair = True
        try:
            return original_socketpair(*args, **kwargs)
        finally:
            local.creating_socketpair = False

    stack.enter_context(patch.object(socket, "socketpair", event_loop_socketpair))

    def guard(original):
        def guarded(sock, *args, **kwargs):
            if sock.family in (socket.AF_INET, socket.AF_INET6) and not getattr(local, "creating_socketpair", False):
                violations.append("ExternalNetworkAttempt")
                raise RuntimeError("HARNESS_OFFLINE: external network access is disabled")
            return original(sock, *args, **kwargs)
        return guarded

    for name in ("connect", "connect_ex", "sendto"):
        stack.enter_context(patch.object(socket.socket, name, guard(getattr(socket.socket, name))))
    from sqlalchemy.engine import Engine
    original_db_connect = Engine.connect

    def sqlite_only(engine, *args, **kwargs):
        if engine.dialect.name != "sqlite":
            violations.append("ExternalDatabaseAttempt")
            raise RuntimeError("HARNESS_OFFLINE: only isolated SQLite connections are allowed")
        return original_db_connect(engine, *args, **kwargs)

    stack.enter_context(patch.object(Engine, "connect", sqlite_only))
    return violations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("modules", nargs="+")
    args = parser.parse_args()
    # 保留 assertLogs 对业务错误日志的验证能力，只关闭控制台输出。
    root_logger = logging.getLogger()
    root_logger.handlers[:] = [logging.NullHandler()]
    root_logger.setLevel(logging.CRITICAL)
    with ExitStack() as stack:
        violations = offline_boundaries(stack)
        suite = unittest.defaultTestLoader.loadTestsFromNames(args.modules)
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=0, resultclass=RecordingResult).run(suite)
    payload = {
        "tests": result.records, "tests_run": result.testsRun,
        "passed": sum(item["status"] == "passed" for item in result.records),
        "successful": result.testsRun > 0 and not violations and all(item["status"] == "passed" for item in result.records),
        "boundary_violations": violations,
        "worker_output": stream.getvalue(),
    }
    args.result.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if payload["successful"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
