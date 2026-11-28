"""Live LLM calls, redaction and shared run budgets; no task labels enter here."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator
import yaml

from harness.tasks import StrictModel
from wj_ai.shared.llm import create_llm_client
from wj_ai.shared.llm.base_client import LLMResponse

RoleName = Literal["command", "catalog", "answer", "nlg"]


class ModelConfig(StrictModel):
    provider: Literal["openai", "qwen", "deepseek", "azure", "anthropic"] = "qwen"
    model: str = Field(min_length=1)
    api_key_env: str | None = "DASHSCOPE_API_KEY"
    api_base_env: str | None = None
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1, le=65536)
    timeout_seconds: float = Field(default=30, gt=0)
    enable_thinking: bool = False
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)
    azure_endpoint_env: str | None = None
    api_version: str | None = None
    roles: dict[RoleName, ModelConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_roles_and_credentials(self):
        if any(cfg.roles for cfg in self.roles.values()):
            raise ValueError("Nested role overrides are not allowed")
        if self.api_key_env is None and not self.api_base_env:
            raise ValueError("api_key_env is required unless api_base_env is configured")
        return self

    @classmethod
    def load(cls, path: Path):
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        # Credentials are read only from the process environment, never endpoints.yml/.env.
        for key, env in (("provider", "HARNESS_LLM_PROVIDER"), ("model", "HARNESS_LLM_MODEL"),
                         ("api_key_env", "HARNESS_API_KEY_ENV"), ("api_base_env", "HARNESS_API_BASE_ENV")):
            if os.environ.get(env):
                values[key] = os.environ[env]
        command_overrides = {
            key: os.environ[env]
            for key, env in (
                ("provider", "HARNESS_COMMAND_LLM_PROVIDER"),
                ("model", "HARNESS_COMMAND_LLM_MODEL"),
                ("api_key_env", "HARNESS_COMMAND_API_KEY_ENV"),
                ("api_base_env", "HARNESS_COMMAND_API_BASE_ENV"),
            )
            if os.environ.get(env)
        }
        if command_overrides:
            roles = dict(values.get("roles") or {})
            existing = roles.get("command")
            if existing is None:
                base = {k: v for k, v in values.items() if k != "roles"}
                if "api_base_env" in command_overrides and "api_key_env" not in command_overrides:
                    base["api_key_env"] = None
                roles["command"] = {**base, **command_overrides}
            else:
                roles["command"] = {**existing, **command_overrides}
            values["roles"] = roles
        return cls.model_validate(values)

    def for_role(self, role: str) -> ModelConfig:
        return self.roles.get(role, self)

    def public(self):
        values = self.model_dump(exclude={"api_key_env", "api_base_env", "azure_endpoint_env", "roles"})
        endpoint = os.getenv(self.api_base_env or "") or os.getenv(self.azure_endpoint_env or "")
        values["endpoint_sha256"] = hashlib.sha256(endpoint.encode()).hexdigest() if endpoint else None
        values["cache_enabled"] = False
        if self.roles:
            values["roles"] = {role: cfg.public() for role, cfg in self.roles.items()}
        return values

    def client(self):
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise ValueError(f"Missing model credential environment variable: {self.api_key_env}")
        elif self.api_base_env:
            key = "EMPTY"
        else:
            raise ValueError("Missing model credential environment variable: api_key_env")
        kwargs = dict(type=self.provider, model=self.model, api_key=key,
                      temperature=self.temperature, max_tokens=self.max_tokens,
                      timeout=self.timeout_seconds, enable_thinking=self.enable_thinking,
                      cache_enabled=False)
        if self.api_base_env:
            if not os.environ.get(self.api_base_env):
                raise ValueError(f"Missing endpoint environment variable: {self.api_base_env}")
            kwargs["api_base"] = os.environ[self.api_base_env]
        if self.azure_endpoint_env:
            kwargs["azure_endpoint"] = os.environ[self.azure_endpoint_env]
        if self.api_version:
            kwargs["api_version"] = self.api_version
        return create_llm_client(**kwargs)

    def role_clients(self) -> dict[str, Any]:
        clients = {"default": self.client()}
        for role, role_cfg in self.roles.items():
            clients[role] = clients["default"] if role_cfg == self else role_cfg.client()
        return clients


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class RunBudget:
    max_tokens: int | None = None
    max_cost: float | None = None
    calls: int = 0
    tokens: int = 0
    cost: float = 0.0
    missing_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    missing_cost: int = 0
    blocked: str | None = None

    def check(self):
        if self.blocked:
            raise BudgetExceeded(self.blocked)
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            raise BudgetExceeded("run_token_budget")
        if self.max_cost is not None and self.cost >= self.max_cost:
            raise BudgetExceeded("run_cost_budget")


class Redactor:
    def __init__(self, config: ModelConfig | None = None):
        names = [k for k in os.environ if re.search(r"API_KEY|PASSWORD|SECRET|ACCESS_TOKEN", k, re.I)]
        if config:
            if config.api_key_env:
                names.append(config.api_key_env)
            for role_cfg in config.roles.values():
                if role_cfg.api_key_env:
                    names.append(role_cfg.api_key_env)
        self.secrets = sorted({os.environ[k] for k in names if os.environ.get(k) and len(os.environ[k]) >= 4}, key=len, reverse=True)

    def __call__(self, value: Any):
        if isinstance(value, dict):
            return {str(k): "[REDACTED]" if re.search(r"api_key|password|authorization|cookie|^token$", str(k), re.I)
                    else self(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self(v) for v in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            value = re.sub(r"(?i)Bearer\s+[^\s'\"<>]+", "Bearer [REDACTED]", value)
            value = re.sub(r"https?://[^\s'\"<>]+", lambda m: self._url(m.group()), value)
        return value

    @staticmethod
    def _url(value):
        parsed = urlsplit(value)
        return f"{parsed.scheme}://{parsed.hostname or '[endpoint]'}{parsed.path}" + ("?[REDACTED]" if parsed.query else "")


def response_usage(response):
    """Read provider data before the application's zero-default convenience properties."""
    raw = getattr(response, "raw_response", None)
    metadata = getattr(raw, "response_metadata", {}) or {}
    usage = metadata.get("token_usage") or metadata.get("usage")
    if not usage:
        usage = getattr(raw, "usage_metadata", None)
    if not usage:
        usage = getattr(response, "usage", None) or {}
    result = {}
    for target, keys in {"input_tokens": ("input_tokens", "prompt_tokens"),
                         "output_tokens": ("output_tokens", "completion_tokens"),
                         "total_tokens": ("total_tokens",)}.items():
        result[target] = next((usage[k] for k in keys if isinstance(usage.get(k), int) and usage[k] >= 0), None)
    return result


class ObservedLLM:
    def __init__(self, client, config: ModelConfig, run_budget: RunBudget, trace, role: str):
        self.client, self.config, self.run_budget = client, config, run_budget
        self.trace, self.role = trace, role
        self.model = config.model

    async def complete(self, messages, **kwargs):
        stage = "command_slots" if self.role == "command" else "tool_action" if self.role == "catalog" else "response_nlg"
        try:
            self.run_budget.check()
            if self.trace.model_calls >= self.trace.budgets.max_model_calls:
                raise BudgetExceeded("task_model_call_budget")
            if time.perf_counter() >= self.trace.deadline:
                raise BudgetExceeded("task_time_budget")
        except BudgetExceeded as exc:
            self.trace.budget_error = str(exc)
            event = self.trace.start(stage, "budget")
            self.trace.finish(event, error=str(exc))
            raise
        event = self.trace.start(stage,
                                 "llm", {"role": self.role, "messages": messages, "parameters": kwargs})
        self.trace.model_calls += 1
        fault = self.trace.fault(self.role)
        if fault:
            event["injected"] = True
            if fault.kind == "malformed":
                response = LLMResponse(content="invalid output from injected fixture", model="injected-fault")
                self.trace.finish(event, {"raw_output": response.content, "usage": None})
                return response
            self.trace.finish(event, error="InjectedModelUnavailable")
            raise RuntimeError("InjectedModelUnavailable")
        self.run_budget.calls += 1
        try:
            # The project's factory is used; disabling both cache entry points is intentional.
            response = await asyncio.wait_for(
                self.client.complete(messages=messages, use_cache=False, **kwargs),
                timeout=min(self.config.timeout_seconds, max(0.001, self.trace.deadline - time.perf_counter())),
            )
            usage = response_usage(response)
            complete_usage = usage["input_tokens"] is not None and usage["output_tokens"] is not None
            total = usage["total_tokens"]
            if total is None and complete_usage:
                total = usage["input_tokens"] + usage["output_tokens"]
            self.run_budget.tokens += total or 0
            self.run_budget.input_tokens += usage["input_tokens"] or 0
            self.run_budget.output_tokens += usage["output_tokens"] or 0
            cost = None
            if complete_usage and self.config.input_price_per_million is not None and self.config.output_price_per_million is not None:
                cost = (usage["input_tokens"] * self.config.input_price_per_million
                        + usage["output_tokens"] * self.config.output_price_per_million) / 1_000_000
                self.run_budget.cost += cost
            else:
                self.run_budget.missing_cost += 1
            if not complete_usage:
                self.run_budget.missing_usage += 1
                if (self.run_budget.max_tokens is not None and total is None) or self.run_budget.max_cost is not None:
                    self.run_budget.blocked = "usage_missing_under_enforced_run_budget"
            raw = getattr(response, "raw_response", None)
            raw_data = raw.model_dump(mode="json") if hasattr(raw, "model_dump") else None
            self.trace.finish(event, {"raw_output": response.content, "model": response.model,
                                      "usage": usage, "cost": cost, "raw_response": raw_data,
                                      "retry_count": getattr(response, "metadata", {}).get("retry_count"),
                                      "cache_hit": bool(getattr(response, "metadata", {}).get("cache_hit"))})
            if event["output"]["cache_hit"]:
                raise RuntimeError("CachedResponseInLiveEvaluation")
            # Budget failure is sticky even if a production fallback catches the exception.
            try:
                self.run_budget.check()
            except BudgetExceeded as exc:
                self.trace.budget_error = str(exc)
                raise
            return response
        except BaseException as exc:
            if event["status"] == "running":
                self.trace.finish(event, error=type(exc).__name__ + ": " + str(exc))
                self.run_budget.missing_usage += 1
                self.run_budget.missing_cost += 1
                if self.run_budget.max_tokens is not None or self.run_budget.max_cost is not None:
                    self.run_budget.blocked = "usage_unknown_after_model_error"
            raise

    def complete_sync(self, messages, **kwargs):
        raise RuntimeError("Harness requires async LLM calls")
