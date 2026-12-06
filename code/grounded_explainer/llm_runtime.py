from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .credentials import load_key


GENERATION_MODEL = "gpt-6.1-sol"
CHAT_MODEL = "gpt-6-luna"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "llm.yaml"
LEDGER_PATH = Path(__file__).resolve().parents[1] / ".state" / "api_budget.sqlite"
# Standard short-context USD per million tokens; source pinned in every request record.
PRICING = {
    "gpt-6.1-sol": {"input": 2.0, "cached_input": 0.10, "input_reservation": 2.50, "output": 10.0},
    "gpt-6-sol": {"input": 2.0, "cached_input": 0.20, "input_reservation": 2.50, "output": 10.0},
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "input_reservation": 0.125, "output": 0.50},
}
PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"
PRICE_DATE = "2026-10-14"


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1
    generation_model: str = GENERATION_MODEL
    chat_model: str = CHAT_MODEL
    generation_reasoning: str = "low"
    chat_reasoning: str = "none"
    generation_max_output_tokens: int = Field(default=8192, ge=256, le=16384)
    chat_max_output_tokens: int = Field(default=2048, ge=256, le=4096)
    route_max_output_tokens: int = Field(default=512, ge=128, le=1024)
    request_timeout_seconds: float = Field(default=120.0, gt=0, le=180)
    budget_id: str = "pilot_20261014_sol_luna"
    budget_usd: float = Field(default=1.0, gt=0, le=5.0)
    project_budget_usd: float = Field(default=5.0, gt=0, le=5.0)

    def check_capabilities(self) -> None:
        if self.generation_model not in {GENERATION_MODEL, "gpt-6-sol"}:
            raise ValueError("Generation model must be gpt-6.1-sol or gpt-6-sol; no silent substitution is allowed.")
        if self.chat_model != CHAT_MODEL:
            raise ValueError("The approved dialogue profile uses gpt-6-luna.")
        allowed = {"low", "medium", "high", "xhigh", "max"}
        if self.generation_reasoning not in allowed:
            raise ValueError("Sol generation reasoning must be low, medium, high, xhigh, or max.")
        if self.chat_reasoning not in {"none", "low"}:
            raise ValueError("The low-cost dialogue profile permits none or low reasoning.")


def load_config(path: Path | None = None) -> LLMConfig:
    selected = path or DEFAULT_CONFIG
    config = LLMConfig.model_validate(yaml.safe_load(selected.read_text(encoding="utf-8")))
    config.check_capabilities()
    return config


def safe_error(exc: Exception) -> str:
    # Provider exception bodies can contain secrets or echoed request data. Preserve only type and status.
    status = getattr(exc, "status_code", None)
    return f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")


class BudgetExceeded(RuntimeError):
    pass


class ProviderFailure(RuntimeError):
    def __init__(self, reason: str, record: dict[str, Any]):
        super().__init__(reason)
        self.record = record


class BudgetLedger:
    """Cumulative request reservations shared by run, ask, chat, and pilot across processes."""
    def __init__(self, config: LLMConfig, path: Path = LEDGER_PATH):
        self.config = config
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS budgets (id TEXT PRIMARY KEY, cap INTEGER NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, budget_id TEXT, amount INTEGER, status TEXT)")
            cap = round(config.budget_usd * 1_000_000)
            connection.execute("INSERT OR IGNORE INTO budgets VALUES (?, ?)", (config.budget_id, cap))
            stored = connection.execute("SELECT cap FROM budgets WHERE id = ?", (config.budget_id,)).fetchone()[0]
            if stored != cap:
                raise ValueError("A budget ID cannot be reused with a changed spending cap.")

    def reserve(self, maximum_cost: float) -> str:
        amount = math.ceil(maximum_cost * 1_000_000)
        call_id = uuid.uuid4().hex
        with sqlite3.connect(self.path, timeout=15) as connection:
            connection.execute("BEGIN IMMEDIATE")
            used = connection.execute("SELECT COALESCE(SUM(amount), 0) FROM calls WHERE budget_id = ?",
                                      (self.config.budget_id,)).fetchone()[0]
            project_used = connection.execute("SELECT COALESCE(SUM(amount), 0) FROM calls").fetchone()[0]
            if project_used + amount > round(self.config.project_budget_usd * 1_000_000):
                raise BudgetExceeded("The request exceeds the cumulative $5 project envelope, including prior attempts and reservations.")
            if used + amount > round(self.config.budget_usd * 1_000_000):
                raise BudgetExceeded("The request exceeds the remaining phase budget.")
            connection.execute("INSERT INTO calls VALUES (?, ?, ?, ?)",
                               (call_id, self.config.budget_id, amount, "reserved"))
        return call_id

    def settle(self, call_id: str, cost: float | None, status: str) -> None:
        with sqlite3.connect(self.path) as connection:
            if cost is None:
                connection.execute("UPDATE calls SET status = ? WHERE id = ?", (status, call_id))
            else:
                connection.execute("UPDATE calls SET amount = ?, status = ? WHERE id = ?",
                                   (math.ceil(cost * 1_000_000), status, call_id))

    def summary(self) -> dict[str, Any]:
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute("SELECT amount, status FROM calls WHERE budget_id = ?",
                                      (self.config.budget_id,)).fetchall()
            all_rows = connection.execute("SELECT amount, status FROM calls").fetchall()
        phase_accounted = sum(amount for amount, _ in rows) / 1_000_000
        rows = all_rows
        accounted = sum(amount for amount, _ in all_rows) / 1_000_000
        return {"budget_id": self.config.budget_id, "cap_usd": self.config.budget_usd,
                "project_cap_usd": self.config.project_budget_usd, "phase_accounted_or_reserved_usd": phase_accounted,
                "accounted_or_reserved_usd": accounted,
                "remaining_usd": max(0.0, min(self.config.budget_usd - phase_accounted, self.config.project_budget_usd - accounted)),
                "reconciled_estimated_cost_usd": sum(amount for amount, status in rows if status == "settled") / 1_000_000,
                "unreconciled_reserved_cost_usd": sum(amount for amount, status in rows if status != "settled") / 1_000_000,
                "request_count": len(rows), "unreconciled_count": sum(status != "settled" for _, status in rows),
                "scope": "Local application calls only; not an API account-balance reading."}


class StructuredClient:
    def __init__(self, config: LLMConfig, *, client=None, ledger: BudgetLedger | None = None):
        self.config = config
        if client is None:
            from openai import OpenAI
            try:
                key = load_key()
            except (RuntimeError, OSError):
                raise ProviderFailure('credential_unavailable', {'response_status': 'unavailable',
                    'failure_category': 'credential_unavailable', 'reason': 'The encrypted key cannot be read in the current Windows user context.'}) from None
            if not key:
                raise ProviderFailure('credential_unavailable', {'response_status': 'unavailable',
                    'failure_category': 'credential_unavailable', 'reason': 'No configured OpenAI API credential is available.'})
            client = OpenAI(api_key=key, timeout=config.request_timeout_seconds, max_retries=0)
        self.client = client
        self.ledger = ledger or BudgetLedger(config)

    def parse(self, *, operation: str, model: str, instructions: str, payload: dict,
              output_type: type[BaseModel], effort: str, max_output_tokens: int) -> tuple[Any, dict[str, Any]]:
        from openai.lib._pydantic import to_strict_json_schema

        schema = to_strict_json_schema(output_type)
        request = {"model": model, "instructions": instructions,
                   "input": json.dumps(payload, sort_keys=True, ensure_ascii=False),
                   "text": {"format": {"type": "json_schema", "name": output_type.__name__,
                                        "schema": schema, "strict": True}}}
        record: dict[str, Any] = {"operation": operation, "requested_model": model, "provider": "openai",
                                  "schema_name": output_type.__name__, "reasoning_effort": effort,
                                  "max_output_tokens": max_output_tokens, "service_tier": "default",
                                  "price_source": PRICE_SOURCE, "price_date": PRICE_DATE,
                                  "rates_per_million": PRICING[model], "budget_id": self.config.budget_id,
                                  "started_at_utc": datetime.now(UTC).isoformat()}
        started = time.perf_counter()
        call_id = None
        response_received = False
        try:
            count = self.client.responses.input_tokens.count(**request)
            count_value = int(count.input_tokens)
            if count_value < 0 or count_value > 16000:
                raise ValueError("Pilot input exceeds the 16,000-token maximum.")
            rates = PRICING[model]
            reservation = (count_value * rates["input_reservation"] + max_output_tokens * rates["output"]) / 1_000_000
            call_id = self.ledger.reserve(reservation)
            record.update({"input_tokens_preflight": count_value, "reserved_cost_usd": reservation,
                           "budget_call_id": call_id})
            response = self.client.responses.create(**request, reasoning={"effort": effort},
                                                   max_output_tokens=max_output_tokens, service_tier="default", store=False)
            response_received = True
            usage = getattr(response, "usage", None)
            usage_record = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else None
            record.update({"returned_model": getattr(response, "model", None),
                           "request_id": getattr(response, "id", None),
                           "http_request_id": getattr(response, "_request_id", None),
                           "response_status": getattr(response, "status", None), "usage": usage_record,
                           "raw_output": getattr(response, "output_text", "")})
            if usage_record is not None:
                cached = int((usage_record.get("input_tokens_details") or {}).get("cached_tokens", 0))
                written = int((usage_record.get("input_tokens_details") or {}).get("cache_write_tokens", 0))
                inputs = int(usage_record["input_tokens"])
                outputs = int(usage_record["output_tokens"])
                cost = ((inputs - cached - written) * rates["input"] + written * rates["input_reservation"] + cached * rates["cached_input"]
                        + outputs * rates["output"]) / 1_000_000
                record["estimated_cost_usd"] = cost
                # Output tokens already include reasoning; do not count them again.
                self.ledger.settle(call_id, cost, "settled")
            else:
                self.ledger.settle(call_id, None, "usage_unavailable")
            returned = record.get("returned_model")
            if not returned or not (returned == model or returned.startswith(model + "-")):
                raise ValueError("The API returned an unexpected model identifier.")
            if record["response_status"] != "completed":
                raise ValueError("The response was incomplete or refused.")
            parsed = output_type.model_validate_json(record["raw_output"])
            record["latency_seconds"] = time.perf_counter() - started
            return parsed, record
        except Exception as exc:
            if call_id and not response_received:
                self.ledger.settle(call_id, None, "outcome_unknown")
            record.update({"failure_reason": safe_error(exc), "latency_seconds": time.perf_counter() - started})
            if "response_status" not in record:
                record["response_status"] = "unavailable"
            from pydantic import ValidationError
            status = getattr(exc, 'status_code', None)
            record['failure_category'] = ('budget_exhausted' if isinstance(exc, BudgetExceeded) else
                'schema_invalid' if isinstance(exc, ValidationError) else
                'credential_rejected' if status in {401, 403} else
                'rate_limited' if status == 429 else
                'incomplete_response' if record['response_status'] == 'incomplete' else 'provider_failure')
            if response_received and any(getattr(content, 'type', None) == 'refusal'
                                        for item in getattr(response, 'output', []) for content in getattr(item, 'content', [])):
                record['failure_category'] = 'model_refusal'
            raise ProviderFailure(safe_error(exc), record) from None
