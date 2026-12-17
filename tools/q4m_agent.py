#!/usr/bin/env python3
"""Local stdlib coding harness. Only the controller can certify a task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import secrets
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from .q4m_broker import StaleRevision, VerifyCommand, WorkspaceBroker, path_parts
else:
    from q4m_broker import StaleRevision, VerifyCommand, WorkspaceBroker, path_parts

# Kept strictly identical across all build tasks so Slice 7's single-slot
# host-RAM prefix snapshot (>= 64 tokens) hits on every task switch.
BUILDER_SYSTEM_PROMPT = (
    "You are q4m-agent, a disciplined local software engineering agent running on qwen4-metal. "
    "You work strictly inside the target workspace using the provided function tools: "
    "list_files, read_file, write_file, edit_file, run_verify, and finish_task.\n"
    "Rules:\n"
    "1. Inspect existing files with read_file before modifying or referencing them.\n"
    "2. Use write_file to create new files (complete, runnable, no placeholders/TODOs), "
    "and use edit_file for targeted fixes to existing files instead of rewriting them from scratch.\n"
    "3. Use run_verify with the assigned verify_id after the last edit.\n"
    "4. If a command fails, read the exact traceback/error, fix the root cause with edit_file or write_file, and re-run.\n"
    "5. Do not repeat identical passing commands. Once every required file exists and verification exits 0, call finish_task immediately.\n"
    "6. Keep responses concise and action-oriented; emit tool calls directly."
)

PLANNER_SYSTEM_PROMPT = (
    "You are a concise staff software architect decomposing an engineering goal into small, "
    "independently verifiable tasks for a local coding agent. Keep your reasoning brief (<250 words). "
    "Use 1 to 8 tasks, unique ids, explicit relative target files and registered verification ids. "
    "Only use scope=workspace with files=[] if exact targets cannot be specified. "
    "Return ONLY JSON of this form:\n"
    '{"tasks":[{"id":"T1","title":"...","files":["..."],"depends_on":[],'
    '"verify_id":"...","acceptance":"..."}]}'
)

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside a workspace directory (relative path, default '.').",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative directory path"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines [start_line, end_line] (1-based, max 250 lines) of a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file inside the workspace with full file contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Complete UTF-8 file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact unique substring inside an existing UTF-8 file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "expected_revision": {"type": "string", "description": "Revision returned by read_file"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace (must occur once)"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_verify",
            "description": "Run a registered verification profile on the current revision.",
            "parameters": {
                "type": "object",
                "properties": {"verify_id": {"type": "string"}},
                "required": ["verify_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Mark the current task complete after writing and verifying all deliverables.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of files and symbols created"},
                },
                "required": ["summary"],
            },
        },
    },
]


SHELL_TOOL = {"type": "function", "function": {
    "name": "run_cmd", "description": "Unsafe shell with workspace as cwd.",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
}}


def validate_base_url(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost")
            or parsed.username is not None or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("expected a loopback HTTP endpoint")
    return "http://127.0.0.1" + (f":{parsed.port}" if parsed.port is not None else "")


def truncate_output(text: str, max_chars: int = 4000) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars < 100:
        return text[:max_chars]
    head = max_chars // 2 - 40
    tail = max_chars - head - 60
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars truncated] ...\n{text[-tail:]}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(req.full_url, code, f"Refusing HTTP redirect to {newurl}", headers, fp)


class LocalLLMClient:
    """Minimal stdlib HTTP client for qwen4-metal /health and /v1/chat/completions."""

    def __init__(self, base_url: str, timeout=600, auth_token=""):
        self.base_url = validate_base_url(base_url)
        self.timeout = timeout
        self.deadline = None
        self._headers = {"Content-Type": "application/json"}
        if auth_token:
            self._headers["Authorization"] = "Bearer " + auth_token
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())

    def _request(self, route, payload=None):
        req = urllib.request.Request(self.base_url + route, headers=self._headers,
                                     data=json.dumps(payload).encode() if payload is not None else None)
        timeout = 15 if payload is None else self.timeout
        if self.deadline is not None:
            timeout = min(timeout, self.deadline - time.monotonic())
            if timeout <= 0:
                raise TimeoutError
        with self._opener.open(req, timeout=timeout) as resp:
            return json.load(resp)

    def health(self):
        return self._request("/health")

    @staticmethod
    def _thinking(think, reasoning_effort):
        if reasoning_effort is None:
            return {"think": bool(think)}
        if reasoning_effort not in ("off", "low", "high", "xhigh"):
            raise ValueError("invalid reasoning effort")
        if think is not None and think != (reasoning_effort != "off"):
            raise ValueError("conflict thinking settings")
        return {"reasoning_effort": reasoning_effort}

    def tokenize(self, messages, tools, think=None, reasoning_effort=None):
        payload = dict(messages=messages, tools=tools, **self._thinking(think, reasoning_effort))
        try:
            return self._request("/api/tokenize", payload)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code != 404:
                raise
            return {"tokens": len(json.dumps(payload)) // 2}

    def chat_completions(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        think: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            **self._thinking(think, reasoning_effort),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return self._request("/v1/chat/completions", payload)


def extract_fallback_tool_calls(content: Optional[str], step: int) -> List[Dict[str, Any]]:
    """Recover read-only JSON or Qwen4 XML calls from a normally stopped text reply."""
    if not isinstance(content, str) or "<tool_call>" not in content:
        return []
    out: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = content.find("<tool_call>", pos)
        if idx == -1:
            break
        pos = idx + len("<tool_call>")
        start = pos
        while start < len(content) and content[start].isspace():
            start += 1
        if content.startswith("<function=", start):
            end = content.find("</tool_call>", start)
            if end == -1:
                break
            pos = end + len("</tool_call>")
            block = content[start:end].strip()
            match = re.fullmatch(r"<function=([^<>\s]+)>\r?\n(.*)</function>", block, re.S)
            if not match:
                continue
            name, body = match.groups()
            args = {}
            offset = 0
            for param in re.finditer(r"<parameter=([^<>\r\n]+)>\r?\n(.*?)\r?\n</parameter>\r?\n", body, re.S):
                key, value = param.groups()
                if param.start() != offset or key in args or "<parameter=" in value:
                    break
                try:
                    args[key] = json.loads(value)
                except ValueError:
                    args[key] = value
                offset = param.end()
            if offset != len(body):
                continue
            obj = {"name": name, "arguments": args}
        else:
            try:
                obj, pos = decoder.raw_decode(content, start)
            except json.JSONDecodeError:
                continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if name not in ("list_files", "read_file") or set(obj) - {"name", "arguments"}:
            continue
        args = obj.get("arguments", {})
        if isinstance(args, dict):
            args_str = json.dumps(args)
        elif isinstance(args, str):
            try:
                parsed_args = json.loads(args)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed_args, dict):
                continue
            args_str = args
        else:
            continue
        out.append(
            {
                "id": f"call_fb_{step}_{len(out)}",
                "type": "function",
                "function": {"name": name.strip(), "arguments": args_str},
            }
        )
    return out


def extract_plan_tasks(raw_text: str, goal: str) -> List[Dict[str, Any]]:
    """Extracts structured tasks from planner output (fenced JSON or raw JSON object)."""
    text = raw_text or ""
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    candidates: List[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL):
        candidates.append(m.group(1))
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        tasks = obj.get("tasks") if isinstance(obj, dict) else None
        if isinstance(tasks, list):
            return tasks
    raise ValueError("expected a JSON task plan")


def validate_plan_tasks(tasks, verify_ids, default_verify_id=None):
    """Validate the entire plan before any side effect. Stable topological order."""
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 8:
        raise ValueError("plan requires 1..8 tasks")
    pending = {}
    for raw in tasks:
        if not isinstance(raw, dict) or set(raw) - {
            "id", "title", "files", "scope", "depends_on", "verify_id", "acceptance", "constraints"
        }:
            raise ValueError("invalid task fields")
        tid = raw.get("id")
        if not isinstance(tid, str) or not tid.strip() or tid in pending or tid == "REPAIR":
            raise ValueError("invalid or duplicate task id")
        files = raw.get("files", [])
        scope = raw.get("scope", "files")
        if (not isinstance(files, list) or (scope, bool(files)) not in (("files", True), ("workspace", False))
                or any(not isinstance(f, str) for f in files) or len(files) != len(set(files))):
            raise ValueError("explicit workspace scope or target files required")
        for path in files:
            path_parts(path)
        depends = raw.get("depends_on", [])
        if (not isinstance(depends, list) or any(not isinstance(d, str) for d in depends)
                or len(set(depends)) != len(depends)):
            raise ValueError("invalid task dependencies")
        vid = raw.get("verify_id", default_verify_id)
        if not isinstance(vid, str) or vid not in verify_ids:
            raise ValueError("task requires a registered verify_id")
        task = dict(raw, id=tid, files=files, scope=scope, depends_on=depends, verify_id=vid)
        task.setdefault("title", tid)
        if any(not isinstance(task.get(k, ""), str) for k in ("title", "acceptance", "constraints")):
            raise ValueError("invalid task text")
        pending[tid] = task
    done = {}
    while pending:
        ready = next((k for k, t in pending.items() if set(t["depends_on"]) <= done.keys()), None)
        if ready is None:
            raise ValueError("unknown or cyclic dependency")
        done[ready] = pending.pop(ready)
    return list(done.values())


@dataclass
class AgentTelemetry:
    sandbox: bool = False
    tasks_total: int = 0
    tasks_completed: int = 0
    total_turns: int = 0
    total_tool_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    compactions: int = 0
    continuations: int = 0
    edits: int = 0
    loop_breaks: int = 0
    repair_attempts: int = 0
    elapsed_s: float = 0.0
    max_ctx: int = 4096
    final_verify_ok: bool = True
    task_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        ratio = (
            round(self.total_cached_tokens / self.total_prompt_tokens, 4)
            if self.total_prompt_tokens > 0
            else 0.0
        )
        return {
            "sandbox": self.sandbox,
            "tasks_total": self.tasks_total,
            "tasks_completed": self.tasks_completed,
            "total_turns": self.total_turns,
            "total_tool_calls": self.total_tool_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_ratio": ratio,
            "compactions": self.compactions,
            "continuations": self.continuations,
            "edits": self.edits,
            "loop_breaks": self.loop_breaks,
            "repair_attempts": self.repair_attempts,
            "max_ctx": self.max_ctx,
            "elapsed_s": round(self.elapsed_s, 2),
            "final_verify_ok": self.final_verify_ok,
            "task_results": self.task_results,
        }


class Cancelled(Exception):
    pass


class Control:
    """Bounded nonblocking line parser. Only the outstanding approval can be answered."""
    def __init__(self, fd=None):
        self.fd = fd
        self.buffer = b""
        self.discard = False
        self.cancelled = False
        if fd is not None:
            os.set_blocking(fd, False)
            os.set_inheritable(fd, False)

    def poll(self, pending=None):
        decision = None
        for _ in range(8):  # bound work even with a constantly writable sender
            if self.fd is None:
                break
            try:
                data = os.read(self.fd, 4096)
            except BlockingIOError:
                break
            if not data:
                self.cancelled = True
                self.close()
                break
            lines = (self.buffer + data).split(b"\n")
            self.buffer = lines.pop()
            for raw in lines:
                if self.discard or len(raw) > 4096:
                    self.discard = False
                    continue
                try:
                    obj = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("cmd") == "cancel":
                    self.cancelled = True
                elif pending and obj.get("id") == pending and obj.get("cmd") in ("approve", "decline"):
                    decision = obj["cmd"] == "approve"
            if len(self.buffer) > 4096:
                self.buffer = b""
                self.discard = True
        return decision

    def stopped(self):
        self.poll()
        return self.cancelled

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class Events:
    """Only controller-generated identifiers, counters and fixed enums cross this boundary."""
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.start = time.monotonic()
        self.run_id = secrets.token_hex(12)
        self.seq = 0
        self.task_id = None
        self.broker = None

    def emit(self, kind, **data):
        if not self.enabled:
            return
        self.seq += 1
        event = dict(v=1, run_id=self.run_id, seq=self.seq, type=kind,
                     elapsed_ms=int((time.monotonic() - self.start) * 1000),
                     task_id=self.task_id, revision=self.broker.workspace_revision if self.broker else 0,
                     data=data)
        line = json.dumps(event, separators=(",", ":"))
        if len(line) > 1024:
            event["data"] = {"truncated": True}
            line = json.dumps(event, separators=(",", ":"))
        print(line, flush=True)


@dataclass
class TaskStateRecord:
    goal: str = ""
    constraints: dict = field(default_factory=dict)
    statuses: dict = field(default_factory=dict)
    modified: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)
    advice: str = ""
    observations: list = field(default_factory=list)

    def messages(self, task, revision, turns, commands):
        facts = dict(goal=self.goal, constraints=self.constraints, plan=self.statuses, active_task=task,
                     workspace_revision=revision, modified_files=self.modified, verification=self.evidence,
                     failure_signatures=self.failures, remaining_turns=turns, remaining_commands=commands,
                     next_action=self.advice)
        if self.observations:
            facts["latest_tool_results"] = self.observations
        return [{"role": "system", "content": BUILDER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(facts, sort_keys=True, ensure_ascii=False)}]


class Q4MAgent:
    def __init__(self, client, broker, *, max_steps_per_task=12, repair_steps=4,
                 repair_max_cmds=4, repair_timeout_s=120, max_tokens=4096,
                 plan_max_tokens=2048, compact_ratio=.75, plan_think=True,
                 temperature=.1, verbose=True, events=None, control=None,
                 require_approval=False, no_disk_artifacts=False, default_verify_id=None,
                 fallback_recovery=True, reasoning_effort=None):
        self.client = client
        self.broker = broker
        self.max_steps_per_task = max_steps_per_task
        self.repair_steps = repair_steps
        self.repair_max_cmds = repair_max_cmds
        self.repair_timeout_s = repair_timeout_s
        self.max_tokens = max_tokens
        self.plan_max_tokens = plan_max_tokens
        self.compact_ratio = compact_ratio
        self.plan_think = plan_think
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.verbose = verbose
        self.tel = AgentTelemetry(sandbox=broker.sandbox)
        self.events = events or Events()
        self.events.broker = broker
        self.control = control or Control()
        self.require_approval = require_approval
        self.no_disk_artifacts = no_disk_artifacts
        self.default_verify_id = default_verify_id
        self.fallback_recovery = fallback_recovery
        self.tools = AGENT_TOOLS + ([SHELL_TOOL] if broker.allow_unsafe_shell else [])
        self.state = TaskStateRecord(evidence=broker.evidence)
        self.deadline = None
        self.remaining_commands = None
        self.reviewed_files = None
        self.previous_cap = False
        self.repair_failures = set()

    def _check(self):
        if self.control.stopped():
            raise Cancelled
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError

    def _approve(self, tool, path=None):
        if not self.require_approval:
            return True
        aid = secrets.token_hex(8)
        detail = {}
        if self.reviewed_files is not None and path is not None:
            detail["file_index"] = sorted(self.reviewed_files, key=str.encode).index(path)
        self.events.emit("approval.required", id=aid, tool=tool, **detail)
        while True:
            decision = self.control.poll(aid)
            if self.control.cancelled:
                raise Cancelled
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise TimeoutError
            if decision is not None or self.control.fd is None:
                return bool(decision)
            time.sleep(.025)

    def _usage(self, resp):
        usage = resp.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        self.previous_cap = details.get("turn_snap_skip_reason") == "cap"
        self.tel.total_turns += 1
        self.tel.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.tel.total_completion_tokens += int(usage.get("completion_tokens", 0))
        self.tel.total_cached_tokens += int(details.get("cached_tokens", 0))
        self.events.emit("model.finished", turn=self.tel.total_turns)
        self._check()

    def _count(self, messages):
        self._check()
        info = self.client.tokenize(messages=messages, tools=self.tools, reasoning_effort=self.reasoning_effort)
        n = info["tokens"]
        if type(n) is not int or n < 0:
            raise ValueError("invalid tokenizer count")
        if info.get("max_ctx"):
            self.tel.max_ctx = min(self.tel.max_ctx, int(info["max_ctx"]))
            self.state.constraints["max_ctx"] = self.tel.max_ctx
        cap = info.get("turn_snap_max_host_bytes", self.state.constraints.get("turn_snap_max_host_bytes"))
        capped = (info.get("turn_snap_eligible") is False and cap and
                  info.get("turn_snap_estimated_bytes", 0) > cap)
        return n, capped

    def _predict(self, messages, task, turns):
        n, capped = self._count(messages)
        ctx = self.tel.max_ctx
        reserve = min(self.max_tokens, max(1, ctx // 4))
        margin = 64
        projected = n + reserve + margin
        if (projected >= int(ctx * self.compact_ratio) or projected >= ctx
                or (turns > 0 and (self.previous_cap or capped))):
            # Preserve bounded excerpts of unconsumed tool results (added since
            # the last assistant turn) so predictive compaction never discards
            # file contents or tracebacks before the model sees them.
            tail = []
            for m in reversed(messages):
                if m.get("role") == "tool":
                    tail.append(m)
                else:
                    break
            tail.reverse()
            max_target = max(1, int(ctx * self.compact_ratio) - reserve - margin - 1)
            obs = []
            if tail:
                for cap_chars in (1024, 512, 256, 0):
                    cand = []
                    per = cap_chars // len(tail) if cap_chars > 0 else 0
                    if per >= 16:
                        for m in tail:
                            raw = str(m.get("content") or "")
                            t = len(raw) > per
                            cand.append({"tool": m.get("name", ""), "excerpt": truncate_output(raw, per),
                                         "truncated": t})
                    elif cap_chars > 0:
                        continue
                    self.state.observations = cand
                    trial = self.state.messages(task, self.broker.workspace_revision, turns, self.remaining_commands)
                    tn, _ = self._count(trial)
                    if tn <= max_target or cap_chars == 0:
                        obs = cand
                        messages, n = trial, tn
                        break
            else:
                self.state.observations = []
                messages = self.state.messages(task, self.broker.workspace_revision, turns, self.remaining_commands)
                n, _ = self._count(messages)
            self.state.observations = obs
            self.tel.compactions += 1
            self.events.emit("context.compacted", count=self.tel.compactions)
        budget = min(reserve, self.tel.max_ctx - n - margin - 1)
        if budget <= 0:
            raise ValueError("controller state exceeds context")
        return messages, budget

    def _missing(self, task):
        return [f for f in task["files"] if not self.broker.exists(f)]

    def _needed(self, task):
        self.broker.refresh()
        missing = self._missing(task)
        if missing:
            return "missing required target file(s): " + ", ".join(missing)
        vid = task["verify_id"]
        if not self.broker.verified(vid):
            failure = self.state.failures.get(vid)
            hint = f"Fix failure {failure} before retrying. " if failure else ""
            return hint + f"Need run_verify({vid}) pass on workspace revision {self.broker.workspace_revision}."
        return ""

    def _command(self, name, args, *, force=False):
        vid = args.get("verify_id")
        if name == "run_verify":
            self.broker.refresh()
            if vid not in self.broker.commands:
                return {"error": "unknown verify_id"}
            last = self.state.evidence.get(vid)
            if last and last["tested_revision"] == self.broker.workspace_revision:
                if not last["passed"]:
                    return dict(last, blocked="fix failure before retrying on a new revision")
                if not force:
                    return last
        if self.remaining_commands is not None:
            if not self.remaining_commands:
                raise TimeoutError
            self.remaining_commands -= 1
        if not self._approve(name):
            return {"error": "declined"}
        self._check()
        timeout = max(.001, self.deadline - time.monotonic()) if self.deadline else None
        if name == "run_cmd":
            result = self.broker.run_cmd(args["cmd"], timeout_s=timeout)
        else:
            result = self.broker.run_verify(vid, timeout_s=timeout)
            self.events.emit("verification.finished", passed=result["passed"],
                             tested_revision=result["tested_revision"], exit_code=result["exit_code"])
            if result["passed"]:
                self.state.failures.pop(vid, None)
            else:
                sig = result["failure_signature"]
                self.state.failures[vid] = sig
                if self.deadline is not None:
                    if sig in self.repair_failures:
                        raise TimeoutError
                    self.repair_failures.add(sig)
        self._check()
        return result

    def _tool(self, name, args, task):
        if name in ("run_verify", "run_cmd"):
            return self._command(name, args)
        if self.reviewed_files is not None:
            if name == "list_files":
                return {"files": sorted(self.reviewed_files)}
            if args.get("path") not in self.reviewed_files:
                return {"error": "outside reviewed scope"}
        if name in ("write_file", "edit_file"):
            path = args["path"]
            if task["files"] and path not in task["files"]:
                return {"error": "outside task scope"}
            if not self._approve(name, path):
                return {"error": "declined"}
            self._check()
            result = getattr(self.broker, name)(**args)
            if result.get("ok") and not result["unchanged"]:
                self.state.modified[path] = result["revision"]
                self.tel.edits += int(name == "edit_file")
                self.events.emit("change.applied", tool=name)
            return result
        if name == "read_file":
            return self.broker.read_file(**args)
        if name == "list_files":
            return self.broker.list_files(**args)
        raise ValueError("unknown tool")

    def _parse_tool_args(self, raw_args: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        try:
            if isinstance(raw_args, dict):
                args = raw_args
            else:
                args = json.loads(raw_args)
            if not isinstance(args, dict):
                return None, json.dumps({"error": "arguments must decode to a JSON object"})
            return args, None
        except (ValueError, TypeError, RecursionError) as exc:
            return None, json.dumps({"error": f"invalid JSON arguments: {exc}"})

    def _validate_turn_tool_calls(self, calls: Any) -> Optional[str]:
        """Check the entire batch against the advertised schema before dispatch."""
        if not isinstance(calls, list):
            return "tool_calls must be an array"
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in self.tools}
        seen: Set[str] = set()
        for call in calls:
            if not isinstance(call, dict) or set(call) - {"id", "type", "function"}:
                return "invalid tool call fields"
            cid = call.get("id")
            if not isinstance(cid, str) or not cid.strip() or cid in seen:
                return "each tool call needs a unique non-empty string id"
            seen.add(cid)
            fn = call.get("function")
            if (call.get("type", "function") != "function" or not isinstance(fn, dict)
                    or set(fn) != {"name", "arguments"}):
                return f"{cid} requires a function with name and arguments"
            name = fn["name"]
            if not isinstance(name, str) or name not in schemas:
                return f"{cid} has an unknown tool name"
            schema = schemas[name]
            args, error = self._parse_tool_args(fn["arguments"])
            if args is None:
                return f"{cid} {error}"
            props = schema["properties"]
            if set(args) - set(props):
                return f"{cid} contains unknown arguments"
            for key, value in args.items():
                expected = {"string": str, "integer": int}[props[key]["type"]]
                if type(value) is not expected:
                    return f"{cid} invalid type for {key}"
            for key in schema["required"]:
                if key not in args:
                    return f"{cid} missing {key}"
                val = args[key]
                if key in ("path", "cmd", "summary") and not val.strip():
                    return f"{cid} requires non-empty {key}"
                if key == "old_text" and not val:
                    return f"{cid} requires non-empty {key}"
        return None

    def _turn_calls(self, choice, step):
        msg = choice["message"]
        reason = choice.get("finish_reason")
        calls = msg.get("tool_calls")
        if calls is None:
            calls = []
        content = msg.get("content")
        if reason == "cancelled":
            raise Cancelled
        if reason not in ("stop", "tool_calls"):
            self.tel.continuations += 1
            return [], "Incomplete generation"
        if content is not None and not isinstance(content, str):
            return [], "Invalid assistant content"
        if "<tool_call>" in (content or ""):
            if calls != [] or reason != "stop":
                return [], "Unexpected raw tool tag"
            calls = extract_fallback_tool_calls(content, step) if self.fallback_recovery else []
            if not calls:
                return [], "No complete structured call"
        if reason == "tool_calls" and not calls:
            return [], "Empty tool batch"
        return calls, self._validate_turn_tool_calls(calls)

    def _dispatch(self, name, args, task):
        sig = (name, hashlib.sha256(json.dumps(args, sort_keys=True).encode()).digest())
        prior = self.state.calls.get(sig)
        if prior is not None:
            self.broker.refresh()
        revision = self.broker.workspace_revision
        if prior == revision:
            self.tel.loop_breaks += 1
            advice = self._needed(task) or "Verification is current. Call finish_task."
            self.state.advice = "Duplicate call without a workspace change. " + advice
            return {"blocked": "duplicate_call", "message": self.state.advice}
        try:
            result = self._tool(name, args, task)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            result = {"error": str(exc)}
        if result.get("error") == "stale_revision":
            # A stale edit must always allow a fresh read.
            self.state.advice = "Re-read the changed file before editing."
        elif result.get("failure_signature"):
            self.state.advice = "Fix the reported failure before re-running verification."
        elif self.broker.workspace_revision != revision:
            self.state.advice = ""
        if result.get("error") != "stale_revision":
            self.state.calls[sig] = revision
        return result

    def execute_task(self, task, steps, extra=""):
        self.state.statuses[task["id"]] = "active"
        self.state.calls.clear()
        self.state.observations = []
        duplicate_turns = 0
        self.state.advice = ""
        self.events.emit("task.started")
        self._missing(task)  # observe deliverables before verification
        messages = self.state.messages(task, self.broker.workspace_revision, steps, self.remaining_commands)
        if extra:
            messages[1]["content"] += "\nFinal verification failure:\n" + truncate_output(extra, 1500)
        for step in range(steps):
            messages, budget = self._predict(messages, task, steps - step)
            self._check()
            # A duplicate gets one full turn of deterministic guidance at
            # the original temperature before any sampling adjustment.
            temp = max(.3, self.temperature) if duplicate_turns >= 2 else self.temperature
            resp = self.client.chat_completions(messages, tools=self.tools, reasoning_effort=self.reasoning_effort,
                                                max_tokens=budget, temperature=temp)
            self._usage(resp)
            choice = resp["choices"][0]
            calls, problem = self._turn_calls(choice, step)
            if problem or not calls:
                advice = problem or self._needed(task) or "Call finish_task with the verified result."
                self.state.advice = advice
                messages.extend([{"role": "assistant", "content": "[No tool calls executed]"},
                                 {"role": "user", "content": advice + " Provide complete tool calls."}])
                continue
            content = choice["message"].get("content")
            messages.append({"role": "assistant", "tool_calls": calls,
                             "content": None if "<tool_call>" in (content or "") else content})
            reasoning = choice["message"].get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                messages[-1]["reasoning_content"] = reasoning
            results = {}
            # Evaluate finish only after the entire validated batch has executed.
            for call in calls:
                self._check()
                fn = call["function"]
                name = fn["name"]
                self.tel.total_tool_calls += 1
                self.events.emit("tool.started", tool=name)
                if name == "finish_task":
                    continue
                args, _ = self._parse_tool_args(fn["arguments"])
                results[call["id"]] = self._dispatch(name, args, task)
                self.events.emit("tool.finished", tool=name)
            finished = False
            for call in calls:
                name = call["function"]["name"]
                cid = call["id"]
                if name == "finish_task":
                    needed = self._needed(task)
                    self.state.advice = needed
                    finished = not needed
                    results[cid] = {"error": needed} if needed else {"verified": True}
                    self.events.emit("tool.finished", tool=name, accepted=finished)
                messages.append({"role": "tool", "name": name, "tool_call_id": cid,
                                 "content": json.dumps(results[cid])})
            if finished:
                return True
            repeated = any(r.get("blocked") == "duplicate_call" for r in results.values())
            duplicate_turns = duplicate_turns + 1 if repeated else 0
        return False

    def plan(self, goal):
        files = self.broker.list_files()["files"][:150]
        request = dict(files=files, goal=goal, verify_ids=list(self.broker.commands),
                       default_verify_id=self.default_verify_id)
        self._check()
        resp = self.client.chat_completions(
            [{"role": "system", "content": PLANNER_SYSTEM_PROMPT},
             {"role": "user", "content": json.dumps(request)}],
            tools=None, think=self.plan_think if self.reasoning_effort is None else None,
            reasoning_effort=self.reasoning_effort if self.plan_think else "off",
            max_tokens=self.plan_max_tokens, temperature=self.temperature)
        self._usage(resp)
        choice = resp["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("incomplete plan")
        return extract_plan_tasks(choice["message"]["content"], goal)

    def _plan_artifact(self, tasks):
        if self.no_disk_artifacts:
            return
        lines = ["# PLAN", ""]
        for t in tasks:
            mark = "x" if self.state.statuses[t["id"]] == "verified" else " "
            lines.append(f"- [{mark}] **{t['id']}: {t['title']}** ({t['verify_id']})")
        if not self.broker.write_file("PLAN.md", "\n".join(lines) + "\n").get("ok"):
            raise ValueError("unable to write plan")

    def _recheck(self, tasks, *, repaired=False):
        # Later tasks (and PLAN.md updates) can invalidate an earlier pass.
        # Run each stale profile once. Never promote a skipped task or turn a
        # prose-only attempt into a success outside a verified repair.
        candidates = [t for t in tasks if self.state.statuses[t["id"]] == "verified"
                      or (repaired and self.state.statuses[t["id"]] == "failed")]
        for vid in dict.fromkeys(t["verify_id"] for t in candidates):
            self._check()
            self._command("run_verify", {"verify_id": vid})
        for task in candidates:
            clean = not self._needed(task)
            self.state.statuses[task["id"]] = "verified" if clean else "failed"

    def _repair(self, tasks, failure):
        self.tel.repair_attempts += 1
        self.events.task_id = "repair"
        self.remaining_commands = self.repair_max_cmds
        self.deadline = time.monotonic() + self.repair_timeout_s
        self.client.deadline = self.deadline
        self.repair_failures = {failure["failure_signature"]} if failure.get("failure_signature") else set()
        original = self.state.statuses.copy()
        confirmed = False
        files = sorted({p for t in tasks for p in t["files"]}) if all(t["files"] for t in tasks) else []
        repair = dict(id="REPAIR", title="Fix final verification", files=files, verify_id="final")
        try:
            if not self.remaining_commands:
                return False
            ok = self.execute_task(repair, self.repair_steps, failure.get("output", ""))
            if not ok:
                return False
            self._recheck(tasks, repaired=True)
            self._plan_artifact(tasks)
            result = self._command("run_verify", {"verify_id": "final"}, force=True)
            if not result.get("passed") or not self.broker.verified("final"):
                return False
            self._recheck(tasks)
            confirmed = self.broker.verified("final")
            return confirmed
        except TimeoutError:
            return False
        finally:
            self.deadline = self.client.deadline = self.remaining_commands = None
            if not confirmed:
                self.state.statuses = original
                self._plan_artifact(tasks)

    def run(self, goal, *, plan_file=None, final_verify=None):
        start = time.monotonic()
        self._check()
        if final_verify is not None:
            self.broker.register(VerifyCommand("final", shlex.split(final_verify), "Final", self.broker.cmd_timeout))
            self.default_verify_id = self.default_verify_id or "final"
        try:
            health = self.client.health()
            if type(health.get("max_ctx")) is int and health["max_ctx"] > 0:
                self.tel.max_ctx = health["max_ctx"]
        except (OSError, ValueError):
            health = {}
        self.state.goal = goal
        self.state.constraints = {k: health.get(k) for k in ("kv_cache", "turn_snap_max_host_bytes")}
        self.state.constraints["max_ctx"] = self.tel.max_ctx
        if self.reviewed_files is not None:
            raw = [dict(id="T1", title="Implement the reviewed brief", files=sorted(self.reviewed_files),
                        verify_id=self.default_verify_id)]
        elif plan_file:
            with open(plan_file, encoding="utf-8") as f:
                raw = extract_plan_tasks(f.read(), goal)
        else:
            raw = self.plan(goal)
        tasks = validate_plan_tasks(raw, self.broker.commands, self.default_verify_id)
        self.tel.tasks_total = len(tasks)
        self.state.statuses = {t["id"]: "pending" for t in tasks}
        self.events.emit("plan.ready", tasks=len(tasks))
        self._check()
        self._plan_artifact(tasks)
        for index, task in enumerate(tasks, 1):
            self._check()
            self.events.task_id = f"T{index}"
            if any(self.state.statuses[d] != "verified" for d in task["depends_on"]):
                status = "skipped"
            else:
                ok = self.execute_task(task, self.max_steps_per_task)
                status = "verified" if ok else "failed"
            self.state.statuses[task["id"]] = status
            if self.verbose:
                print(f"Task {index} {status}", file=sys.stderr)
        self.events.task_id = None
        self._plan_artifact(tasks)
        self._recheck(tasks)
        if final_verify:
            result = self._command("run_verify", {"verify_id": "final"}, force=True)
            self.tel.final_verify_ok = bool(result.get("passed") and self.broker.verified("final"))
            if not self.tel.final_verify_ok and self.repair_steps and result.get("failure_signature"):
                self.tel.final_verify_ok = self._repair(tasks, result)
                self.state.statuses["REPAIR"] = "verified" if self.tel.final_verify_ok else "failed"
        self._check()
        self.broker.refresh()
        for task in tasks:
            if self.state.statuses[task["id"]] == "verified" and self._needed(task):
                self.state.statuses[task["id"]] = "failed"
            status = self.state.statuses[task["id"]]
            ok = status == "verified"
            self.tel.tasks_completed += int(ok)
            self.tel.task_results.append(dict(id=task["id"], ok=ok, status=status))
        if not final_verify:
            self.tel.final_verify_ok = self.tel.tasks_completed == self.tel.tasks_total
        else:
            self.tel.final_verify_ok = self.tel.final_verify_ok and self.broker.verified("final")
        self.tel.elapsed_s = time.monotonic() - start
        return self.tel


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--workspace", "-w", required=True)
    goals = p.add_mutually_exclusive_group(required=True)
    goals.add_argument("--goal", "-g")
    goals.add_argument("--goal-stdin", action="store_true")
    p.add_argument("--base-url", default="http://127.0.0.1:8484")
    p.add_argument("--plan-json")
    p.add_argument("--workbench-brief", action="store_true",
                   help="Read a revision-bound local brief on stdin and restrict tools to its reviewed scope")
    p.add_argument("--final-verify", help="Trusted operator command parsed as fixed argv")
    p.add_argument("--verify-cmd", action="append", default=[], metavar="ID=ARGV_JSON")
    p.add_argument("--sandbox", action="store_true",
                   help="isolate verification and shell commands with macOS sandbox-exec")
    p.add_argument("--allow-unsafe-shell", action="store_true")
    p.add_argument("--require-approval", action="store_true")
    p.add_argument("--auth-token-fd", type=int)
    p.add_argument("--control-fd", type=int)
    p.add_argument("--events-jsonl", action="store_true")
    p.add_argument("--no-disk-artifacts", action="store_true")
    p.add_argument("--max-steps-per-task", type=int, default=12)
    p.add_argument("--repair-steps", type=int, default=4)
    p.add_argument("--repair-max-cmds", type=int, default=4)
    p.add_argument("--repair-timeout-s", type=int, default=120)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--plan-max-tokens", type=int, default=2048)
    p.add_argument("--compact-ratio", type=float, default=.75)
    p.add_argument("--cmd-timeout", type=int, default=60)
    p.add_argument("--temp", type=float, default=.1)
    p.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"))
    p.add_argument("--no-plan-think", action="store_true")
    p.add_argument("--no-fallback-recovery", action="store_true")
    p.add_argument("--report-json")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def _token(fd):
    if fd is None:
        return ""
    with os.fdopen(fd, "rb") as f:
        raw = f.read(4097)
    token = raw.rstrip(b"\r\n")
    if not token or len(raw) > 4096 or any(c < 33 or c > 126 for c in token):
        raise ValueError("invalid bearer token")
    return token.decode("ascii")


def main(argv=None):
    args = parse_args(argv)
    events = Events(args.events_jsonl)
    status = "failed"
    control = None
    events.emit("run.started", sandbox=args.sandbox)
    try:
        if args.require_approval and (args.control_fd is None or not args.events_jsonl):
            raise ValueError("approval requires control fd and JSONL")
        if (not 0 < args.compact_ratio <= 1 or min(args.max_steps_per_task, args.max_tokens,
                args.plan_max_tokens, args.cmd_timeout) <= 0 or min(args.repair_steps,
                args.repair_max_cmds, args.repair_timeout_s) < 0):
            raise ValueError("invalid budget")
        control = Control(args.control_fd)
        if control.stopped():
            raise Cancelled
        client = LocalLLMClient(args.base_url, auth_token=_token(args.auth_token_fd))
        goal = args.goal
        if args.goal_stdin:
            goal = sys.stdin.buffer.read().decode("utf-8") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not goal.strip():
            raise ValueError("empty goal")
        profiles = []
        for spec in args.verify_cmd:
            name, argv_json = spec.split("=", 1)
            profiles.append(VerifyCommand(name, json.loads(argv_json), name, args.cmd_timeout))
        with WorkspaceBroker(args.workspace, sandbox=args.sandbox, verify_commands=profiles, cmd_timeout=args.cmd_timeout,
                             allow_unsafe_shell=args.allow_unsafe_shell, cancelled=control.stopped) as broker:
            agent = Q4MAgent(
                client, broker, max_steps_per_task=args.max_steps_per_task,
                repair_steps=args.repair_steps, repair_max_cmds=args.repair_max_cmds,
                repair_timeout_s=args.repair_timeout_s, max_tokens=args.max_tokens,
                plan_max_tokens=args.plan_max_tokens, compact_ratio=args.compact_ratio,
                plan_think=not args.no_plan_think, reasoning_effort=args.reasoning_effort,
                temperature=args.temp, verbose=not args.quiet,
                events=events, control=control, require_approval=args.require_approval,
                no_disk_artifacts=args.no_disk_artifacts,
                default_verify_id=profiles[0].id if profiles else None,
                fallback_recovery=not args.no_fallback_recovery)
            if args.workbench_brief:
                if (not args.goal_stdin or not args.no_disk_artifacts or args.allow_unsafe_shell
                        or args.plan_json or args.final_verify or len(profiles) != 1):
                    raise ValueError("invalid workbench options")
                brief = json.loads(goal)
                goal = brief["goal"]
                files = brief["revisions"]
                if (not isinstance(goal, str) or not goal.strip() or not isinstance(files, dict)
                        or not 1 <= len(files) <= 32 or type(brief["seconds"]) is not int
                        or type(brief["commands"]) is not int or min(brief["commands"], brief["seconds"]) < 1):
                    raise ValueError("invalid brief")
                for path in files:
                    path_parts(path)
                broker.bind_revisions(files)
                agent.reviewed_files = files
                agent.remaining_commands = brief["commands"]
                agent.deadline = client.deadline = time.monotonic() + brief["seconds"]
                # Exclude every default project command in workbench mode.
                cmd = profiles[0]
                broker.commands = {cmd.id: VerifyCommand(cmd.id, [*cmd.argv, *sorted(files)], cmd.id, cmd.timeout_s)}
            tel = agent.run(goal, plan_file=args.plan_json, final_verify=args.final_verify)
            report = json.dumps(tel.to_dict(), indent=2)
            if args.report_json and not args.no_disk_artifacts:
                parent, leaf = os.path.split(os.path.abspath(args.report_json))
                with WorkspaceBroker(parent) as reports:
                    if not reports.write_file(leaf, report).get("ok"):
                        raise ValueError("report write failed")
            if not args.events_jsonl:
                print(report)
            if tel.tasks_completed == tel.tasks_total and tel.final_verify_ok:
                status = "verified"
    except Cancelled:
        status = "cancelled"
    except urllib.error.HTTPError as exc:
        exc.close()
        if args.workbench_brief:
            status = {409: "busy", 503: "memory"}.get(exc.code, "failed")
        if not args.quiet:
            print(f"Run failed ({type(exc).__name__})", file=sys.stderr)
    except StaleRevision:
        status = "stale_revision"
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        if not args.quiet:
            print(f"Run failed ({type(exc).__name__})", file=sys.stderr)
    finally:
        try:
            events.emit("run.finished", status=status, sandbox=args.sandbox)
        finally:
            if control:
                control.close()
    return 0 if status == "verified" else 1


if __name__ == "__main__":
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
