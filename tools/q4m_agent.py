#!/usr/bin/env python3
"""q4m-agent: Co-designed local autonomous coding harness for qwen4-metal.

Stdlib-only (Python 3.9+), loopback-only by default (127.0.0.1 / localhost).
Automates the optimal qwen4-metal operating workflow:
  1. Survey workspace files.
  2. Phase 1 (Plan, think=True): decompose goal into structured tasks -> PLAN.md.
  3. Phase 2..N (Build & Verify, think=False + OpenAI tools): execute one focused
     task at a time using a constant system+tools prefix (maximizing Slice 7
     host-RAM prefix snapshot hits and append-only KV reuse), run sandboxed file
     and shell tools, independently verify each task's verify_cmd, auto-continue
     on length cutoffs, and auto-compact context before hitting 75% of max_ctx.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "models", "node_modules", ".venv", "venv"}

# Kept strictly identical across all build tasks so Slice 7's single-slot
# host-RAM prefix snapshot (>= 64 tokens) hits on every task switch.
BUILDER_SYSTEM_PROMPT = (
    "You are q4m-agent, a disciplined local software engineering agent running on qwen4-metal. "
    "You work strictly inside the target workspace using the provided function tools: "
    "list_files, read_file, write_file, run_cmd, and finish_task.\n"
    "Rules:\n"
    "1. Always inspect existing files with read_file before modifying or referencing them.\n"
    "2. Write complete, runnable, self-contained code using write_file (never leave placeholders or TODOs).\n"
    "3. Run tests or verification commands with run_cmd after writing files.\n"
    "4. If a command fails, read the exact error output, fix the root cause, and re-run until exit_code is 0.\n"
    "5. Call finish_task ONLY after every required file is written and verified.\n"
    "6. Keep responses concise and action-oriented; emit tool calls directly."
)

PLANNER_SYSTEM_PROMPT = (
    "You are a concise staff software architect decomposing an engineering goal into small, "
    "independently verifiable tasks for a local coding agent. Keep your reasoning brief (<250 words). "
    "Each task should produce 1-2 focused files and include a concrete shell verification command "
    "(e.g. pytest or python3 -m unittest). "
    "Return ONLY a JSON object inside a ```json fenced block with schema:\n"
    '{"tasks": [{"id": "T1", "title": "...", "files": ["..."], '
    '"verify_cmd": "...", "acceptance": "..."}]}'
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
            "name": "run_cmd",
            "description": "Run a shell command inside the workspace root and return exit_code and output.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Shell command to execute"}},
                "required": ["cmd"],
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


def validate_base_url(base_url: str, allow_remote: bool = False) -> str:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in ("127.0.0.1", "localhost"):
        raise ValueError(
            f"Refusing non-loopback endpoint {host!r} (pass --allow-remote to override)"
        )
    return base_url.rstrip("/")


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


class WorkspaceSandbox:
    """Confines all file reads/writes and shell execution to a resolved workspace root."""

    def __init__(self, root: str, cmd_timeout: int = 60, max_read_lines: int = 250, max_read_chars: int = 12000):
        if not os.path.isdir(root):
            raise ValueError(f"Workspace does not exist or is not a directory: {root}")
        self.root = os.path.realpath(root)
        self.cmd_timeout = cmd_timeout
        self.max_read_lines = max_read_lines
        self.max_read_chars = max_read_chars

    def resolve_path(self, rel_path: str, for_write: bool = False) -> str:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError("path must be a non-empty string")
        raw = rel_path.strip()
        if os.path.isabs(raw):
            candidate = os.path.realpath(raw)
        else:
            candidate = os.path.realpath(os.path.join(self.root, raw))
        try:
            common = os.path.commonpath([self.root, candidate])
        except ValueError as exc:
            raise ValueError(f"path escapes workspace: {rel_path}") from exc
        if common != self.root:
            raise ValueError(f"path escapes workspace: {rel_path}")
        rel_norm = os.path.relpath(candidate, self.root)
        parts = rel_norm.split(os.sep)
        if any(p.lower() == ".git" for p in parts) or (for_write and candidate == self.root):
            raise ValueError(f"refusing access to protected path: {rel_path}")
        return candidate

    def list_files(self, path: str = ".", limit: int = 200) -> Dict[str, Any]:
        target = self.resolve_path(path or ".")
        if not os.path.isdir(target):
            return {"error": f"not a directory: {path}"}
        files: List[str] = []
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                if os.path.islink(full):
                    real_full = os.path.realpath(full)
                    try:
                        if os.path.commonpath([self.root, real_full]) != self.root:
                            continue
                    except ValueError:
                        continue
                files.append(os.path.relpath(full, self.root))
                if len(files) >= limit:
                    return {"files": files, "truncated": True}
        return {"files": files, "truncated": False}

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> Dict[str, Any]:
        target = self.resolve_path(path)
        if not os.path.isfile(target):
            return {"error": f"file not found: {path}"}
        start = max(1, int(start_line or 1))
        end = max(start, int(end_line or (start + 199)))
        if end - start + 1 > self.max_read_lines:
            end = start + self.max_read_lines - 1
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        total = len(lines)
        chunk = "".join(lines[start - 1 : end])
        truncated = len(chunk) > self.max_read_chars
        if truncated:
            chunk = chunk[: self.max_read_chars] + "\n... [truncated]"
        return {
            "path": os.path.relpath(target, self.root),
            "start_line": start,
            "end_line": min(end, total),
            "total_lines": total,
            "truncated": truncated,
            "content": chunk,
        }

    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        target = self.resolve_path(path, for_write=True)
        parent = os.path.dirname(target)
        # Re-check parent realpath so creating through a rogue symlink cannot escape.
        os.makedirs(parent, exist_ok=True)
        if os.path.commonpath([self.root, os.path.realpath(parent)]) != self.root:
            raise ValueError(f"parent escapes workspace: {path}")
        text = content if isinstance(content, str) else str(content)
        with open(target, "w", encoding="utf-8") as f:
            f.write(text)
        return {
            "ok": True,
            "path": os.path.relpath(target, self.root),
            "bytes": len(text.encode("utf-8")),
            "lines": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
        }

    def run_cmd(self, cmd: str) -> Dict[str, Any]:
        if not isinstance(cmd, str) or not cmd.strip():
            return {"exit_code": 2, "output": "cmd must be a non-empty string"}
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=self.root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.cmd_timeout,
            )
            return {
                "exit_code": proc.returncode,
                "output": truncate_output(proc.stdout or "", 4000),
            }
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return {
                "exit_code": 124,
                "output": truncate_output(f"Command timed out after {self.cmd_timeout}s.\n{out}", 4000),
            }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(req.full_url, code, f"Refusing HTTP redirect to {newurl}", headers, fp)


class LocalLLMClient:
    """Minimal stdlib HTTP client for qwen4-metal /health and /v1/chat/completions."""

    def __init__(self, base_url: str, allow_remote: bool = False, timeout: int = 600):
        self.base_url = validate_base_url(base_url, allow_remote=allow_remote)
        self.allow_remote = allow_remote
        self.timeout = timeout
        if allow_remote:
            self._opener = urllib.request.build_opener()
        else:
            # Never leak loopback requests through env proxies or follow off-host 30x redirects.
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())

    def health(self) -> Dict[str, Any]:
        req = urllib.request.Request(self.base_url + "/health", method="GET")
        with self._opener.open(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat_completions(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        think: bool = False,
        max_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "think": think,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {exc.code} from /v1/chat/completions: {detail}") from exc


def extract_fallback_tool_calls(content: Optional[str], step: int) -> List[Dict[str, Any]]:
    """Recovers valid JSON tool calls when a model omits closing </tool_call> at EOF."""
    if not content or "<tool_call>" not in content:
        return []
    out: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = content.find("<tool_call>", pos)
        if idx == -1:
            break
        start = content.find("{", idx + len("<tool_call>"))
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError:
            pos = idx + len("<tool_call>")
            continue
        pos = end
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        args = obj.get("arguments")
        if args is None:
            args_str = "{}"
        elif isinstance(args, dict):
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
        if isinstance(tasks, list) and tasks:
            cleaned: List[Dict[str, Any]] = []
            for idx, item in enumerate(tasks, 1):
                if not isinstance(item, dict):
                    continue
                cleaned.append(
                    {
                        "id": str(item.get("id") or f"T{idx}"),
                        "title": str(item.get("title") or f"Task {idx}"),
                        "files": [str(x) for x in (item.get("files") or []) if isinstance(x, str)],
                        "verify_cmd": str(item.get("verify_cmd") or "").strip(),
                        "acceptance": str(item.get("acceptance") or "").strip(),
                    }
                )
            if cleaned:
                return cleaned
    # Deterministic single-task fallback if model returned prose instead of JSON.
    return [
        {
            "id": "T1",
            "title": goal[:100],
            "files": [],
            "verify_cmd": "",
            "acceptance": goal,
        }
    ]


def render_plan_md(goal: str, tasks: List[Dict[str, Any]], completed_ids: Dict[str, str]) -> str:
    lines = ["# PLAN", "", f"**Goal:** {goal}", "", "## Tasks", ""]
    for t in tasks:
        mark = "x" if t["id"] in completed_ids else " "
        files_s = ", ".join(f"`{f}`" for f in t["files"]) if t["files"] else "(determine from workspace)"
        lines.append(f"- [{mark}] **{t['id']} — {t['title']}**")
        lines.append(f"  - Files: {files_s}")
        if t.get("verify_cmd"):
            lines.append(f"  - Verify: `{t['verify_cmd']}`")
        if t.get("acceptance"):
            lines.append(f"  - Acceptance: {t['acceptance']}")
        if t["id"] in completed_ids:
            lines.append(f"  - Result: {completed_ids[t['id']]}")
    lines.append("")
    return "\n".join(lines)


@dataclass
class AgentTelemetry:
    tasks_total: int = 0
    tasks_completed: int = 0
    total_turns: int = 0
    total_tool_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    compactions: int = 0
    continuations: int = 0
    elapsed_s: float = 0.0
    max_ctx: int = 32768
    final_verify_ok: bool = True
    task_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        ratio = (
            round(self.total_cached_tokens / self.total_prompt_tokens, 4)
            if self.total_prompt_tokens > 0
            else 0.0
        )
        return {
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
            "max_ctx": self.max_ctx,
            "elapsed_s": round(self.elapsed_s, 2),
            "final_verify_ok": self.final_verify_ok,
            "task_results": self.task_results,
        }


class Q4MAgent:
    def __init__(
        self,
        client: LocalLLMClient,
        sandbox: WorkspaceSandbox,
        *,
        max_steps_per_task: int = 12,
        max_tokens: int = 4096,
        plan_max_tokens: int = 2048,
        compact_ratio: float = 0.75,
        plan_think: bool = True,
        temperature: float = 0.1,
        verbose: bool = True,
    ):
        self.client = client
        self.sandbox = sandbox
        self.max_steps_per_task = max_steps_per_task
        self.max_tokens = max_tokens
        self.plan_max_tokens = plan_max_tokens
        self.compact_ratio = compact_ratio
        self.plan_think = plan_think
        self.temperature = temperature
        self.verbose = verbose
        self.tel = AgentTelemetry()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, file=sys.stderr, flush=True)

    def _record_usage(self, resp: Dict[str, Any]) -> Tuple[int, int]:
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tot = int(usage.get("total_tokens") or (pt + ct))
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0)
        self.tel.total_turns += 1
        self.tel.total_prompt_tokens += pt
        self.tel.total_completion_tokens += ct
        self.tel.total_cached_tokens += cached
        return tot, cached

    def _dispatch_tool(self, name: str, raw_args: Any) -> Tuple[str, Optional[str]]:
        """Executes a tool call. Returns (json_result_str, finish_summary_if_finish_task)."""
        try:
            if isinstance(raw_args, dict):
                args = raw_args
            else:
                args = json.loads(raw_args) if raw_args else {}
            if not isinstance(args, dict):
                return json.dumps({"error": "arguments must decode to a JSON object"}), None
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"invalid JSON arguments: {exc}"}), None

        self.tel.total_tool_calls += 1
        try:
            if name == "list_files":
                res = self.sandbox.list_files(args.get("path", "."))
            elif name == "read_file":
                res = self.sandbox.read_file(
                    args.get("path", ""),
                    start_line=args.get("start_line", 1),
                    end_line=args.get("end_line", 200),
                )
            elif name == "write_file":
                res = self.sandbox.write_file(args.get("path", ""), args.get("content", ""))
            elif name == "run_cmd":
                res = self.sandbox.run_cmd(args.get("cmd", ""))
            elif name == "finish_task":
                summary = str(args.get("summary") or "Task completed.")
                return json.dumps({"status": "pending_verification", "summary": summary}), summary
            else:
                res = {"error": f"unknown tool: {name}"}
        except Exception as exc:
            res = {"error": str(exc)}
        return json.dumps(res), None

    def _compact_history(
        self,
        messages: List[Dict[str, Any]],
        task: Dict[str, Any],
        plan_brief: str,
    ) -> List[Dict[str, Any]]:
        self._log(f"[q4m-agent] context >= {int(self.compact_ratio * 100)}% of {self.tel.max_ctx}; auto-compacting...")
        handoff_msgs = list(messages) + [
            {
                "role": "user",
                "content": (
                    "Write a concise <=20-line Handoff Spec for the current task listing: "
                    "1) files already written/modified, 2) exact function/class names, "
                    "3) remaining work or test failures to fix. No extra prose."
                ),
            }
        ]
        resp = self.client.chat_completions(
            handoff_msgs,
            tools=None,
            think=False,
            max_tokens=1024,
            temperature=0.0,
        )
        self._record_usage(resp)
        self.tel.compactions += 1
        spec = (resp["choices"][0]["message"].get("content") or "").strip()
        return [
            {"role": "system", "content": BUILDER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Workspace plan status:\n{plan_brief}\n\n"
                    f"Active task: {task['id']} — {task['title']}\n"
                    f"Target files: {', '.join(task['files']) or '(from workspace)'}\n"
                    f"Verify cmd: {task.get('verify_cmd') or '(none)'}\n"
                    f"Acceptance: {task.get('acceptance') or '(complete task)'}\n\n"
                    f"Handoff Spec from prior turns:\n{spec}\n\n"
                    "Continue executing this task using the tools until verified and call finish_task."
                ),
            },
        ]

    def plan(self, goal: str) -> List[Dict[str, Any]]:
        tree = self.sandbox.list_files(".")
        file_list = "\n".join(tree.get("files", [])[:150]) or "(empty workspace)"
        self._log("[q4m-agent] Phase 1: Planning (think=%s)..." % self.plan_think)
        resp = self.client.chat_completions(
            [
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Workspace files:\n{file_list}\n\n"
                        f"Goal:\n{goal}\n\n"
                        "Decompose this into 2 to 5 focused tasks (1-2 files per task) "
                        "and return the ```json block."
                    ),
                },
            ],
            tools=None,
            think=self.plan_think,
            max_tokens=self.plan_max_tokens,
            temperature=self.temperature,
        )
        self._record_usage(resp)
        raw = resp["choices"][0]["message"].get("content") or ""
        tasks = extract_plan_tasks(raw, goal)
        self.sandbox.write_file("PLAN.md", render_plan_md(goal, tasks, {}))
        self._log(f"[q4m-agent] Planned {len(tasks)} task(s) -> PLAN.md")
        return tasks

    def execute_task(
        self,
        goal: str,
        tasks: List[Dict[str, Any]],
        task: Dict[str, Any],
        completed_ids: Dict[str, str],
    ) -> Tuple[bool, str]:
        plan_brief = "\n".join(
            f"- [{'x' if t['id'] in completed_ids else ' '}] {t['id']}: {t['title']}"
            + (f" ({completed_ids[t['id']]})" if t["id"] in completed_ids else "")
            for t in tasks
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": BUILDER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Overall goal: {goal}\n\n"
                    f"Plan progress:\n{plan_brief}\n\n"
                    f"Execute ONLY task {task['id']}: {task['title']}\n"
                    f"Target files: {', '.join(task['files']) or '(inspect workspace)'}\n"
                    f"Verification command: {task.get('verify_cmd') or '(run relevant tests)'}\n"
                    f"Acceptance criteria: {task.get('acceptance') or 'Complete and verify cleanly.'}\n\n"
                    "Start by inspecting any needed files, write complete code with write_file, "
                    "verify with run_cmd, and call finish_task when passing."
                ),
            },
        ]

        self._log(f"[q4m-agent] Starting {task['id']}: {task['title']} (think=False)")
        for step in range(1, self.max_steps_per_task + 1):
            resp = self.client.chat_completions(
                messages,
                tools=AGENT_TOOLS,
                think=False,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            tot_tokens, cached = self._record_usage(resp)
            choice = resp["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason", "stop")
            tool_calls = msg.get("tool_calls") or []
            recovered_fb = False
            if not tool_calls:
                fb_calls = extract_fallback_tool_calls(msg.get("content"), step)
                if fb_calls:
                    tool_calls = fb_calls
                    recovered_fb = True
            names_s = ",".join((tc.get("function") or {}).get("name", "?") for tc in tool_calls)
            self._log(
                f"  [{task['id']} step {step}] finish={finish_reason} "
                f"calls={len(tool_calls)}" + (f" [{names_s}]" if names_s else "")
                + (" (recovered)" if recovered_fb else "")
                + f" ctx={tot_tokens}/{self.tel.max_ctx} cached={cached}"
            )

            # Record assistant turn faithfully for prefix reuse (omit raw unclosed
            # <tool_call> text when recovered into structured tool_calls).
            asst_record: Dict[str, Any] = {
                "role": "assistant",
                "content": None if recovered_fb else msg.get("content"),
            }
            if tool_calls:
                asst_record["tool_calls"] = tool_calls
            messages.append(asst_record)

            if tool_calls:
                # Execute every tool call in the message first, then evaluate
                # finish_task's verify_cmd on the final workspace state so a
                # later write_file/run_cmd in the same message cannot undo it.
                pending_results: List[Tuple[str, str, str, Optional[str]]] = []
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tname = fn.get("name", "")
                    targs = fn.get("arguments", "{}")
                    tc_id = tc.get("id", f"call_{step}")
                    result_str, fin_sum = self._dispatch_tool(tname, targs)
                    if tname == "run_cmd":
                        try:
                            rc = json.loads(result_str).get("exit_code")
                            self._log(f"    -> run_cmd exit={rc}")
                        except Exception:
                            pass
                    pending_results.append((tc_id, tname, result_str, fin_sum))

                finished_summary: Optional[str] = None
                for tc_id, tname, result_str, fin_sum in pending_results:
                    if fin_sum is not None:
                        vcmd = task.get("verify_cmd", "").strip()
                        if vcmd:
                            vres = self.sandbox.run_cmd(vcmd)
                            self._log(f"    -> finish_task verify_cmd exit={vres['exit_code']}")
                            if vres["exit_code"] != 0:
                                result_str = json.dumps(
                                    {
                                        "error": f"finish_task rejected: verify_cmd `{vcmd}` exited {vres['exit_code']}",
                                        "output": vres["output"],
                                    }
                                )
                            else:
                                finished_summary = fin_sum
                                result_str = json.dumps({"ok": True, "verified": True, "summary": fin_sum})
                        else:
                            finished_summary = fin_sum
                            result_str = json.dumps({"ok": True, "summary": fin_sum})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tname,
                            "content": result_str,
                        }
                    )
                if finished_summary is not None:
                    return True, finished_summary
            elif finish_reason == "length":
                self.tel.continuations += 1
                messages.append(
                    {
                        "role": "user",
                        "content": "Continue directly from where you stopped without repeating. Use the tools.",
                    }
                )
            else:
                # Model answered without calling a tool — check if verify_cmd already passes, else nudge.
                vcmd = task.get("verify_cmd", "").strip()
                if vcmd:
                    vres = self.sandbox.run_cmd(vcmd)
                    self._log(f"    -> prose-turn verify_cmd exit={vres['exit_code']}")
                    if vres["exit_code"] == 0 and step >= 2:
                        return True, (msg.get("content") or "Verified via verify_cmd.")[:240]
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Verification `{vcmd}` exited {vres['exit_code']}:\n{vres['output']}\n"
                                "Use write_file/run_cmd to finish and verify, then call finish_task."
                            ),
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Use write_file/run_cmd to perform the work, then call finish_task.",
                        }
                    )

            # Auto-compact before hitting the context wall.
            if self.tel.max_ctx > 0 and tot_tokens >= int(self.compact_ratio * self.tel.max_ctx):
                messages = self._compact_history(messages, task, plan_brief)

        return False, f"Reached max_steps_per_task ({self.max_steps_per_task}) without verification."

    def run(
        self,
        goal: str,
        *,
        plan_file: Optional[str] = None,
        final_verify: Optional[str] = None,
    ) -> AgentTelemetry:
        t0 = time.time()
        try:
            h = self.client.health()
            if h.get("max_ctx"):
                self.tel.max_ctx = int(h["max_ctx"])
        except Exception as exc:
            self._log(f"[q4m-agent] warning: /health probe failed ({exc}); assuming max_ctx={self.tel.max_ctx}")

        if plan_file:
            with open(plan_file, "r", encoding="utf-8") as f:
                tasks = extract_plan_tasks(f.read(), goal)
            self.sandbox.write_file("PLAN.md", render_plan_md(goal, tasks, {}))
        else:
            tasks = self.plan(goal)

        self.tel.tasks_total = len(tasks)
        completed_ids: Dict[str, str] = {}
        for task in tasks:
            ok, summary = self.execute_task(goal, tasks, task, completed_ids)
            self.tel.task_results.append({"id": task["id"], "title": task["title"], "ok": ok, "summary": summary})
            if ok:
                completed_ids[task["id"]] = summary
                self.tel.tasks_completed += 1
                self.sandbox.write_file("PLAN.md", render_plan_md(goal, tasks, completed_ids))

        if final_verify:
            vres = self.sandbox.run_cmd(final_verify)
            self.tel.final_verify_ok = vres["exit_code"] == 0
            self._log(f"[q4m-agent] final_verify exit={vres['exit_code']}")
        else:
            self.tel.final_verify_ok = self.tel.tasks_completed == self.tel.tasks_total

        self.tel.elapsed_s = time.time() - t0
        return self.tel


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Co-designed local autonomous harness for qwen4-metal.")
    p.add_argument("--workspace", "-w", required=True, help="Target workspace directory (sandbox root)")
    p.add_argument("--goal", "-g", required=True, help="High-level engineering goal to decompose and execute")
    p.add_argument("--base-url", default="http://127.0.0.1:8484", help="qwen4-metal server base URL")
    p.add_argument("--allow-remote", action="store_true", help="Allow non-loopback --base-url")
    p.add_argument("--plan-json", default=None, help="Optional pre-written JSON plan file (skips Phase 1)")
    p.add_argument("--final-verify", default=None, help="Optional final shell command to verify whole workspace")
    p.add_argument("--max-steps-per-task", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--plan-max-tokens", type=int, default=2048)
    p.add_argument("--compact-ratio", type=float, default=0.75)
    p.add_argument("--cmd-timeout", type=int, default=60)
    p.add_argument("--temp", type=float, default=0.1)
    p.add_argument("--no-plan-think", action="store_true", help="Disable thinking during Phase 1 planning")
    p.add_argument("--report-json", default=None, help="Write telemetry JSON report to this path")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    client = LocalLLMClient(args.base_url, allow_remote=args.allow_remote)
    sandbox = WorkspaceSandbox(args.workspace, cmd_timeout=args.cmd_timeout)
    agent = Q4MAgent(
        client,
        sandbox,
        max_steps_per_task=args.max_steps_per_task,
        max_tokens=args.max_tokens,
        plan_max_tokens=args.plan_max_tokens,
        compact_ratio=args.compact_ratio,
        plan_think=not args.no_plan_think,
        temperature=args.temp,
        verbose=not args.quiet,
    )
    tel = agent.run(args.goal, plan_file=args.plan_json, final_verify=args.final_verify)
    report = tel.to_dict()
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if (tel.tasks_completed == tel.tasks_total and tel.final_verify_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
