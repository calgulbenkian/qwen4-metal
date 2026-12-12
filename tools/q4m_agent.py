#!/usr/bin/env python3
"""q4m-agent: Co-designed local autonomous coding harness for qwen4-metal.

Stdlib-only (Python 3.9+), loopback-only by default (127.0.0.1 / localhost).
Automates the optimal qwen4-metal operating workflow:
  1. Survey workspace files.
  2. Phase 1 (Plan, think=True): decompose goal into structured tasks -> PLAN.md.
  3. Phase 2..N (Build & Verify, think=False + OpenAI tools): execute one focused
     task at a time using a constant system+tools prefix (maximizing host-RAM
     prefix snapshot hits and turn_snap KV reuse), run sandboxed file (list,
     read, write, targeted edit_file) and shell tools, break duplicate/run_cmd
     repetition loops, verify required target files and verify_cmd, auto-continue
     on length cutoffs, auto-compact before 75% of max_ctx, and optionally run a
     bounded final integration repair pass if final_verify fails.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "models", "node_modules", ".venv", "venv"}

# Kept strictly identical across all build tasks so Slice 7's single-slot
# host-RAM prefix snapshot (>= 64 tokens) hits on every task switch.
BUILDER_SYSTEM_PROMPT = (
    "You are q4m-agent, a disciplined local software engineering agent running on qwen4-metal. "
    "You work strictly inside the target workspace using the provided function tools: "
    "list_files, read_file, write_file, edit_file, run_cmd, and finish_task.\n"
    "Rules:\n"
    "1. Inspect existing files with read_file before modifying or referencing them.\n"
    "2. Use write_file to create new files (complete, runnable, no placeholders/TODOs), "
    "and use edit_file for targeted fixes to existing files instead of rewriting them from scratch.\n"
    "3. Run verification commands with run_cmd after writing or editing files (use python3 and python3 -m pytest).\n"
    "4. If a command fails, read the exact traceback/error, fix the root cause with edit_file or write_file, and re-run.\n"
    "5. Do not repeat identical passing commands. Once every required file exists and verification exits 0, call finish_task immediately.\n"
    "6. Keep responses concise and action-oriented; emit tool calls directly."
)

PLANNER_SYSTEM_PROMPT = (
    "You are a concise staff software architect decomposing an engineering goal into small, "
    "independently verifiable tasks for a local coding agent. Keep your reasoning brief (<250 words). "
    "Each task should produce 1-2 focused files and include a concrete shell verification command "
    "that exercises real runtime behavior (not just import). Always use `python3` (never bare `python`) "
    "and `python3 -m pytest` (never bare `pytest`). "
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
            "name": "edit_file",
            "description": "Replace one exact unique substring inside an existing UTF-8 file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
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


_SHIM_DIR_CACHE: Optional[str] = None


def _get_fallback_shim_dir() -> str:
    """Returns a private 0700 directory with fallback `python` and `pytest` shims.

    Appended to the END of PATH inside WorkspaceSandbox.run_cmd so existing
    system or virtualenv executables always take precedence, while bare `python`
    or `pytest` calls (including VAR=1 pytest, env python, python&&pytest) work
    on macOS hosts without mutating command strings, quotes, or heredocs.
    """
    global _SHIM_DIR_CACHE
    if _SHIM_DIR_CACHE and os.path.isdir(_SHIM_DIR_CACHE):
        return _SHIM_DIR_CACHE
    d = tempfile.mkdtemp(prefix="q4m_shims_")
    os.chmod(d, 0o700)
    py_q = shlex.quote(sys.executable)
    shims = {
        "python": f"#!/bin/sh\nexec {py_q} \"$@\"\n",
        "pytest": f"#!/bin/sh\nexec {py_q} -m pytest \"$@\"\n",
    }
    for name, body in shims.items():
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)
        os.chmod(p, 0o700)
    _SHIM_DIR_CACHE = d
    atexit.register(lambda path=d: shutil.rmtree(path, ignore_errors=True))
    return d


def _preview_line(text: str, limit: int = 88) -> str:
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 3)] + "..."


def _last_nonempty_line(text: str, limit: int = 96) -> str:
    for line in reversed((text or "").splitlines()):
        stripped = line.strip()
        if stripped:
            return _preview_line(stripped, limit)
    return ""


class WorkspaceSandbox:
    """Confines all file reads/writes/edits and shell execution to a resolved workspace root."""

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

    def workspace_fingerprint(self) -> Tuple[Tuple[str, int, int], ...]:
        """Lightweight snapshot of non-skipped workspace files for detecting shell edits."""
        entries: List[Tuple[str, int, int]] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                entries.append((os.path.relpath(full, self.root), st.st_mtime_ns, st.st_size))
        return tuple(entries)

    def _atomic_write_text(self, target: str, text: str, mode: Optional[int] = None) -> None:
        """Atomically writes UTF-8 text into `target` without following a last-component symlink."""
        parent = os.path.dirname(target)
        if os.path.commonpath([self.root, os.path.realpath(parent)]) != self.root:
            raise ValueError(f"parent escapes workspace: {target}")
        if os.path.lexists(target):
            lst = os.lstat(target)
            if stat.S_ISLNK(lst.st_mode):
                raise ValueError(f"refusing to write through symlink: {target}")
            if not stat.S_ISREG(lst.st_mode):
                raise ValueError(f"refusing to overwrite non-regular file: {target}")
            if lst.st_nlink > 1:
                raise ValueError(f"refusing to write hard-linked file: {target}")
        data = text.encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        tmp_path = ""
        fd = -1
        try:
            for attempt in range(32):
                cand = os.path.join(parent, f".q4m_tmp_{os.getpid()}_{time.time_ns()}_{attempt}")
                try:
                    fd = os.open(cand, flags, 0o600)
                    tmp_path = cand
                    break
                except FileExistsError:
                    continue
            if fd < 0:
                raise OSError("could not allocate temporary file in workspace")
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write")
                written += n
            if mode is not None:
                os.fchmod(fd, stat.S_IMODE(mode))
            else:
                os.fchmod(fd, 0o644)
            os.close(fd)
            fd = -1
            if os.path.commonpath([self.root, os.path.realpath(parent)]) != self.root:
                raise ValueError(f"parent escapes workspace: {target}")
            os.replace(tmp_path, target)
            tmp_path = ""
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        if not isinstance(content, str):
            return {"error": "content must be a string"}
        target = self.resolve_path(path, for_write=True)
        parent = os.path.dirname(target)
        # Re-check parent realpath so creating through a rogue symlink cannot escape.
        os.makedirs(parent, exist_ok=True)
        if os.path.commonpath([self.root, os.path.realpath(parent)]) != self.root:
            raise ValueError(f"parent escapes workspace: {path}")
        self._atomic_write_text(target, content)
        return {
            "ok": True,
            "path": os.path.relpath(target, self.root),
            "bytes": len(content.encode("utf-8")),
            "lines": content.count("\n") + (1 if content and not content.endswith("\n") else 0),
        }

    def edit_file(self, path: str, old_text: str, new_text: str) -> Dict[str, Any]:
        target = self.resolve_path(path, for_write=True)
        if not isinstance(old_text, str) or old_text == "":
            return {"error": "old_text must be a non-empty string"}
        if not isinstance(new_text, str):
            return {"error": "new_text must be a string"}
        # Pre-check via lstat and open with O_NONBLOCK so FIFOs/devices never wedge.
        try:
            lst = os.lstat(target)
        except FileNotFoundError:
            return {"error": f"file not found: {path}"}
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            raise ValueError(f"refusing to edit non-regular file: {path}")
        if lst.st_nlink > 1:
            raise ValueError(f"refusing to edit hard-linked file: {path}")
        rflags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            rfd = os.open(target, rflags)
        except FileNotFoundError:
            return {"error": f"file not found: {path}"}
        except OSError as exc:
            raise ValueError(f"cannot open {path} safely: {exc}") from exc
        try:
            st = os.fstat(rfd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"refusing to edit non-regular file: {path}")
            if st.st_nlink > 1:
                raise ValueError(f"refusing to edit hard-linked file: {path}")
            chunks: List[bytes] = []
            while True:
                buf = os.read(rfd, 65536)
                if not buf:
                    break
                chunks.append(buf)
            raw = b"".join(chunks)
            orig_mode = stat.S_IMODE(st.st_mode)
        finally:
            os.close(rfd)
        try:
            original = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {"error": f"file is not valid UTF-8: {path}"}
        count = original.count(old_text)
        if count == 0:
            return {"error": f"old_text not found in {path}; call read_file to inspect exact lines"}
        if count > 1:
            return {
                "error": (
                    f"old_text matched {count} places in {path}; "
                    "include more surrounding lines for a unique match"
                )
            }
        updated = original.replace(old_text, new_text, 1)
        self._atomic_write_text(target, updated, mode=orig_mode)
        return {
            "ok": True,
            "path": os.path.relpath(target, self.root),
            "bytes": len(updated.encode("utf-8")),
            "lines": updated.count("\n") + (1 if updated and not updated.endswith("\n") else 0),
        }

    def run_cmd(self, cmd: str) -> Dict[str, Any]:
        if not isinstance(cmd, str) or not cmd.strip():
            return {"exit_code": 2, "output": "cmd must be a non-empty string"}
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
        # Append (never prepend) user bin and fallback shims so system/venv
        # binaries on PATH always win while bare `python`/`pytest` resolve safely.
        for extra in (os.path.expanduser("~/.local/bin"), _get_fallback_shim_dir()):
            if extra and os.path.isdir(extra) and extra not in path_parts:
                path_parts.append(extra)
        env["PATH"] = os.pathsep.join(path_parts)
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
    """Recover read-only JSON calls from a normally stopped text reply."""
    if not isinstance(content, str) or "<tool_call>" not in content:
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
        if isinstance(tasks, list) and tasks:
            cleaned: List[Dict[str, Any]] = []
            for idx, item in enumerate(tasks, 1):
                if not isinstance(item, dict):
                    continue
                raw_files = item.get("files")
                if isinstance(raw_files, str):
                    files_list = [raw_files.strip()] if raw_files.strip() else []
                elif isinstance(raw_files, list):
                    files_list = [str(x).strip() for x in raw_files if isinstance(x, str) and str(x).strip()]
                else:
                    files_list = []
                cleaned.append(
                    {
                        "id": str(item.get("id") or f"T{idx}"),
                        "title": str(item.get("title") or f"Task {idx}"),
                        "files": files_list,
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
        lines.append(f"- [{mark}] **{t['id']}: {t['title']}**")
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
    edits: int = 0
    loop_breaks: int = 0
    repair_attempts: int = 0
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
            "edits": self.edits,
            "loop_breaks": self.loop_breaks,
            "repair_attempts": self.repair_attempts,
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
        repair_steps: int = 4,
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
        self.repair_steps = max(0, int(repair_steps))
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

    def _missing_target_files(self, task: Dict[str, Any]) -> List[str]:
        missing: List[str] = []
        for f in task.get("files") or []:
            if not isinstance(f, str) or not f.strip():
                continue
            try:
                resolved = self.sandbox.resolve_path(f)
            except ValueError:
                missing.append(f)
                continue
            if not os.path.isfile(resolved):
                missing.append(f)
        return missing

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
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in AGENT_TOOLS}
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

    def _dispatch_tool(self, name: str, raw_args: Any) -> Tuple[str, Optional[str]]:
        """Executes a tool call. Returns (json_result_str, finish_summary_if_finish_task)."""
        args, err_json = self._parse_tool_args(raw_args)
        if err_json is not None or args is None:
            return err_json or json.dumps({"error": "invalid arguments"}), None

        self.tel.total_tool_calls += 1
        try:
            if name == "list_files":
                res = self.sandbox.list_files(args.get("path", "."))
            elif name == "read_file":
                res = self.sandbox.read_file(
                    args["path"],
                    start_line=args.get("start_line", 1),
                    end_line=args.get("end_line", 200),
                )
            elif name == "write_file":
                res = self.sandbox.write_file(args["path"], args["content"])
            elif name == "edit_file":
                res = self.sandbox.edit_file(
                    args["path"],
                    args["old_text"],
                    args["new_text"],
                )
                if res.get("ok"):
                    self.tel.edits += 1
            elif name == "run_cmd":
                res = self.sandbox.run_cmd(args["cmd"])
            elif name == "finish_task":
                summary = args["summary"]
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
                    f"Active task: {task['id']}: {task['title']}\n"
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
        *,
        max_steps_override: Optional[int] = None,
        extra_context: str = "",
    ) -> Tuple[bool, str]:
        plan_brief = "\n".join(
            f"- [{'x' if t['id'] in completed_ids else ' '}] {t['id']}: {t['title']}"
            + (f" ({completed_ids[t['id']]})" if t["id"] in completed_ids else "")
            for t in tasks
        )
        user_prompt = (
            f"Overall goal: {goal}\n\n"
            f"Plan progress:\n{plan_brief}\n\n"
            f"Execute ONLY task {task['id']}: {task['title']}\n"
            f"Target files: {', '.join(task['files']) or '(inspect workspace)'}\n"
            f"Verification command: {task.get('verify_cmd') or '(run relevant tests)'}\n"
            f"Acceptance criteria: {task.get('acceptance') or 'Complete and verify cleanly.'}\n\n"
            "Start by inspecting any needed files, write new files with write_file or patch "
            "existing ones with edit_file, verify with run_cmd, and call finish_task as soon as passing."
        )
        if extra_context:
            user_prompt += f"\n\nContext to resolve:\n{extra_context}"

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": BUILDER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        max_steps = max_steps_override if max_steps_override is not None else self.max_steps_per_task
        recent_readonly_sigs: Set[Tuple[str, str]] = set()
        consecutive_run_cmds = 0
        next_temp = self.temperature

        self._log(f"[q4m-agent] Starting {task['id']}: {task['title']} (think=False)")
        for step in range(1, max_steps + 1):
            resp = self.client.chat_completions(
                messages,
                tools=AGENT_TOOLS,
                think=False,
                max_tokens=self.max_tokens,
                temperature=next_temp,
            )
            next_temp = self.temperature
            tot_tokens, cached = self._record_usage(resp)
            choice = resp["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason")
            tool_calls = msg.get("tool_calls", [])
            if tool_calls is None:
                tool_calls = []
            recovered_fb = False
            problem = None
            if finish_reason not in ("stop", "tool_calls"):
                if finish_reason == "cancelled":
                    return False, "Generation cancelled"
                self.tel.continuations += 1
                problem = "Incomplete generation"
            elif msg.get("content") is not None and not isinstance(msg["content"], str):
                problem = "Invalid assistant content"
            elif tool_calls and "<tool_call>" in (msg.get("content") or ""):
                problem = "Unexpected raw tool tag alongside structured calls"
            else:
                if tool_calls == [] and finish_reason == "stop":
                    tool_calls = extract_fallback_tool_calls(msg.get("content"), step)
                    recovered_fb = bool(tool_calls)
                problem = self._validate_turn_tool_calls(tool_calls)
                if not tool_calls and (finish_reason == "tool_calls" or "<tool_call>" in (msg.get("content") or "")):
                    problem = "No complete structured tool call"
            if problem:
                # Never put invalid/duplicate IDs into the next OpenAI request, or
                # let rejected turns fall through to prose-triggered verification.
                ids = [tc["id"] for tc in tool_calls if isinstance(tc, dict) and isinstance(tc.get("id"), str)] \
                    if isinstance(tool_calls, list) else []
                if ids:
                    problem += f" (rejected call IDs: {json.dumps(ids)})"
                messages.append({"role": "assistant", "content": "[Discarded incomplete or invalid turn]"})
                messages.append({"role": "user", "content": (
                    f"{problem}. No calls executed. Replace the entire turn with complete valid tool calls."
                )})
                continue
            names_s = ",".join(tc["function"]["name"] for tc in tool_calls)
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
                # finish_task's target files + verify_cmd on the final workspace state.
                pending_results: List[Tuple[str, str, str, Optional[str]]] = []
                for tc in tool_calls:
                    fn = tc["function"]
                    tname = fn["name"]
                    targs = fn["arguments"]
                    tc_id = tc["id"]

                    parsed_args, _ = self._parse_tool_args(targs)
                    sig: Optional[Tuple[str, str]] = None
                    if tname in ("run_cmd", "read_file", "list_files") and parsed_args is not None:
                        sig = (tname, json.dumps(parsed_args, sort_keys=True))

                    if sig is not None and sig in recent_readonly_sigs:
                        self.tel.loop_breaks += 1
                        next_temp = max(next_temp, 0.3)
                        missing = self._missing_target_files(task)
                        if missing:
                            advice = (
                                f"Required target file(s) still missing: {', '.join(missing)}. "
                                "Create them now with write_file instead of repeating commands."
                            )
                        else:
                            advice = (
                                "You already ran this exact call with no file edits since. "
                                "Fix any remaining bug with edit_file/write_file, or call finish_task if verified."
                            )
                        self._log(f"    -> [loop-break] blocked duplicate {tname}")
                        result_str = json.dumps({"blocked": "duplicate_call", "message": advice})
                        pending_results.append((tc_id, tname, result_str, None))
                        continue

                    fp_before = self.sandbox.workspace_fingerprint() if tname == "run_cmd" else None
                    result_str, fin_sum = self._dispatch_tool(tname, targs)
                    parsed_res: Optional[Dict[str, Any]] = None
                    try:
                        parsed_res = json.loads(result_str)
                    except Exception:
                        parsed_res = None

                    if tname in ("write_file", "edit_file"):
                        if isinstance(parsed_res, dict) and parsed_res.get("ok"):
                            recent_readonly_sigs.clear()
                            consecutive_run_cmds = 0
                            self._log(
                                f"    -> {tname} {parsed_res.get('path')} "
                                f"({parsed_res.get('lines')}L, {parsed_res.get('bytes')}B)"
                            )
                        else:
                            err_msg = parsed_res.get("error") if isinstance(parsed_res, dict) else "failed"
                            self._log(f"    -> {tname} ERROR: {_preview_line(str(err_msg))}")
                    elif tname == "run_cmd":
                        fp_after = self.sandbox.workspace_fingerprint()
                        shell_modified = fp_before is not None and fp_after != fp_before
                        if shell_modified:
                            recent_readonly_sigs.clear()
                            consecutive_run_cmds = 0
                        else:
                            if sig is not None:
                                recent_readonly_sigs.add(sig)
                            consecutive_run_cmds += 1
                        rc = parsed_res.get("exit_code") if isinstance(parsed_res, dict) else None
                        out_txt = parsed_res.get("output", "") if isinstance(parsed_res, dict) else ""
                        cmd_raw = parsed_args["cmd"] if isinstance(parsed_args, dict) else ""
                        tail = _last_nonempty_line(out_txt)
                        self._log(
                            f"    -> run_cmd exit={rc} cmd={_preview_line(str(cmd_raw), 68)!r}"
                            + (f" | {tail}" if tail else "")
                        )
                        missing = self._missing_target_files(task)
                        hints: List[str] = []
                        if consecutive_run_cmds >= 3:
                            self.tel.loop_breaks += 1
                            next_temp = max(next_temp, 0.25)
                            if missing:
                                hints.append(
                                    f"Missing required file(s): {', '.join(missing)}. "
                                    "Create them now with write_file instead of running more shell commands."
                                )
                            elif rc == 0:
                                hints.append(
                                    "All target files exist and command exited 0. "
                                    "If all acceptance criteria are verified, call finish_task now; otherwise edit code."
                                )
                            else:
                                hints.append(
                                    "Multiple shell commands ran without editing code. "
                                    "Use edit_file or write_file to fix the root cause shown above."
                                )
                        elif rc == 0 and not missing:
                            vcmd_str = (task.get("verify_cmd") or "").strip()
                            if vcmd_str and str(cmd_raw).strip() == vcmd_str:
                                hints.append("All target files exist and verification exited 0. Call finish_task now.")
                        if hints and isinstance(parsed_res, dict):
                            parsed_res["hint"] = " ".join(hints)
                            result_str = json.dumps(parsed_res)
                    elif tname in ("read_file", "list_files") and sig is not None:
                        recent_readonly_sigs.add(sig)

                    pending_results.append((tc_id, tname, result_str, fin_sum))

                finished_summary: Optional[str] = None
                for idx_res, (tc_id, tname, result_str, fin_sum) in enumerate(pending_results):
                    if fin_sum is not None:
                        missing = self._missing_target_files(task)
                        if missing:
                            self._log(f"    -> finish_task rejected: missing {', '.join(missing)}")
                            result_str = json.dumps(
                                {
                                    "error": (
                                        f"finish_task rejected: missing required target file(s): "
                                        f"{', '.join(missing)}. Create them with write_file first."
                                    )
                                }
                            )
                        else:
                            vcmd = (task.get("verify_cmd") or "").strip()
                            if vcmd:
                                fp_v0 = self.sandbox.workspace_fingerprint()
                                vres = self.sandbox.run_cmd(vcmd)
                                if self.sandbox.workspace_fingerprint() != fp_v0:
                                    recent_readonly_sigs.clear()
                                    consecutive_run_cmds = 0
                                tail = _last_nonempty_line(vres.get("output", ""))
                                self._log(
                                    f"    -> finish_task verify_cmd exit={vres['exit_code']}"
                                    + (f" | {tail}" if tail else "")
                                )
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
                    # Gentle step-budget warning when exactly 2 steps remain after this one.
                    rem_steps = max_steps - step
                    if finished_summary is None and idx_res == len(pending_results) - 1 and rem_steps == 2 and max_steps >= 3:
                        try:
                            obj = json.loads(result_str)
                            if isinstance(obj, dict):
                                obj["budget_warning"] = (
                                    f"Only {rem_steps} steps left on this task; finish edits and call finish_task."
                                )
                                result_str = json.dumps(obj)
                        except Exception:
                            pass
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
            else:
                # Model answered without calling a tool — check target files + verify_cmd, else nudge.
                missing = self._missing_target_files(task)
                vcmd = (task.get("verify_cmd") or "").strip()
                if missing:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Required target file(s) still missing: {', '.join(missing)}. "
                                "Create them with write_file, verify with run_cmd, then call finish_task."
                            ),
                        }
                    )
                elif vcmd:
                    fp_p0 = self.sandbox.workspace_fingerprint()
                    vres = self.sandbox.run_cmd(vcmd)
                    if self.sandbox.workspace_fingerprint() != fp_p0:
                        recent_readonly_sigs.clear()
                        consecutive_run_cmds = 0
                    self._log(f"    -> prose-turn verify_cmd exit={vres['exit_code']}")
                    if vres["exit_code"] == 0 and step >= 2:
                        return True, (msg.get("content") or "Verified via verify_cmd.")[:240]
                    if vres["exit_code"] == 0:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Verification `{vcmd}` exited 0. "
                                    "Inspect or complete any remaining details and call finish_task."
                                ),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Verification `{vcmd}` exited {vres['exit_code']}:\n{vres['output']}\n"
                                    "Use edit_file/write_file and run_cmd to fix and verify, then call finish_task."
                                ),
                            }
                        )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Use write_file/edit_file/run_cmd to perform the work, then call finish_task.",
                        }
                    )

            # Auto-compact before hitting the context wall.
            if self.tel.max_ctx > 0 and tot_tokens >= int(self.compact_ratio * self.tel.max_ctx):
                messages = self._compact_history(messages, task, plan_brief)
                recent_readonly_sigs.clear()
                consecutive_run_cmds = 0

        return False, f"Reached max_steps_per_task ({max_steps}) without verification."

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
            self._log(
                f"[q4m-agent] server: {h.get('device', 'local')} | kv={h.get('kv_cache', '?')} "
                f"| ctx={self.tel.max_ctx} | spec_ngram={h.get('spec_ngram', 0)} "
                f"| spec_mtp={h.get('spec_mtp', 0)}"
            )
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
            fv_cmd = final_verify.strip()
            vres = self.sandbox.run_cmd(fv_cmd)
            self.tel.final_verify_ok = vres["exit_code"] == 0
            tail = _last_nonempty_line(vres.get("output", ""))
            self._log(
                f"[q4m-agent] final_verify exit={vres['exit_code']}"
                + (f" | {tail}" if tail else "")
            )
            if not self.tel.final_verify_ok and self.repair_steps > 0:
                self.tel.repair_attempts += 1
                repair_task = {
                    "id": "REPAIR",
                    "title": "Fix failing final verification",
                    "files": [],
                    "verify_cmd": fv_cmd,
                    "acceptance": f"`{fv_cmd}` exits 0 with all tests passing.",
                }
                rok, rsum = self.execute_task(
                    goal,
                    tasks,
                    repair_task,
                    completed_ids,
                    max_steps_override=self.repair_steps,
                    extra_context=f"Final verify `{fv_cmd}` exited {vres['exit_code']}:\n{vres['output']}",
                )
                vres2 = self.sandbox.run_cmd(fv_cmd)
                self.tel.final_verify_ok = vres2["exit_code"] == 0
                self.tel.task_results.append(
                    {"id": "REPAIR", "title": repair_task["title"], "ok": rok and self.tel.final_verify_ok, "summary": rsum}
                )
                self._log(f"[q4m-agent] post-repair final_verify exit={vres2['exit_code']}")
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
    p.add_argument("--repair-steps", type=int, default=4, help="Max repair steps if final_verify fails (0 disables)")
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
        repair_steps=args.repair_steps,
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
