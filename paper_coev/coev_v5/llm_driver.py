"""Fail-closed CLI adapters. No stateful conversations, generated code or fallback plans."""

from __future__ import annotations

import hashlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from jsonschema import Draft202012Validator

from paper_coev.config import ROOT
from paper_coev.protocol import digest, save_json

AGY = Path.home() / ".gemini/bin/agy"
MODELS = {"agy": "gemini-4-neon-high", "codex": "gpt-6.3-astra"}
ALLOWED = {"user_input", "agent_response", "finish"}
DENY = [
    "read_file(*)",
    "write_file(*)",
    "command(*)",
    "read_url(*)",
    "execute_url(*)",
    "mcp(*)",
    "unsandboxed(*)",
]


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("ambiguous JSON keys")
    return data


def parse_json(line):
    value = json.loads(line, object_pairs_hook=_unique)
    digest(value)  # Reject nonfinite numbers, including overflow.
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value


class EventAudit:
    """One noninteractive request. Schema validation is independent of the provider."""

    def __init__(self, provider, model, cwd, schema):
        if provider not in MODELS:
            raise ValueError(provider)
        Draft202012Validator.check_schema(schema)
        self.provider, self.model, self.cwd = provider, model, Path(cwd).resolve()
        self.schema = schema
        self.started = self.turn = self.finished = False
        self.seen = set()
        self.output = None
        self.usage = None
        self.reported = None
        self.duration = None
        self.session = None

    def feed(self, event):
        if self.finished:
            raise RuntimeError("unexpected event after completion")
        if self.provider == "agy":
            self._agy(event)
        else:
            self._codex(event)

    def _agy(self, e):
        kind = e["event"]
        if "step_update" in e and (
            kind != "step_update" or e["step_update"].get("step_type") not in ALLOWED
        ):
            raise RuntimeError("rejected agy tool or unexpected step payload")
        if kind == "init" and not self.started:
            init = e["init"]
            self.reported = init["model"]
            self.session = e["conversation_id"]
            if (
                not self.session
                or self.reported != self.model
                or Path(init["cwd"]).resolve() != self.cwd
                or init["permission_mode"] != "request-review"
                or init["json_schema"] != self.schema
            ):
                raise RuntimeError("unconfirmed agy model, cwd, permission or schema")
            self.started = True
            return
        if not self.started or kind not in ("step_update", "result"):
            raise RuntimeError("unexpected agy event")
        body = e[kind]
        if body["conversation_id"] != self.session:
            raise RuntimeError("mixed conversation IDs")
        if kind == "step_update":
            step = body["step_type"]
            self.seen.add(step)
            return
        if body["status"] != "SUCCESS" or self.seen != ALLOWED or body["json_schema"] != self.schema:
            raise RuntimeError("incomplete agy response")
        self.finished = True
        self.output = body["structured_output"]
        self.usage, self.duration = body["usage"], body["duration_seconds"]

    def _codex(self, e):
        if "item" in e and e["item"].get("type") not in ("agent_message", "reasoning"):
            raise RuntimeError("rejected Codex tool or unknown item")
        if e.get("model"):
            self.reported = e["model"]
            if self.reported != self.model:
                raise RuntimeError("unexpected Codex model")
        kind = e["type"]
        if kind == "thread.started" and not self.started:
            self.session = e["thread_id"]
            self.started = True
        elif kind == "turn.started" and self.started and not self.turn:
            self.turn = True
        elif kind in ("item.started", "item.completed", "item.updated") and self.turn:
            item = e["item"]
            if kind == "item.completed" and item["type"] == "agent_message":
                self.output = item["text"]
        elif kind == "turn.completed" and self.turn:
            self.usage = e["usage"]
            self.finished = True
        else:
            raise RuntimeError("unexpected Codex event")

    def result(self):
        if not self.finished or not isinstance(self.usage, dict):
            raise RuntimeError("missing successful completion or usage")
        if any(
            type(self.usage.get(k)) is not int or self.usage[k] < 0
            for k in ("input_tokens", "output_tokens")
        ):
            raise RuntimeError("missing token counts")
        data = parse_json(self.output) if isinstance(self.output, str) else self.output
        Draft202012Validator(self.schema).validate(data)
        digest(data)
        return data


def _command(exe, provider, model, prompt, schema, schema_path):
    if provider == "agy":
        return [
            exe,
            "--model",
            model,
            "--sandbox",
            "--disable-slash-commands",
            "--settings",
            json.dumps({"permissions": {"deny": DENY}}),
            "--output-format",
            "stream-json",
            "--json-schema",
            json.dumps(schema),
            "-p",
            prompt,
        ]
    cmd = [
        exe,
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--model",
        model,
        "--color",
        "never",
        "--json",
        "--output-schema",
        str(schema_path),
    ]
    for flag in ("apps", "shell_tool", "hooks", "browser_use", "computer_use", "multi_agent", "memories"):
        cmd.extend(["--disable", flag])
    for setting in (
        'web_search="disabled"',
        "project_doc_max_bytes=0",
        'history.persistence="none"',
        'model_reasoning_effort="high"',
    ):
        cmd.extend(["-c", setting])
    return cmd + ["-"]


def _consume(proc, stream, audit, timeout):
    """Enforce the timeout even on a partial line. Save bytes before auditing."""
    deadline = time.monotonic() + timeout
    pending = b""
    with selectors.DefaultSelector() as sel:
        sel.register(proc.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not sel.select(remaining):
                raise TimeoutError("model event stream timeout")
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            stream.write(chunk)
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                audit.feed(parse_json(line))
            if len(pending) > 4_000_000:
                raise RuntimeError("oversized event")
        if pending:
            audit.feed(parse_json(pending))
    if proc.wait(timeout=max(0.01, deadline - time.monotonic())):
        raise RuntimeError("CLI exited unsuccessfully")


def request(prompt, schema, output, provider="agy", model=None, timeout=600):
    """Output directory must be fresh. A failed attempt can never become a plan."""
    model = model or MODELS[provider]
    out = Path(output).resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    schema_file = out / "schema.json"
    save_json(schema_file, schema)
    (out / "prompt.txt").write_text(prompt, encoding="utf8")
    meta = dict(
        provider=provider,
        model_requested=model,
        sampling="CLI default",
        effort="high" if provider == "codex" else "model slug",
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        schema_sha256=digest(schema),
        started_unix=time.time(),
        tool_policy="reject non-message steps",
        status="started",
    )
    save_json(out / "request.json", meta)
    audit = None
    proc = None
    started = time.monotonic()
    try:
        exe = str(AGY) if provider == "agy" else shutil.which("codex")
        if not exe or not os.access(exe, os.X_OK):
            raise RuntimeError("requested CLI unavailable")
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "HOME",
                "PATH",
                "USER",
                "LANG",
                "LC_ALL",
                "XDG_RUNTIME_DIR",
                "DBUS_SESSION_BUS_ADDRESS",
                "SSH_CONNECTION",
                "SSH_CLIENT",
                "SSH_TTY",
            )
            or k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
        }
        meta["cli"] = exe
        meta["version"] = subprocess.check_output(
            [exe, "--version"], env=env, timeout=15, cwd=ROOT.parent, text=True, stderr=subprocess.DEVNULL
        ).strip()
        # Outside the research checkout. Neither the input nor any experiment files
        # are placed in the workspace. Never put an intervention label in its path.
        with tempfile.TemporaryDirectory(prefix="job-", dir=ROOT.parent) as d:
            cwd = Path(d).resolve() / "work"
            cwd.mkdir(mode=0o700)
            meta["cwd"] = str(cwd)
            env["PWD"] = str(cwd)
            audit = EventAudit(provider, model, cwd, schema)
            # No condition name in argv, including the Codex --output-schema path.
            interface_schema = cwd.parent / "schema.json"
            if provider == "codex":
                with interface_schema.open("x") as f:
                    json.dump(schema, f)
            cmd = _command(exe, provider, model, prompt, schema, interface_schema)
            meta["argv"] = ["<prompt>" if token == prompt else token for token in cmd]
            save_json(out / "request.json", meta)
            with (
                (out / "prompt.txt").open("rb") as src,
                (out / "events.jsonl").open("xb", buffering=0) as events,
                (out / "stderr.txt").open("xb") as stderr,
            ):
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    env=env,
                    start_new_session=True,
                    stdin=src if provider == "codex" else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                )
                try:
                    _consume(proc, events, audit, timeout)
                except BaseException:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
                finally:
                    proc.stdout.close()
            if any(cwd.iterdir()):
                raise RuntimeError("unexpected workspace writes")
            response = audit.result()
        save_json(out / "response.json", response)
        meta.update(status="complete", response_sha256=digest(response))
        return response
    except BaseException as exc:
        meta.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        raw = out / "events.jsonl"
        if raw.exists():
            meta["events_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
        if audit is not None:
            meta.update(
                model_reported=audit.reported,
                usage=audit.usage,
                conversation_id=audit.session,
                provider_seconds=audit.duration,
            )
        meta.update(
            elapsed_seconds=time.monotonic() - started, returncode=proc.returncode if proc else None
        )
        save_json(out / "result.json", meta)
