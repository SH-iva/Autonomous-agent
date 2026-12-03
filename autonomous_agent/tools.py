"""Tools the agent can call. Every tool returns a string; failures come back as
'ERROR: ...' so the LLM can read them and change course."""
import ipaddress
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

from .config import Settings
from .memory import Memory

MAX_OUTPUT = 3500
UA = "Mozilla/5.0 (compatible; AutonomousAgent/1.0)"


class ToolError(Exception):
    pass


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _check_public(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError("only http(s) URLs are allowed")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise ToolError(f"cannot resolve host: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ToolError(
                f"blocked: {parsed.hostname} resolves to {ip} (non-public). For a public site this "
                "usually means local DNS/VPN is returning a bogus address; use a different source URL."
            )


class Toolbox:
    def __init__(self, workspace: Path, settings: Settings, memory: Memory):
        self.root = Path(workspace).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.memory = memory
        self._tools = {
            "list_dir": (self.list_dir, '{"path": "."}', "List files/folders in a workspace directory."),
            "read_file": (self.read_file, '{"path": "notes.txt"}', "Read a text file from the workspace."),
            "write_file": (
                self.write_file,
                '{"path": "report.md", "content": "..."}',
                "Create or overwrite a file in the workspace (use this for all deliverables).",
            ),
            "web_search": (
                self.web_search,
                '{"query": "...", "max_results": 5}',
                "Search the web; returns titles, URLs and snippets.",
            ),
            "fetch_url": (
                self.fetch_url,
                '{"url": "https://...", "offset": 0}',
                "Download a web page and return ~3000 chars of readable text starting at offset (use offset to read further).",
            ),
            "run_python": (
                self.run_python,
                '{"code": "print(1+1)"}',
                "Run Python code (stdlib + requests + bs4) with the workspace as cwd; returns stdout/stderr. "
                "Use it to compute, parse data, test code, or verify results.",
            ),
            "remember": (
                self.remember,
                '{"note": "..."}',
                "Save a short lesson/fact to long-term memory that persists across future runs.",
            ),
        }

    # ---- plumbing -------------------------------------------------------
    def describe(self) -> str:
        lines = [f'- {name}: {desc} args={example}' for name, (_, example, desc) in self._tools.items()]
        lines.append('- finish: Declare the goal complete. args={"summary": "what was achieved and where the results are"}')
        return "\n".join(lines)

    def names(self) -> list[str]:
        return list(self._tools) + ["finish"]

    def call(self, name: str, args) -> str:
        if name not in self._tools:
            return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(self.names())}"
        if not isinstance(args, dict):
            return "ERROR: 'args' must be a JSON object"
        fn = self._tools[name][0]
        try:
            return clip(fn(**args))
        except TypeError as exc:
            return f"ERROR: bad arguments for {name}: {exc}"
        except ToolError as exc:
            return f"ERROR: {exc}"
        except Exception as exc:  # tools must never crash the agent loop
            return f"ERROR: {type(exc).__name__}: {exc}"

    def _safe(self, path: str) -> Path:
        target = (self.root / str(path)).resolve()
        if target != self.root and not target.is_relative_to(self.root):
            raise ToolError("path escapes the workspace; only workspace paths are allowed")
        return target

    # ---- perception helper (not an LLM tool) -----------------------------
    def tree(self, max_entries: int = 60) -> str:
        rows: list[str] = []
        for path in sorted(self.root.rglob("*")):
            rel = path.relative_to(self.root)
            if ".agent" in rel.parts:
                continue
            if len(rel.parts) > 3:
                continue
            rows.append(f"{rel}/" if path.is_dir() else f"{rel} ({path.stat().st_size} bytes)")
            if len(rows) >= max_entries:
                rows.append("...")
                break
        return "\n".join(rows) or "(workspace is empty)"

    # ---- tools -----------------------------------------------------------
    def list_dir(self, path: str = ".") -> str:
        target = self._safe(path)
        if not target.is_dir():
            raise ToolError(f"not a directory: {path}")
        rows = []
        for child in sorted(target.iterdir()):
            if child.name == ".agent":
                continue
            rows.append(f"[dir]  {child.name}" if child.is_dir() else f"[file] {child.name} ({child.stat().st_size} bytes)")
        return "\n".join(rows) or "(empty)"

    def read_file(self, path: str) -> str:
        target = self._safe(path)
        if not target.is_file():
            raise ToolError(f"file not found: {path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str, content: str) -> str:
        target = self._safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return f"wrote {len(str(content))} chars to {path}"

    def remember(self, note: str) -> str:
        self.memory.add(note)
        return "saved to long-term memory"

    def web_search(self, query: str, max_results: int = 5) -> str:
        n = max(1, min(int(max_results), 10))
        if self.settings.tavily_key:
            resp = requests.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {self.settings.tavily_key}"},
                json={"api_key": self.settings.tavily_key, "query": query, "max_results": n},
                timeout=30,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            lines = [f"{i}. {r.get('title')}\n   {r.get('url')}\n   {r.get('content', '')[:400]}" for i, r in enumerate(results, 1)]
            return "\n".join(lines) or "no results"
        # Fallback: DuckDuckGo HTML endpoint (best effort, no key needed)
        resp = requests.post(
            "https://html.duckduckgo.com/html/", data={"q": query}, headers={"User-Agent": UA}, timeout=20
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        lines = []
        for i, link in enumerate(soup.select("a.result__a")[:n], 1):
            href = link.get("href", "")
            if "uddg=" in href:
                href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
            holder = link.find_parent(class_="result")
            snippet_el = holder.select_one(".result__snippet") if holder else None
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            lines.append(f"{i}. {link.get_text(' ', strip=True)}\n   {href}\n   {snippet[:400]}")
        return "\n".join(lines) or "no results (try a different query)"

    def fetch_url(self, url: str, offset: int = 0) -> str:
        _check_public(url)
        resp = requests.get(url, headers={"User-Agent": UA}, timeout=20)
        _check_public(resp.url)
        resp.raise_for_status()
        body = resp.content[:2_000_000].decode(resp.encoding or "utf-8", errors="replace")
        if "html" in resp.headers.get("content-type", "").lower():
            soup = BeautifulSoup(body, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
                tag.decompose()
            lines = [ln.strip() for ln in soup.get_text("\n").splitlines()]
            body = "\n".join(ln for ln in lines if ln)
        start = max(0, int(offset))
        page = body[start : start + 3000]
        rest = len(body) - (start + len(page))
        if rest > 0:
            page += f"\n...[page continues: {rest} more chars; call fetch_url again with offset={start + len(page)}]"
        return page or "(no text at this offset)"

    def run_python(self, code: str, timeout: int = 30) -> str:
        scratch = self.root / ".agent" / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        script = scratch / f"run_{int(time.time() * 1000)}.py"
        script.write_text(str(code), encoding="utf-8")
        # Minimal environment so generated code never sees the agent's API keys.
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "HOME", "TEMP", "TMP", "LANG")}
        env["PYTHONIOENCODING"] = "utf-8"
        limit = max(1, min(int(timeout), self.settings.code_timeout))
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=self.root, capture_output=True, text=True, timeout=limit, env=env,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: code timed out after {limit}s"
        return f"exit_code={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
