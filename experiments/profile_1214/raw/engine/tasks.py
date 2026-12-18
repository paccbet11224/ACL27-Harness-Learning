"""Pure-Python, thread-safe, deterministic wrappers for 3 real CMU benchmark tasks:
  1. budget     (budget_approval_s2l_medium)
  2. attendance (attendance_payroll_audit_s2l_medium)
  3. anomaly    (machine_operating_s2l)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(os.environ.get("CMU_REPO", "./migration-analysis")).resolve()
LOCA_ROOT = REPO_ROOT / "LOCA-bench"
MCP_CONVERT_ROOT = LOCA_ROOT / "mcp_convert"
VENV_PYTHON = sys.executable


def _install_stubs():
    if "dspy" not in sys.modules:
        m = types.ModuleType("dspy")
        m.LM = object
        sys.modules["dspy"] = m
    if "openhands" not in sys.modules:
        oh = types.ModuleType("openhands")
        sdk = types.ModuleType("openhands.sdk")
        sdk.Tool = lambda **kw: kw
        tools_pkg = types.ModuleType("openhands.tools")
        for sub in ["terminal", "file_editor", "task_tracker", "browser_use"]:
            sm = types.ModuleType(f"openhands.tools.{sub}")
            for cls in ["TerminalTool", "FileEditorTool", "TaskTrackerTool", "BrowserToolSet"]:
                setattr(sm, cls, type(cls, (), {"name": cls}))
            sys.modules[f"openhands.tools.{sub}"] = sm
        sys.modules["openhands"] = oh
        sys.modules["openhands.sdk"] = sdk
        sys.modules["openhands.tools"] = tools_pkg
    if "common.mcp.server_base" not in sys.modules:
        sb = types.ModuleType("common.mcp.server_base")

        class BaseMCPServer:
            def __init__(self, name, version="1.0.0"):
                self.name = name
                self.version = version

            def create_text_response(self, text):
                return text

        sb.BaseMCPServer = BaseMCPServer
        sys.modules["common.mcp.server_base"] = sb
    for p in (str(REPO_ROOT), str(LOCA_ROOT), str(MCP_CONVERT_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


_install_stubs()

import pandas as pd
from src.task_setups import (
    budget_approval_s2l as budget_setup,
    attendance_payroll_audit_s2l as attendance_setup,
    machine_operating_s2l as anomaly_setup,
    woocommerce_stock_alert_s2l as stock_setup,
    ab_testing_s2l as ab_setup,
    expense_reconciliation_s2l as expense_setup,
)
from src.task_evals import (
    budget_approval_s2l as budget_eval,
    attendance_payroll_audit_s2l as attendance_eval,
    machine_operating_s2l as anomaly_eval,
    woocommerce_stock_alert_s2l as stock_eval,
    ab_testing_s2l as ab_eval,
    expense_reconciliation_s2l as expense_eval,
)
from mcps.agent_company.server import build_reply, next_tick, append_message
from mcps.google_cloud.server import GoogleCloudMCPServer
from mcps.woocommerce.server import WooCommerceMCPServer
from mcps.google_sheet.server import GoogleSheetMCPServer
from mcps.email.server import EmailMCPServer

_GCP_INIT_LOCK = threading.Lock()


def load_task_instances(task_name: str, n_instances: int = 18) -> List[dict]:
    """Deterministic stratified selection of N instances per task."""
    if task_name == "budget":
        data = json.loads((REPO_ROOT / "data/budget_approval_s2l_medium.json").read_text())
        by_t: Dict[str, list] = {}
        for x in data:
            by_t.setdefault(x.get("template_id", "default"), []).append(x)
        out = []
        per_t = max(1, n_instances // len(by_t))
        for k in sorted(by_t.keys()):
            out.extend(by_t[k][:per_t])
        return out[:n_instances]
    elif task_name == "attendance":
        data = json.loads((REPO_ROOT / "data/attendance_payroll_audit_s2l_medium.json").read_text())
        by_t = {}
        for x in data:
            by_t.setdefault(x.get("template_id", "default"), []).append(x)
        out = []
        per_t = max(1, n_instances // len(by_t))
        for k in sorted(by_t.keys()):
            out.extend(by_t[k][:per_t])
        return out[:n_instances]
    elif task_name == "anomaly":
        data = json.loads((REPO_ROOT / "data/machine_operating_s2l.json").read_text())
        return data[:n_instances]
    elif task_name == "stock_alert":
        data = json.loads((REPO_ROOT / "data/woocommerce_stock_alert_s2l.json").read_text())
        return data[:n_instances]
    elif task_name == "ab_testing":
        diffs = ["easy", "medium", "hard"]
        return [
            {
                "id": f"ab_testing_{i}",
                "seed": 100 + i * 7,
                "num_scenarios": 4,
                "num_days": 5,
                "difficulty": diffs[i % len(diffs)],
            }
            for i in range(n_instances)
        ]
    elif task_name == "expense":
        return [expense_setup.build_example(i, 200 + i * 13) for i in range(n_instances)]
    else:
        raise ValueError(f"Unknown task: {task_name}")


def _safe_resolve(workspace: Path, rel_or_abs: str) -> Path:
    p = Path(str(rel_or_abs).strip())
    if p.is_absolute():
        s = str(p)
        if s.startswith("/workspace/"):
            p = workspace / s[len("/workspace/"):]
        elif str(p.resolve()).startswith(str(workspace.resolve())):
            p = p.resolve()
        else:
            p = workspace / p.name
    else:
        p = (workspace / p).resolve()
    ws_res = workspace.resolve()
    if not (p == ws_res or str(p).startswith(str(ws_res) + os.sep)):
        raise PermissionError(f"Path outside workspace: {rel_or_abs}")
    return p


class TaskEnvironment:
    """Thread-safe isolated environment for one CMU task episode."""

    def __init__(self, task_name: str, example: dict):
        self.task_name = task_name
        self.example = example
        self._tmpdir = tempfile.TemporaryDirectory(prefix=f"hp_{task_name}_")
        root = Path(self._tmpdir.name)
        self.workspace = root / "ws"
        self.log_dir = root / "ws_logs"
        self.workspace.mkdir()
        self.log_dir.mkdir()
        self._gcp_server = None
        self._wc_server = None
        self._gs_server = None
        self._em_server = None
        self.state_path = None

        if task_name == "budget":
            budget_setup.setup_workspace(str(self.workspace), str(self.log_dir), example)
            self.user_prompt = budget_setup.build_prompt(example)
            self.state_path = self.workspace / "local_db" / "agent_company" / "state.json"
        elif task_name == "attendance":
            attendance_setup.setup_workspace(str(self.workspace), str(self.log_dir), example)
            self.user_prompt = attendance_setup.build_prompt(example)
        elif task_name == "anomaly":
            anomaly_setup.setup_workspace(str(self.workspace), str(self.log_dir), example)
            self.user_prompt = example["prompt"]
            gcloud_dir = self.workspace / "local_db" / "google_cloud"
            with _GCP_INIT_LOCK:
                os.environ["GOOGLE_CLOUD_DATA_DIR"] = str(gcloud_dir)
                os.environ["LOCA_QUIET"] = "1"
                self._gcp_server = GoogleCloudMCPServer()
        elif task_name == "stock_alert":
            with _GCP_INIT_LOCK:
                os.environ["LOCA_QUIET"] = "1"
                stock_setup.setup_workspace(str(self.workspace), str(self.log_dir), example)
                os.environ["WOOCOMMERCE_DATA_DIR"] = str(self.workspace / "local_db" / "woocommerce")
                os.environ["GOOGLE_SHEET_DATA_DIR"] = str(self.workspace / "local_db" / "google_sheets")
                os.environ["EMAIL_DATA_DIR"] = str(self.workspace / "local_db" / "emails")
                self._wc_server = WooCommerceMCPServer()
                self._gs_server = GoogleSheetMCPServer()
                self._em_server = EmailMCPServer()
            self.user_prompt = example["prompt"]
        elif task_name == "ab_testing":
            ab_setup.setup_workspace(str(self.workspace), str(self.log_dir), example)
            self.user_prompt = ab_setup.TASK_INSTRUCTION
            gcloud_dir = self.workspace / "local_db" / "google_cloud"
            with _GCP_INIT_LOCK:
                os.environ["GOOGLE_CLOUD_DATA_DIR"] = str(gcloud_dir)
                os.environ["LOCA_QUIET"] = "1"
                self._gcp_server = GoogleCloudMCPServer()
        elif task_name == "expense":
            expense_setup.setup_workspace(str(self.workspace), str(self.log_dir), example)
            self.user_prompt = example["prompt"]
        else:
            raise ValueError(task_name)

        self.tools_map: Dict[str, Tuple[dict, Any]] = {}
        self._register_all_tools()

    def close(self):
        self._tmpdir.cleanup()

    def _add_tool(self, name: str, description: str, parameters: dict, fn):
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        self.tools_map[name] = (schema, fn)

    def _register_all_tools(self):
        # Universal workspace tools
        self._add_tool(
            "list_files",
            "List files and directories inside the workspace (optionally in a subdirectory).",
            {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative subdirectory path (optional)"}
                },
                "required": [],
            },
            self._tool_list_files,
        )
        self._add_tool(
            "read_file",
            "Read text or Excel file contents inside the workspace.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace"}
                },
                "required": ["path"],
            },
            self._tool_read_file,
        )
        self._add_tool(
            "write_file",
            "Write text content to a file in the workspace (creates parent dirs if needed).",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Output file path relative to workspace"},
                    "content": {"type": "string", "description": "Full file text content"},
                },
                "required": ["path", "content"],
            },
            self._tool_write_file,
        )
        self._add_tool(
            "run_python",
            "Execute Python 3 code in the workspace directory (pandas, openpyxl, numpy, csv, json, math installed). Print outputs to stdout.",
            {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python 3 code snippet to run"}
                },
                "required": ["code"],
            },
            self._tool_run_python,
        )

        # Extra workspace utility tools for attendance & expense (Base includes auxiliary tools; H1 prunes them)
        if self.task_name in ("attendance", "expense"):
            self._add_tool(
                "file_info",
                "Get byte size and line count of a workspace file.",
                {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                self._tool_file_info,
            )
            self._add_tool(
                "search_in_files",
                "Search for a keyword across workspace text/CSV files.",
                {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]},
                self._tool_search_files,
            )
            self._add_tool(
                "check_directory_tree",
                "Display recursive tree of all workspace files.",
                {"type": "object", "properties": {}, "required": []},
                self._tool_dir_tree,
            )
            if self.task_name == "attendance":
                self._add_tool(
                    "inspect_attendance_workspace",
                    "High-level macro tool: list all files under Documents/ and preview their headers, formats, and first 12 lines in one call.",
                    {"type": "object", "properties": {}, "required": []},
                    self._macro_attendance_inspect,
                )
            else:
                self._add_tool(
                    "inspect_finance_workspace",
                    "High-level macro tool: read Documents/Finance/category_rules.txt and preview column names, row counts, and first 6 rows of expenses.xlsx, invoices.xlsx, and payments.xlsx in one call.",
                    {"type": "object", "properties": {}, "required": []},
                    self._macro_finance_inspect,
                )

        if self.task_name == "budget":
            self._add_tool(
                "agent_company_health_check",
                "Check whether the Agent Company server is available.",
                {"type": "object", "properties": {}, "required": []},
                lambda args: "Agent Company MCP server is running.",
            )
            self._add_tool(
                "agent_company_list_contacts",
                "List all available contacts for the current task instance.",
                {"type": "object", "properties": {}, "required": []},
                self._ac_list_contacts,
            )
            self._add_tool(
                "agent_company_list_documents",
                "List all available document paths for the current task instance.",
                {"type": "object", "properties": {}, "required": []},
                self._ac_list_docs,
            )
            self._add_tool(
                "agent_company_read_document",
                "Read the full contents of a task document by path.",
                {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Document path from list_documents"}},
                    "required": ["path"],
                },
                self._ac_read_doc,
            )
            self._add_tool(
                "agent_company_send_message",
                "Send a message to a contact and receive the contact's reply.",
                {
                    "type": "object",
                    "properties": {
                        "recipient": {"type": "string", "description": "Contact name"},
                        "message": {"type": "string", "description": "Message body"},
                    },
                    "required": ["recipient", "message"],
                },
                self._ac_send_msg,
            )
            self._add_tool(
                "agent_company_get_conversation_history",
                "Get the full conversation history for a contact.",
                {
                    "type": "object",
                    "properties": {"recipient": {"type": "string", "description": "Contact name"}},
                    "required": ["recipient"],
                },
                self._ac_get_history,
            )
            self._add_tool(
                "gather_budget_brief",
                "High-level macro tool: fetch all contacts AND read all company documents in one structured JSON response.",
                {"type": "object", "properties": {}, "required": []},
                self._macro_budget_brief,
            )

        if self.task_name in ("anomaly", "ab_testing"):
            for tname, tdef in self._gcp_server.tool_registry.tools.items():
                def _make_gcp_fn(name=tname, handler=tdef.handler):
                    def _run(args: dict):
                        call_args = dict(args or {})
                        if name == "storage_upload_file" and "source_file_path" in call_args:
                            try:
                                resolved = _safe_resolve(self.workspace, str(call_args["source_file_path"]))
                                call_args["source_file_path"] = str(resolved)
                            except Exception:
                                pass
                        res = asyncio.run(handler(call_args))
                        if isinstance(res, list):
                            return "\n".join(getattr(x, "text", str(x)) for x in res)
                        return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False, default=str)
                    return _run

                self._add_tool(tname, tdef.description, tdef.input_schema, _make_gcp_fn())

            if self.task_name == "anomaly":
                self._add_tool(
                    "query_bigquery_to_csv",
                    "High-level macro tool: run a BigQuery SQL query, save ALL rows directly to a local CSV file in the workspace, and return only columns, row count, and first 5 rows.",
                    {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "SQL query for BigQuery"},
                            "output_csv": {"type": "string", "description": "Workspace CSV path, e.g. sensor_data.csv"},
                        },
                        "required": ["query", "output_csv"],
                    },
                    self._macro_bq_to_csv,
                )
            else:
                self._add_tool(
                    "export_ab_tables_to_csv",
                    "High-level macro tool: discover all BigQuery tables in `ab_testing_s2l`, export each scenario table to `ab_data/<scenario>.csv` in the workspace, and return table names, columns, row counts, and preview of record.csv.",
                    {"type": "object", "properties": {}, "required": []},
                    self._macro_ab_export,
                )

        if self.task_name == "stock_alert":
            for srv in (self._wc_server, self._gs_server, self._em_server):
                for tname, tdef in srv.tool_registry.tools.items():
                    def _make_mcp_fn(handler=tdef.handler):
                        def _run(args: dict):
                            res = asyncio.run(handler(dict(args or {})))
                            if isinstance(res, list):
                                return "\n".join(getattr(x, "text", str(x)) for x in res)
                            return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False, default=str)
                        return _run
                    self._add_tool(tname, tdef.description, tdef.input_schema, _make_mcp_fn())
            self._add_tool(
                "fetch_low_stock_summary",
                "High-level macro tool: read workspace credentials/template files, list spreadsheets, fetch all WooCommerce products, and return which products have stock_quantity < stock_threshold in one compact JSON response.",
                {"type": "object", "properties": {}, "required": []},
                self._macro_stock_summary,
            )

    # --- Tool implementations ---
    def _tool_list_files(self, args: dict) -> str:
        sub = args.get("subdir") or ""
        target = _safe_resolve(self.workspace, sub) if sub else self.workspace
        if not target.exists():
            return f"Error: directory not found: {sub}"
        items = []
        for p in sorted(target.iterdir()):
            if p.name in ("local_db", "_tmp_exec.py"):
                continue
            items.append(f"{p.name}/" if p.is_dir() else f"{p.name} ({p.stat().st_size} bytes)")
        return "\n".join(items) if items else "(empty directory)"

    def _tool_read_file(self, args: dict) -> str:
        p = _safe_resolve(self.workspace, args["path"])
        if not p.exists():
            return f"Error: file not found: {args['path']}"
        if p.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(p)
            return f"Excel file {p.name} ({len(df)} rows, cols={list(df.columns)}):\n" + df.to_csv(index=False)
        return p.read_text(encoding="utf-8", errors="replace")

    def _tool_write_file(self, args: dict) -> str:
        p = _safe_resolve(self.workspace, args["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        txt = str(args["content"])
        p.write_text(txt, encoding="utf-8")
        return f"Wrote {len(txt)} chars to {args['path']}"

    def _tool_run_python(self, args: dict) -> str:
        code = str(args.get("code", ""))
        script = self.workspace / "_tmp_exec.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [VENV_PYTHON, str(script)],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=15,
            )
            out = (proc.stdout or "") + (("\nSTDERR:\n" + proc.stderr) if proc.stderr else "")
            if not out.strip():
                out = f"(exit code {proc.returncode}, no stdout)"
            return out[:12000]
        except subprocess.TimeoutExpired:
            return "Error: Python execution timed out after 15s."
        finally:
            if script.exists():
                script.unlink()

    def _tool_file_info(self, args: dict) -> str:
        p = _safe_resolve(self.workspace, args["path"])
        if not p.exists():
            return f"Error: not found {args['path']}"
        txt = p.read_text(encoding="utf-8", errors="replace")
        return f"{args['path']}: {p.stat().st_size} bytes, {len(txt.splitlines())} lines"

    def _tool_search_files(self, args: dict) -> str:
        kw = str(args.get("keyword", "")).lower()
        hits = []
        for p in sorted(self.workspace.rglob("*")):
            if p.is_file() and "local_db" not in p.parts and p.suffix in (".txt", ".csv", ".md", ".json"):
                for idx, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                    if kw in line.lower():
                        hits.append(f"{p.relative_to(self.workspace)}:{idx}: {line[:120]}")
                        if len(hits) >= 20:
                            return "\n".join(hits)
        return "\n".join(hits) if hits else "No matches."

    def _tool_dir_tree(self, args: dict) -> str:
        lines = []
        for p in sorted(self.workspace.rglob("*")):
            if "local_db" in p.parts or p.name == "_tmp_exec.py":
                continue
            lines.append(str(p.relative_to(self.workspace)) + ("/" if p.is_dir() else ""))
        return "\n".join(lines)

    # --- Thread-safe Agent Company handlers ---
    def _ac_load(self) -> dict:
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _ac_save(self, st: dict):
        self.state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")

    def _ac_list_contacts(self, args: dict) -> str:
        return json.dumps(self._ac_load()["contacts"], ensure_ascii=False)

    def _ac_list_docs(self, args: dict) -> str:
        return json.dumps(sorted(self._ac_load()["documents"].keys()), ensure_ascii=False)

    def _ac_read_doc(self, args: dict) -> str:
        st = self._ac_load()
        path = args["path"]
        if path not in st["documents"]:
            return f"Error: document not found: {path}. Available: {sorted(st['documents'].keys())}"
        content = st["documents"][path]
        st["document_access_log"].append({"path": path, "tick": next_tick(st)})
        self._ac_save(st)
        return content

    def _ac_send_msg(self, args: dict) -> str:
        st = self._ac_load()
        recipient = args["recipient"]
        message = args["message"]
        if recipient not in st["npc_profiles"]:
            return f"Error: unknown contact '{recipient}'. Available: {sorted(st['npc_profiles'].keys())}"
        append_message(st, "agent", recipient, message)
        reply = build_reply(st["npc_profiles"][recipient], message)
        append_message(st, "npc", recipient, reply)
        self._ac_save(st)
        return json.dumps({"recipient": recipient, "reply": reply}, ensure_ascii=False)

    def _ac_get_history(self, args: dict) -> str:
        st = self._ac_load()
        recipient = args["recipient"]
        if recipient not in st["threads"]:
            return f"Error: unknown contact '{recipient}'"
        return json.dumps(st["threads"][recipient], ensure_ascii=False)

    # --- Macro tools (H5 / C2) ---
    def _macro_budget_brief(self, args: dict) -> str:
        st = self._ac_load()
        docs_out = {}
        for path in sorted(st["documents"].keys()):
            docs_out[path] = st["documents"][path]
            st["document_access_log"].append({"path": path, "tick": next_tick(st)})
        self._ac_save(st)
        return json.dumps({"contacts": st["contacts"], "documents": docs_out}, ensure_ascii=False, indent=2)

    def _macro_attendance_inspect(self, args: dict) -> str:
        out = {}
        docs_dir = self.workspace / "Documents"
        if docs_dir.exists():
            for p in sorted(docs_dir.rglob("*")):
                if p.is_file():
                    rel = str(p.relative_to(self.workspace))
                    lines = p.read_text(errors="replace").splitlines()
                    out[rel] = {"num_lines": len(lines), "preview": "\n".join(lines[:12])}
        return json.dumps(out, ensure_ascii=False, indent=2)

    def _macro_bq_to_csv(self, args: dict) -> str:
        query = str(args["query"])
        out_csv = args["output_csv"]
        # Automatically normalize standard BigQuery table syntax to the mock SQLite table name
        q_norm = re.sub(
            r"`?(?:local-project\.)?machine_operating\.live_sensor`?",
            '"local-project_machine_operating_live_sensor"',
            query,
        )
        if "local-project_machine_operating_live_sensor" in q_norm and '"local-project_machine_operating_live_sensor"' not in q_norm:
            q_norm = q_norm.replace("local-project_machine_operating_live_sensor", '"local-project_machine_operating_live_sensor"')
        res = self._gcp_server.db.run_bigquery_query(q_norm)
        if res.get("status") == "ERROR":
            return f"SQL Error: {res.get('error', res)}"
        rows = res.get("results", [])
        p = _safe_resolve(self.workspace, out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(p, index=False)
        preview = df.head(5).to_csv(index=False)
        return f"Saved {len(df)} rows (columns={list(df.columns)}) to {out_csv}.\nFirst 5 rows:\n{preview}"

    def _macro_finance_inspect(self, args: dict) -> str:
        out: Dict[str, Any] = {}
        fdir = self.workspace / "Documents" / "Finance"
        rules = fdir / "category_rules.txt"
        if rules.exists():
            out["category_rules.txt"] = rules.read_text(errors="replace")
        for fn in ["expenses.xlsx", "invoices.xlsx", "payments.xlsx"]:
            fp = fdir / fn
            if fp.exists():
                df = pd.read_excel(fp)
                out[fn] = {"rows": len(df), "columns": list(df.columns), "head": df.head(6).to_dict(orient="records")}
        return json.dumps(out, ensure_ascii=False, indent=2, default=str)

    def _macro_ab_export(self, args: dict) -> str:
        res = self._gcp_server.db.run_bigquery_query('SELECT name FROM sqlite_master WHERE type="table"')
        tables = [r["name"] for r in res.get("results", [])]
        out_dir = self.workspace / "ab_data"
        out_dir.mkdir(exist_ok=True)
        info = {}
        for tbl in tables:
            qr = self._gcp_server.db.run_bigquery_query(f'SELECT * FROM "{tbl}"')
            df = pd.DataFrame(qr.get("results", []))
            short = tbl.split("_ab_")[-1] if "_ab_" in tbl else tbl
            csv_path = out_dir / f"{short}.csv"
            df.to_csv(csv_path, index=False)
            info[tbl] = {"saved_to": f"ab_data/{short}.csv", "rows": len(df), "columns": list(df.columns), "head": df.head(3).to_dict(orient="records")}
        rec_p = self.workspace / "record.csv"
        rec_txt = rec_p.read_text(errors="replace") if rec_p.exists() else ""
        return json.dumps({"tables": info, "record_csv_template": rec_txt}, ensure_ascii=False, indent=2, default=str)

    def _macro_stock_summary(self, args: dict) -> str:
        out: Dict[str, Any] = {}
        for fn in ["admin_credentials.txt", "purchasing_manager_email.txt", "stock_alert_email_template.md"]:
            fp = self.workspace / fn
            if fp.exists():
                out[fn] = fp.read_text(errors="replace")
        prods = self._wc_server.db.list_products() if hasattr(self._wc_server.db, "list_products") else []
        out["products"] = prods
        sheets = self._gs_server.db.list_spreadsheets() if hasattr(self._gs_server.db, "list_spreadsheets") else []
        out["spreadsheets"] = sheets
        return json.dumps(out, ensure_ascii=False, indent=2, default=str)

    def execute_tool(self, name: str, arguments: dict) -> Tuple[str, bool]:
        if name not in self.tools_map:
            return f"Error: unknown tool '{name}'", True
        _, fn = self.tools_map[name]
        try:
            out = fn(arguments or {})
            out_s = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
            is_err = out_s.startswith("Error:") or out_s.startswith("SQL Error:")
            return out_s, is_err
        except Exception as e:
            return f"Error executing {name}: {type(e).__name__}: {e}", True

    def prefinish_missing_checks(self) -> List[str]:
        """Deterministic completion precondition check used ONLY by H2 / C2 guardrail hooks."""
        missing = []
        if self.task_name == "budget":
            st = self._ac_load()
            if len(st.get("document_access_log", [])) == 0:
                missing.append("You have not read any company documents yet (use agent_company_read_document).")
            contacted = {k for k, v in st.get("threads", {}).items() if any(e["sender"] == "agent" for e in v)}
            if len(contacted) == 0:
                missing.append("You have not messaged any contacts yet (use agent_company_send_message).")
            res_txt = self.workspace / "result.txt"
            if res_txt.exists() and not res_txt.read_text(encoding="utf-8").strip():
                missing.append("result.txt exists in workspace for recording confirmed reductions, but it is still empty.")
        elif self.task_name == "attendance":
            has_xlsx = (self.workspace / "attendance-payroll-audit.xlsx").exists()
            has_csv = (self.workspace / "attendance-payroll-audit.csv").exists()
            if not (has_xlsx or has_csv):
                missing.append("Neither attendance-payroll-audit.xlsx nor attendance-payroll-audit.csv has been written in the workspace yet.")
        elif self.task_name == "anomaly":
            db = self._gcp_server.db
            bucket = db.get_storage_bucket("iot_anomaly_reports")
            if not bucket:
                missing.append("Cloud Storage bucket 'iot_anomaly_reports' has not been created yet (use storage_create_bucket).")
            else:
                objs = db.list_storage_objects("iot_anomaly_reports") or []
                csvs = [o["name"] for o in objs if o.get("name", "").startswith("anomaly_report") and o["name"].endswith(".csv")]
                if not csvs:
                    missing.append("No anomaly_report*.csv file has been uploaded to bucket 'iot_anomaly_reports' (use storage_upload_file).")
        elif self.task_name == "stock_alert":
            # Check Google Sheet has newly added rows beyond initial header (row 0) + 1 example (row 1)
            new_rows = 0
            try:
                cells_f = self.workspace / "local_db" / "google_sheets" / "cells.json"
                if cells_f.exists():
                    cells = json.loads(cells_f.read_text(errors="replace"))
                    row_ids = set()
                    for k, v in cells.items():
                        parts = k.rsplit("_", 2)
                        if len(parts) == 3 and parts[1].isdigit() and str(v.get("value", "")).strip():
                            r_idx = int(parts[1])
                            if r_idx >= 2:
                                row_ids.add(r_idx)
                    new_rows = len(row_ids)
            except Exception:
                pass
            if new_rows == 0:
                missing.append("No new low-stock product rows have been added to the 'Stock Alert' Google Sheet yet (only the 1 pre-populated example row exists).")
            em_db = self._em_server.db
            try:
                sent = em_db.get_emails(folder="Sent") if hasattr(em_db, "get_emails") else []
            except Exception:
                sent = []
            if len(sent) == 0:
                missing.append("No stock alert emails have been sent yet (login to email and call send_email for each low-stock product).")
        elif self.task_name == "ab_testing":
            rec = self.workspace / "record.csv"
            filled_rows = 0
            if rec.exists():
                for line in rec.read_text(errors="replace").strip().splitlines()[1:]:
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3 and parts[1] and parts[2]:
                        try:
                            float(parts[1].rstrip("%"))
                            float(parts[2].rstrip("%"))
                            filled_rows += 1
                        except ValueError:
                            pass
            if filled_rows < 2:
                missing.append("record.csv has not been filled with numeric per-scenario and overall conversion rates yet (currently still empty template).")
            db = self._gcp_server.db
            has_b = db.get_storage_bucket("promo-assets-for-b") is not None
            try:
                logs = db.read_logs(log_name="abtesting_logging") if hasattr(db, "read_logs") else []
            except Exception:
                logs = []
            if not has_b and not logs:
                missing.append("Neither bucket 'promo-assets-for-b' (if B wins) nor log entry in 'abtesting_logging' (if A wins/tie) has been created yet.")
        elif self.task_name == "expense":
            for fn in ["expenses_corrected.xlsx", "expense_analysis.csv", "flagged_payments.xlsx"]:
                if not (self.workspace / fn).exists():
                    missing.append(f"Required output file `{fn}` has not been created in the workspace root yet.")
        return missing

    def evaluate(self) -> Dict[str, Any]:
        if self.task_name == "budget":
            try:
                res = budget_eval.run_single_instance_eval(str(self.workspace), self.example, lm=None)
            except Exception as e:
                res = {"score": 0.0, "feedback": f"Malformed output during eval: {type(e).__name__}: {e}"}
            score = float(res.get("score", 0.0))
            return {
                "cmu_score": score,
                "strict_pass": 1.0 if score >= 0.999 else 0.0,
                "progress_score": score,
                "feedback": res.get("feedback", ""),
            }
        elif self.task_name == "attendance":
            try:
                res = attendance_eval.run_single_instance_eval(str(self.workspace), self.example, lm=None)
            except Exception as e:
                res = {"score": 0.0, "feedback": f"Malformed output during eval: {type(e).__name__}: {e}"}
            score = float(res.get("score", 0.0))
            prog = score
            if prog < 1.0:
                expected = json.loads((self.log_dir / "groundtruth" / "expected.json").read_text())
                tid = expected["template_id"]
                fname = "attendance-payroll-audit.csv" if "csv" in tid else "attendance-payroll-audit.xlsx"
                fpath = self.workspace / fname
                if fpath.exists() and fpath.stat().st_size > 0:
                    prog = 0.20
                    try:
                        df = pd.read_csv(fpath) if fname.endswith(".csv") else pd.read_excel(fpath)
                        if len(df) > 0:
                            prog = 0.35
                            gt_rows = expected.get("primary_df_records", [])
                            if gt_rows:
                                gt_df = pd.DataFrame(gt_rows)
                                gt_depts = {str(v).strip().lower() for v in gt_df.iloc[:, 0].tolist()}
                                got_vals = {str(v).strip().lower() for v in df.iloc[:, 0].tolist()}
                                overlap = len(gt_depts & got_vals) / max(len(gt_depts), 1)
                                prog = 0.35 + 0.25 * overlap
                                # Check numeric column accuracy on overlapping departments
                                if overlap > 0 and len(df.columns) >= len(gt_df.columns):
                                    hits, tot = 0, 0
                                    got_map = {str(r.iloc[0]).strip().lower(): r for _, r in df.iterrows()}
                                    for _, gr in gt_df.iterrows():
                                        dk = str(gr.iloc[0]).strip().lower()
                                        if dk in got_map:
                                            ar = got_map[dk]
                                            for ci in range(1, min(len(gt_df.columns), len(df.columns))):
                                                try:
                                                    gv = float(gr.iloc[ci])
                                                    av = float(ar.iloc[ci])
                                                    tot += 1
                                                    if abs(av - gv) <= max(0.02 * abs(gv), 0.05):
                                                        hits += 1
                                                except Exception:
                                                    pass
                                    if tot > 0:
                                        prog = 0.35 + 0.20 * overlap + 0.40 * (hits / tot)
                    except Exception:
                        pass
            return {
                "cmu_score": score,
                "strict_pass": 1.0 if score >= 0.999 else 0.0,
                "progress_score": round(float(min(1.0, prog)), 4),
                "feedback": res.get("feedback", ""),
            }
        elif self.task_name == "anomaly":
            try:
                res = anomaly_eval.run_single_instance_eval(str(self.workspace), self.example, lm=None)
            except Exception as e:
                res = {"score": 0.0, "feedback": f"Malformed output during eval: {type(e).__name__}: {e}"}
            score = float(res.get("score", 0.0))
            prog = score
            if prog < 1.0:
                fb = res.get("feedback", "")
                db = self._gcp_server.db
                bucket = db.get_storage_bucket("iot_anomaly_reports")
                if bucket:
                    prog = 0.20
                    objs = db.list_storage_objects("iot_anomaly_reports") or []
                    csvs = [o["name"] for o in objs if o.get("name", "").startswith("anomaly_report") and o["name"].endswith(".csv")]
                    if csvs:
                        prog = 0.35
                        m_p = re.search(r"precision=([0-9.]+)%", fb)
                        m_r = re.search(r"recall=([0-9.]+)%", fb)
                        if m_p and m_r:
                            p_val = float(m_p.group(1)) / 100.0
                            r_val = float(m_r.group(1)) / 100.0
                            f1 = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
                            prog = 0.35 + 0.65 * f1
            return {
                "cmu_score": score,
                "strict_pass": 1.0 if score >= 0.999 else 0.0,
                "progress_score": round(float(min(1.0, prog)), 4),
                "feedback": res.get("feedback", ""),
            }
        elif self.task_name == "stock_alert":
            try:
                res = stock_eval.run_single_instance_eval(str(self.workspace), self.example, lm=None)
            except Exception as e:
                res = {"score": 0.0, "feedback": f"Malformed output during eval: {type(e).__name__}: {e}"}
            score = float(res.get("score", 0.0))
            prog = score
            if prog < 1.0:
                fb = res.get("feedback", "").lower()
                # Sheet partial credit: 0.0 if no new rows beyond initial row 0 (header) & row 1 (example)
                new_rows = 0
                try:
                    cells_f = self.workspace / "local_db" / "google_sheets" / "cells.json"
                    if cells_f.exists():
                        cells = json.loads(cells_f.read_text(errors="replace"))
                        row_ids = set()
                        for k, v in cells.items():
                            parts = k.rsplit("_", 2)
                            if len(parts) == 3 and parts[1].isdigit() and str(v.get("value", "")).strip():
                                r_idx = int(parts[1])
                                if r_idx >= 2:
                                    row_ids.add(r_idx)
                        new_rows = len(row_ids)
                except Exception:
                    pass
                sheet_passed = ("insufficient records" not in fb) and ("google sheets" not in fb) and ("sheet" not in fb) and new_rows > 0
                if sheet_passed:
                    p_sheet = 0.50
                elif new_rows > 0:
                    p_sheet = min(0.35, 0.15 + 0.10 * new_rows)
                else:
                    p_sheet = 0.0

                # Email partial credit: 0.0 if no sent emails
                sent_cnt = 0
                try:
                    em_db = self._em_server.db
                    if hasattr(em_db, "get_emails"):
                        sent_cnt = len(em_db.get_emails(folder="Sent") or [])
                except Exception:
                    pass
                email_passed = ("no stock alert emails" not in fb) and ("email" not in fb) and sent_cnt > 0
                if email_passed:
                    p_email = 0.50
                elif sent_cnt > 0:
                    p_email = min(0.35, 0.15 + 0.10 * sent_cnt)
                else:
                    p_email = 0.0
                prog = min(0.95, p_sheet + p_email)
            return {
                "cmu_score": score,
                "strict_pass": 1.0 if score >= 0.999 else 0.0,
                "progress_score": round(float(prog), 4),
                "feedback": res.get("feedback", ""),
            }
        elif self.task_name == "ab_testing":
            try:
                res = ab_eval.run_single_instance_eval(str(self.workspace), self.example, lm=None)
            except Exception as e:
                res = {"score": 0.0, "feedback": f"Malformed output during eval: {type(e).__name__}: {e}"}
            score = float(res.get("score", 0.0))
            prog = score
            if prog < 1.0:
                rec = self.workspace / "record.csv"
                p_csv = 0.0
                if rec.exists():
                    filled_scen = 0
                    has_overall_filled = False
                    for line in rec.read_text(errors="replace").strip().splitlines()[1:]:
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 3 and parts[1] and parts[2]:
                            try:
                                float(parts[1].rstrip("%"))
                                float(parts[2].rstrip("%"))
                                if "overall" in parts[0].lower():
                                    has_overall_filled = True
                                elif parts[0].lower() != "scenario_name":
                                    filled_scen += 1
                            except ValueError:
                                pass
                    if filled_scen > 0 or has_overall_filled:
                        p_csv = min(0.45, 0.10 * filled_scen) + (0.15 if has_overall_filled else 0.0)
                db = self._gcp_server.db
                p_act = 0.30 if (db.get_storage_bucket("promo-assets-for-b") is not None) else 0.0
                if p_act == 0.0:
                    try:
                        logs = db.read_logs(log_name="abtesting_logging") if hasattr(db, "read_logs") else []
                        if logs:
                            p_act = 0.30
                    except Exception:
                        pass
                prog = min(0.95, p_csv + p_act)
            return {
                "cmu_score": score,
                "strict_pass": 1.0 if score >= 0.999 else 0.0,
                "progress_score": round(float(prog), 4),
                "feedback": res.get("feedback", ""),
            }
        elif self.task_name == "expense":
            try:
                res = expense_eval.run_single_instance_eval(str(self.workspace), self.example, lm=None)
            except Exception as e:
                res = {"score": 0.0, "feedback": f"Malformed output during eval: {type(e).__name__}: {e}"}
            score = float(res.get("score", 0.0))
            prog = score
            if prog < 0.2:
                # small partial credit for creating each of the 3 expected files
                created = sum(1 for fn in ["expenses_corrected.xlsx", "expense_analysis.csv", "flagged_payments.xlsx"] if (self.workspace / fn).exists())
                prog = max(prog, 0.08 * created)
            return {
                "cmu_score": score,
                "strict_pass": 1.0 if score >= 0.999 else 0.0,
                "progress_score": round(float(min(1.0, prog)), 4),
                "feedback": res.get("feedback", ""),
            }
        raise ValueError(self.task_name)
