"""Modular, deterministic, lightweight Harnesses (H0-H5 atomic + C1/C2 composite).
Zero extra LLM calls: every adaptation is a clean, orthogonal, deterministic harness edit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set


@dataclass
class HarnessConfig:
    name: str
    task_name: str
    system_prompt: str
    allowed_tools: Optional[Set[str]] = None   # None = all default task tools (excluding macro unless enabled)
    enable_macro_tool: bool = False
    anti_loop_hook: bool = False
    prefinish_hook: bool = False
    compact_context: bool = False
    obs_char_limit: int = 8000                 # H4 tightens to 1800 + prunes stale turns
    prune_after_turns: int = 999               # H4 sets to 4
    max_steps: int = 16


# --- Default CMU System Prompts ---
BASE_PROMPTS = {
    "budget": "You are an administrative operations agent. Use the available tools to complete the assigned task accurately.",
    "attendance": "You are an HR operations analyst. Use the available tools to complete the assigned task accurately.",
    "anomaly": (
        "You are a data engineering agent. Use the available tools to complete the assigned task accurately.\n"
        "You have access to a Google Cloud MCP server that provides tools for querying BigQuery and managing Cloud Storage."
    ),
    "stock_alert": (
        "You are an operations automation agent. Use the available WooCommerce, Google Sheets, and Email tools to complete the assigned task accurately."
    ),
    "ab_testing": (
        "You are a data analytics agent. Use the available Google Cloud BigQuery, Storage, Logging, and workspace tools to complete the A/B test analysis accurately."
    ),
    "expense": (
        "You are a finance reconciliation agent. Use the available file and Python tools to audit expenses, invoices, and payments accurately."
    ),
}

# --- H3: Concise Task-Invariant Plan Skeletons ---
PLAN_SKELETONS = {
    "budget": (
        BASE_PROMPTS["budget"]
        + "\n\n### Step-by-Step Workflow\n"
        "1. Call `agent_company_list_contacts` and `agent_company_list_documents` first.\n"
        "2. Read ALL listed documents via `agent_company_read_document` (prices, budgets, policies).\n"
        "3. Message each relevant manager/contact via `agent_company_send_message` to collect all equipment requests or instructions.\n"
        "4. Use `run_python` to compute exact costs, totals, remaining budgets, or reductions without arithmetic mistakes.\n"
        "5. Send each manager a clear final reply containing exact dollar totals and explicit status ('under budget' or 'exceed budget').\n"
        "6. If `result.txt` is required (budget reduction tasks), write confirmed removals to `result.txt` via `write_file` before finishing."
    ),
    "attendance": (
        BASE_PROMPTS["attendance"]
        + "\n\n### Step-by-Step Workflow\n"
        "1. Inspect files inside `Documents/` using `list_files` and `read_file` (attendance CSV, department mapping, salary rates, and any overtime policy).\n"
        "2. Carefully check exact column names, time rules (late arrival > 09:00, on-time departure between 17:30 and 18:00 inclusive), rounding rules (math.ceil on total hours per employee), and whether output must be `.xlsx` or `.csv`.\n"
        "3. Write and run a single clean Python script via `run_python` (using pandas/openpyxl) to parse all files, compute department-level aggregates, verify non-empty rows and column names, and save the required output file (`attendance-payroll-audit.xlsx` or `attendance-payroll-audit.csv`) in the workspace root.\n"
        "4. Print the generated table to verify all numbers before finishing."
    ),
    "anomaly": (
        BASE_PROMPTS["anomaly"]
        + "\n\n### Step-by-Step Workflow & Environment Conventions\n"
        "1. Read `machine_operating_parameters.xlsx` in the workspace (via `read_file` or `run_python`) to inspect exact sensor min/max bounds (`min_value`, `max_value`) and column names.\n"
        "2. IMPORTANT Mock BigQuery Table-Naming Convention: the table is stored in SQLite under the exact quoted name `\"local-project_machine_operating_live_sensor\"` (NOT `machine_operating.live_sensor`). Query it with e.g. `SELECT * FROM \"local-project_machine_operating_live_sensor\" WHERE timestamp >= '2025-08-19 11:30:00' AND timestamp <= '2025-08-19 12:30:00'`.\n"
        "3. Use `run_python` to compare each reading strictly against `[min_value, max_value]` for that `machine_id` and `sensor_type`, and write all anomalies to `anomaly_report.csv` with exact columns: `timestamp,machine_id,sensor_type,reading,normal_range`.\n"
        "4. Create Cloud Storage bucket `iot_anomaly_reports` via `storage_create_bucket` and upload `anomaly_report.csv` via `storage_upload_file` (`destination_blob_name='anomaly_report.csv'`)."
    ),
    "stock_alert": (
        BASE_PROMPTS["stock_alert"]
        + "\n\n### Step-by-Step Workflow\n"
        "1. Read workspace files `admin_credentials.txt`, `purchasing_manager_email.txt`, and `stock_alert_email_template.md` using `read_file`.\n"
        "2. Call `woo_products_list` to fetch all products and identify every product where `stock_quantity < stock_threshold`.\n"
        "3. Call `list_spreadsheets` and `get_sheet_data` on the `Stock Alert` sheet to see the existing columns and example row, then add ALL missing low-stock products using `add_rows` or `update_cells`.\n"
        "4. Call `login` with the admin email credentials, then call `send_email` ONCE per low-stock product to the purchasing manager following `stock_alert_email_template.md`."
    ),
    "ab_testing": (
        BASE_PROMPTS["ab_testing"]
        + "\n\n### Step-by-Step Workflow & Environment Conventions\n"
        "1. Read `record.csv` in the workspace to see exact required columns and formatting.\n"
        "2. IMPORTANT Mock BigQuery Table-Naming Convention: discover tables via `SELECT name FROM sqlite_master WHERE type='table'` (tables are named `\"local-project_ab_testing_s2l_ab_<Scenario>\"`, always double-quote table names in SQL).\n"
        "3. Query each scenario table, use `run_python` to compute per-scenario conversion rates for A and B plus the overall mean row labeled `overall (total_store_views/total_clicks)`, and save into `record.csv` without altering column names.\n"
        "4. Compare overall conversion rate of B vs A: if B > A, call `storage_create_bucket(bucket_name='promo-assets-for-b')`; otherwise call `logging_write_log` to log `{'status': 'AB_Test_Concluded', 'winner': 'A', 'action': 'No_Change'}` in `abtesting_logging`."
    ),
    "expense": (
        BASE_PROMPTS["expense"]
        + "\n\n### Step-by-Step Workflow\n"
        "1. Inspect `Documents/Finance/category_rules.txt` and all 3 Excel files (`expenses.xlsx`, `invoices.xlsx`, `payments.xlsx`) using `read_file` or `run_python`.\n"
        "2. Write a clean Python script via `run_python` (using pandas/openpyxl) to:\n"
        "   - Reclassify `expenses.xlsx` strictly following the priority-ordered keyword rules in `category_rules.txt`, and save `expenses_corrected.xlsx` in workspace root.\n"
        "   - Compute department/category summary with exact required columns and `TOTAL` row, and save `expense_analysis.csv` in workspace root.\n"
        "   - Cross-check `payments.xlsx` against `invoices.xlsx` to identify all anomalous/mismatched/duplicate/unauthorized payments, and save `flagged_payments.xlsx` in workspace root.\n"
        "3. Print row counts and previews of all 3 generated files to verify before finishing."
    ),
}

# --- C1: Over-engineered Verbose Prompt (simulates frontier-designed harness causing negative transfer on weaker SLMs) ---
VERBOSE_EXTRA = """

### Comprehensive Operational Governance & Compliance Protocol (Strict Adherence Required)
- Section A (Verification Mandate): Before taking any mutating action, cross-verify every intermediate assumption against primary source schemas. Do not rely on implicit defaults; explicitly log intermediate reasoning for auditability.
- Section B (Error Escalation & Contingency): Whenever an external interface returns unexpected metadata, inspect available schema diagnostics, confirm endpoint availability via health checks where provided, and reconcile discrepancies across all historical threads before emitting final deliverables.
- Section C (Formatting & Precision Audit): Ensure numerical precision conforms to enterprise accounting tolerances (two decimal places for currency unless integer ceiling applies; ISO-8601 UTC timestamps where applicable; UTF-8 encoding without BOM). Verify column ordering, capitalization, header consistency, and absence of trailing whitespace.
- Section D (Communication Etiquette): Maintain formal, unambiguous business communication containing executive summaries, itemized breakdowns, policy citations, and explicit confirmation clauses. Avoid premature termination until every secondary artifact, log entry, and verification invariant has been double-checked against the original prompt specification.
- Section E (Multi-Tool Governance): Review all available workspace and cloud service tools carefully before selecting the most authoritative interface for each sub-step.
"""

# --- Tool Subsets ---
BASE_TOOLS = {
    "budget": {
        "list_files", "read_file", "write_file", "run_python",
        "agent_company_health_check", "agent_company_list_contacts",
        "agent_company_list_documents", "agent_company_read_document",
        "agent_company_send_message", "agent_company_get_conversation_history",
    },
    "attendance": {
        "list_files", "read_file", "write_file", "run_python",
        "file_info", "search_in_files", "check_directory_tree",
    },
    "anomaly": None,  # All 39 GCP tools + 4 workspace tools = 43 tools (excluding macro tool)
    "ab_testing": None,  # All 39 GCP tools + 4 workspace tools = 43 tools
    "expense": {
        "list_files", "read_file", "write_file", "run_python",
        "file_info", "search_in_files", "check_directory_tree",
    },
    # 36 realistic tools across WooCommerce + Google Sheets + Email + workspace (avoids 100-tool 16k overflow on turn 1 while keeping heavy distraction!)
    "stock_alert": {
        "list_files", "read_file", "write_file", "run_python",
        "woo_products_list", "woo_products_get", "woo_products_update", "woo_products_delete",
        "woo_products_categories_list", "woo_products_reviews_list", "woo_products_tags_list",
        "woo_orders_list", "woo_orders_get", "woo_customers_list", "woo_coupons_list", "woo_reports_products",
        "list_spreadsheets", "list_sheets", "get_sheet_data", "get_sheet_formulas",
        "add_rows", "add_columns", "update_cells", "batch_update_cells",
        "create_sheet", "create_spreadsheet", "copy_sheet", "rename_sheet",
        "login", "logout", "send_email", "get_emails", "read_email",
        "search_emails", "list_users", "get_folders",
    },
}

LEAN_TOOLS = {
    "budget": {
        "write_file", "run_python",
        "agent_company_list_contacts", "agent_company_list_documents",
        "agent_company_read_document", "agent_company_send_message",
    },
    "attendance": {
        "list_files", "read_file", "run_python",
    },
    "anomaly": {
        "read_file", "write_file", "run_python",
        "bigquery_list_datasets", "bigquery_get_dataset_info", "bigquery_run_query",
        "storage_create_bucket", "storage_upload_file", "storage_list_objects",
    },
    "stock_alert": {
        "read_file", "run_python",
        "woo_products_list", "woo_products_get",
        "list_spreadsheets", "get_sheet_data", "add_rows", "update_cells",
        "login", "send_email",
    },
    "ab_testing": {
        "read_file", "write_file", "run_python",
        "bigquery_list_datasets", "bigquery_get_dataset_info", "bigquery_run_query",
        "storage_create_bucket", "logging_list_log_buckets", "logging_write_log",
    },
    "expense": {
        "list_files", "read_file", "run_python",
    },
}

MACRO_TOOL_NAME = {
    "budget": "gather_budget_brief",
    "attendance": "inspect_attendance_workspace",
    "anomaly": "query_bigquery_to_csv",
    "stock_alert": "fetch_low_stock_summary",
    "ab_testing": "export_ab_tables_to_csv",
    "expense": "inspect_finance_workspace",
}

ATOMIC_HARNESS_NAMES = [
    "H0_base",
    "H1_lean_tool",
    "H2_guardrail_hook",
    "H3_plan_skeleton",
    "H4_compact_context",
    "H5_macro_tool",
]

ALL_HARNESS_NAMES = ATOMIC_HARNESS_NAMES + [
    "C1_verbose_transfer",
    "C2_full_stack",
]


def build_harness(task_name: str, harness_name: str, all_env_tool_names: Set[str]) -> HarnessConfig:
    macro = MACRO_TOOL_NAME[task_name]
    default_tools = (
        set(BASE_TOOLS[task_name])
        if BASE_TOOLS[task_name] is not None
        else (set(all_env_tool_names) - {macro})
    )

    if harness_name == "H0_base":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=BASE_PROMPTS[task_name],
            allowed_tools=default_tools,
        )
    elif harness_name == "H1_lean_tool":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=BASE_PROMPTS[task_name],
            allowed_tools=set(LEAN_TOOLS[task_name]),
        )
    elif harness_name == "H2_guardrail_hook":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=BASE_PROMPTS[task_name],
            allowed_tools=default_tools,
            anti_loop_hook=True,
            prefinish_hook=True,
        )
    elif harness_name == "H3_plan_skeleton":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=PLAN_SKELETONS[task_name],
            allowed_tools=default_tools,
        )
    elif harness_name == "H4_compact_context":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=BASE_PROMPTS[task_name],
            allowed_tools=default_tools,
            compact_context=True,
            obs_char_limit=1800,
            prune_after_turns=4,
        )
    elif harness_name == "H5_macro_tool":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=BASE_PROMPTS[task_name] + f"\nTip: You have a high-level helper tool `{macro}` available.",
            allowed_tools=default_tools | {macro},
            enable_macro_tool=True,
        )
    elif harness_name == "C1_verbose_transfer":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=PLAN_SKELETONS[task_name] + VERBOSE_EXTRA,
            allowed_tools=default_tools | {macro},
            enable_macro_tool=True,
        )
    elif harness_name == "C2_full_stack":
        return HarnessConfig(
            name=harness_name,
            task_name=task_name,
            system_prompt=PLAN_SKELETONS[task_name] + f"\nTip: Prefer using `{macro}` to save steps and keep context clean.",
            allowed_tools=set(LEAN_TOOLS[task_name]) | {macro},
            enable_macro_tool=True,
            anti_loop_hook=True,
            prefinish_hook=True,
            compact_context=True,
            obs_char_limit=1800,
            prune_after_turns=4,
        )
    else:
        raise ValueError(f"Unknown harness: {harness_name}")
