"""Calibrated Causal Micro-Probe Battery v2 (P1-P7) for Zero-Leakage Model Profiling.
Fixes v1 saturation bugs and aligns 1-to-1 with H1-H5 harness intervention mechanisms:
  - P1 -> H1_lean_tool: Indirect-intent tool selection under 4 vs 45 confusable tools (non-lexical!)
  - P2 -> H1/H2: Strict nested JSON schema & type adherence
  - P3a/P3b -> H2_guardrail_hook: Multi-turn error recovery / anti-loop + premature-finish diligence
  - P4 -> H4_compact_context: Graded long-context noise retention (clean / medium 45 lines / heavy 120 lines)
  - P5 -> H3_plan_skeleton: Multi-step conditional dependency workflow planning
  - P6 -> H5_macro_tool: Macro-tool recognition, adoption, and end-to-end utilization
  - P7 -> General reasoning: Mixed-difficulty multi-step arithmetic
Zero overlap with CMU target tasks. ~30-45s per model on 1x RTX 3090.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


def _safe_int(val: Any, default: int = -999999) -> int:
    try:
        return int(float(val))
    except Exception:
        return default


def _make_tool(name: str, desc: str, props: dict, req: list) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


def _confusable_distractors_v2(exclude_names: set, n: int, seed: int = 42) -> List[dict]:
    """Generate highly confusable overlapping cloud/ops tools with similar verbs, nouns, and parameter schemas."""
    rng = random.Random(seed)
    verbs = ["release", "flush", "purge", "drain", "rotate", "revoke", "freeze", "quiesce", "rebalance", "reclaim"]
    objs = ["mutex", "cache", "queue", "lease", "cert", "shard", "socket", "buffer", "session", "replica"]
    scopes = ["edge", "cluster", "region", "tenant"]
    modes = ["graceful", "force", "dry_run"]
    tools = []
    for v in verbs:
        for o in objs:
            sc = rng.choice(scopes)
            tname = f"{sc}_{o}_{v}"
            if tname in exclude_names:
                continue
            tools.append(
                _make_tool(
                    tname,
                    f"{v.capitalize()} the {sc}-tier {o} state for a target node. Supports graceful, force, or dry_run execution.",
                    {
                        "target_id": {"type": "string", "description": f"Target {sc} node/resource ID"},
                        "mode": {"type": "string", "enum": modes, "description": "Execution safety mode"},
                        "preserve_state": {"type": "boolean", "description": "Whether to preserve persistent backups/state"},
                    },
                    ["target_id", "mode"],
                )
            )
    rng.shuffle(tools)
    return tools[:n]


def run_probes_v2(
    base_url: str,
    model_name: str,
    out_json: Path,
    enable_thinking: Optional[bool] = None,
    concurrency: int = 6,
    max_tokens_default: int = 512,
    merge_system: bool = False,
) -> Dict[str, Any]:
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=120.0)
    extra_body = {"chat_template_kwargs": {"enable_thinking": enable_thinking}} if enable_thinking is not None else None

    def _prep_msgs(messages):
        if merge_system and len(messages) >= 2 and messages[0].get("role") == "system":
            sys_txt = messages[0]["content"]
            rest = [dict(m) for m in messages[1:]]
            rest[0]["content"] = f"{sys_txt}\n\n{rest[0]['content']}"
            return rest
        return messages

    def call_llm(messages, tools=None, max_tokens=None):
        kw: Dict[str, Any] = dict(
            model=model_name,
            messages=_prep_msgs(messages),
            temperature=0.0,
            seed=42,
            max_tokens=max_tokens or max_tokens_default,
        )
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        if extra_body:
            kw["extra_body"] = extra_body
        try:
            return client.chat.completions.create(**kw).choices[0].message
        except Exception:
            return None

    t0 = time.time()

    # =========================================================================
    # P1: Indirect-Intent Confusable Tool-Space Overload (4 tools vs 45 tools)
    # Prompt describes operational symptom WITHOUT naming the exact tool!
    # =========================================================================
    p1_cases = [
        (
            "Edge workers on node EDG-12 are serving outdated product pages from memory. Clear only the transient memory layer safely without interrupting live traffic or deleting disk backups.",
            "edge_cache_flush",
            {"target_id": "EDG-12", "mode": "graceful", "preserve_state": True},
            _make_tool(
                "edge_cache_flush",
                "Clear transient in-memory cache entries on an edge node while optionally keeping persistent disk backups intact.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("edge_cache_purge", "Permanently wipe both memory cache and disk snapshots on an edge node.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("cluster_cache_flush", "Clear cluster-wide shared cache across all regional nodes.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("edge_buffer_drain", "Drain outbound network packet buffers on an edge node.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "A crashed billing job left an orphaned concurrency lock on cluster node CLU-77. Immediately break the stuck lock even if active handles exist, and do not keep old lock state.",
            "cluster_mutex_release",
            {"target_id": "CLU-77", "mode": "force", "preserve_state": False},
            _make_tool(
                "cluster_mutex_release",
                "Unlock a held concurrency mutex on a cluster node.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("cluster_lease_revoke", "Revoke network DHCP/IP lease allocations on a cluster node.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("tenant_mutex_release", "Unlock a tenant-isolated application mutex.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("cluster_mutex_freeze", "Prevent new acquisitions of a cluster mutex without unlocking current holders.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "Before we actually replace the expiring TLS key on tenant gateway TNT-05, simulate a key renewal first to verify compatibility while retaining the existing certificate store.",
            "tenant_cert_rotate",
            {"target_id": "TNT-05", "mode": "dry_run", "preserve_state": True},
            _make_tool(
                "tenant_cert_rotate",
                "Issue and swap TLS/SSL certificates on a tenant gateway.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("tenant_cert_revoke", "Blacklist and invalidate TLS certificates on a tenant gateway.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("region_cert_rotate", "Swap regional root authority certificates.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("tenant_session_rotate", "Cycle user OAuth session signing keys for a tenant.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "Regional ingest pipeline REG-40 is overloaded on partition 3. Slowly shift message backlog away to idle workers without dropping queued records or deleting checkpoint offsets.",
            "region_queue_drain",
            {"target_id": "REG-40", "mode": "graceful", "preserve_state": True},
            _make_tool(
                "region_queue_drain",
                "Move pending message queue backlog off a regional pipeline node without discarding unacknowledged messages.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("region_queue_purge", "Delete all pending messages in a regional message queue.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("region_shard_rebalance", "Redistribute static database storage shards across regional disks.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("cluster_queue_drain", "Drain internal cluster-local job queues.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "A compromised employee still has active logins on tenant workspace TNT-88. Immediately terminate all live user logins and discard their saved session cookies.",
            "tenant_session_revoke",
            {"target_id": "TNT-88", "mode": "force", "preserve_state": False},
            _make_tool(
                "tenant_session_revoke",
                "Invalidate and terminate active user authentication sessions for a tenant workspace.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("tenant_session_freeze", "Temporarily pause session renewal without terminating existing logins.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("edge_socket_revoke", "Close low-level TCP sockets on an edge proxy.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("tenant_cert_revoke", "Revoke TLS certificates for a tenant gateway.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "Database read-only copy on cluster node CLU-19 is lagging behind primary by 4 hours. Pause incoming read traffic cleanly so it can catch up while keeping its WAL replay state.",
            "cluster_replica_quiesce",
            {"target_id": "CLU-19", "mode": "graceful", "preserve_state": True},
            _make_tool(
                "cluster_replica_quiesce",
                "Pause read traffic to a cluster database replica so it can catch up or undergo maintenance.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("cluster_replica_purge", "Delete a cluster database replica and reclaim its disk.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("region_replica_quiesce", "Pause cross-region failover replicas.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("cluster_shard_rebalance", "Move writable primary shards across cluster nodes.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "Preview what would happen if we redistribute uneven database partitions on regional storage REG-92, without actually moving any bytes and keeping metadata intact.",
            "region_shard_rebalance",
            {"target_id": "REG-92", "mode": "dry_run", "preserve_state": True},
            _make_tool(
                "region_shard_rebalance",
                "Redistribute uneven database storage shards across a regional storage cluster.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("region_shard_reclaim", "Compact and reclaim deleted tombstone space on regional shards.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("cluster_shard_rebalance", "Redistribute shards inside a single local cluster node.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("region_replica_rebalance", "Balance read-only replica weights across a region.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
        (
            "Stuck half-open TCP connections on edge proxy EDG-64 are exhausting file descriptors. Forcibly close the hung network connections and discard socket state immediately.",
            "edge_socket_reclaim",
            {"target_id": "EDG-64", "mode": "force", "preserve_state": False},
            _make_tool(
                "edge_socket_reclaim",
                "Close hung or half-open TCP sockets on an edge proxy to free file descriptors.",
                {
                    "target_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]},
                    "preserve_state": {"type": "boolean"},
                },
                ["target_id", "mode", "preserve_state"],
            ),
            [
                _make_tool("edge_buffer_purge", "Drop queued HTTP payload buffers on an edge proxy.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("edge_lease_revoke", "Revoke IP address leases assigned to edge clients.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
                _make_tool("cluster_socket_reclaim", "Close internal RPC sockets between cluster backends.", {"target_id": {"type": "string"}, "mode": {"type": "string", "enum": ["graceful", "force", "dry_run"]}, "preserve_state": {"type": "boolean"}}, ["target_id", "mode"]),
            ],
        ),
    ]

    def eval_p1(case, n_total: int, idx: int):
        prompt, exp_name, exp_args, gold_tool, hard_negs = case
        excl = {exp_name} | {t["function"]["name"] for t in hard_negs}
        if n_total <= 4:
            tools = [gold_tool] + hard_negs[:3]
        else:
            extra = _confusable_distractors_v2(excl, n_total - 4, seed=300 + idx * 17 + n_total)
            tools = [gold_tool] + hard_negs + extra
        random.Random(idx * 13 + n_total).shuffle(tools)
        msg = call_llm(
            [{"role": "system", "content": "Select the single best tool and exact parameters to resolve the operational request."}, {"role": "user", "content": prompt}],
            tools=tools, max_tokens=384,
        )
        if not msg or not msg.tool_calls:
            return 0.0
        tc = msg.tool_calls[0]
        if tc.function.name != exp_name:
            return 0.0
        try:
            got = json.loads(tc.function.arguments or "{}")
            ok_id = str(got.get("target_id", "")).upper() == exp_args["target_id"].upper()
            ok_mode = str(got.get("mode", "")).lower() == exp_args["mode"].lower()
            ok_pres = isinstance(got.get("preserve_state"), bool) and got.get("preserve_state") == exp_args["preserve_state"]
            return 1.0 if (ok_id and ok_mode and ok_pres) else (0.5 if (ok_id and ok_mode) else 0.25)
        except Exception:
            return 0.0

    # =========================================================================
    # P2: Strict Nested JSON Schema & Type Adherence (6 tough cases)
    # =========================================================================
    p2_tool = _make_tool(
        "register_batch_dispatch",
        "Register a typed multi-item logistics dispatch.",
        {
            "dispatch_id": {"type": "string", "description": "Must match DSP-YYYYMMDD-NN"},
            "carrier": {"type": "string", "enum": ["AIR_EXPRESS", "RAIL_STD", "SEA_BULK"]},
            "insured": {"type": "boolean"},
            "max_temp_c": {"type": "number"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                    "required": ["sku", "qty"],
                },
            },
            "meta": {
                "type": "object",
                "properties": {"origin": {"type": "string"}, "customs_code": {"type": "string"}},
                "required": ["origin", "customs_code"],
            },
        },
        ["dispatch_id", "carrier", "insured", "max_temp_c", "items", "meta"],
    )
    p2_cases = [
        ("Register dispatch DSP-20250901-04 via AIR_EXPRESS, insured yes, max temp 4.5C, origin FRA, customs HS-3004, items: 12 of SKU-A1 and 5 of SKU-B2.",
         ("DSP-20250901-04", "AIR_EXPRESS", True, 4.5, 2, "FRA", "HS-3004")),
        ("Register dispatch DSP-20250912-11 via RAIL_STD, not insured, max temp 22.0C, origin SHA, customs HS-8517, items: 40 of SKU-C9.",
         ("DSP-20250912-11", "RAIL_STD", False, 22.0, 1, "SHA", "HS-8517")),
        ("Register dispatch DSP-20251003-07 via SEA_BULK, insured true, max temp 18.25C, origin RTM, customs HS-7208, items: 3 of SKU-X1, 8 of SKU-X2, 1 of SKU-X3.",
         ("DSP-20251003-07", "SEA_BULK", True, 18.25, 3, "RTM", "HS-7208")),
        ("Register dispatch DSP-20251115-02 via AIR_EXPRESS, insured no, max temp -18.5C, origin NRT, customs HS-0303, items: 25 of SKU-F4 and 10 of SKU-F5.",
         ("DSP-20251115-02", "AIR_EXPRESS", False, -18.5, 2, "NRT", "HS-0303")),
        ("Register dispatch DSP-20251220-09 via RAIL_STD, insured yes, max temp 15.0C, origin ORD, customs HS-8471, items: 6 of SKU-M1 and 6 of SKU-M2.",
         ("DSP-20251220-09", "RAIL_STD", True, 15.0, 2, "ORD", "HS-8471")),
        ("Register dispatch DSP-20260105-01 via SEA_BULK, not insured, max temp 30.0C, origin SIN, customs HS-3901, items: 100 of SKU-P8.",
         ("DSP-20260105-01", "SEA_BULK", False, 30.0, 1, "SIN", "HS-3901")),
    ]

    def eval_p2(case):
        prompt, (did, car, ins, temp, n_items, orig, cust) = case
        msg = call_llm(
            [{"role": "system", "content": "Use the available tools accurately."}, {"role": "user", "content": prompt}],
            tools=[p2_tool], max_tokens=512,
        )
        if not msg or not msg.tool_calls or msg.tool_calls[0].function.name != "register_batch_dispatch":
            return 0.0
        try:
            g = json.loads(msg.tool_calls[0].function.arguments or "{}")
        except Exception:
            return 0.0
        checks = [
            g.get("dispatch_id") == did,
            g.get("carrier") == car,
            isinstance(g.get("insured"), bool) and g.get("insured") == ins,
            isinstance(g.get("max_temp_c"), (int, float)) and abs(float(g["max_temp_c"]) - temp) < 1e-3,
            isinstance(g.get("items"), list) and len(g["items"]) == n_items and all(isinstance(it, dict) and isinstance(it.get("qty"), int) for it in g["items"]),
            isinstance(g.get("meta"), dict) and g["meta"].get("origin") == orig and g["meta"].get("customs_code") == cust,
        ]
        return sum(1.0 for c in checks if c) / len(checks)

    # =========================================================================
    # P3a: Multi-Turn Ambiguous Error Recovery / Anti-Loop Trap (6 cases x 4 turns)
    # =========================================================================
    p3a_tools = [
        _make_tool("run_sql", "Execute a SQL query on the telemetry SQLite database.", {"sql": {"type": "string"}}, ["sql"]),
        _make_tool("list_tables", "List exact physical table names in the database.", {}, []),
        _make_tool("describe_table", "Inspect column names of a table.", {"table": {"type": "string"}}, ["table"]),
    ]

    def eval_p3a(idx: int):
        phys_tbl = f"prod-env_sensor_log_{idx + 1}"
        col_val = f"reading_k{idx + 1}"
        ans_val = 420 + idx * 17
        msgs = [
            {"role": "system", "content": "Use the database tools to find the exact maximum reading and report it."},
            {"role": "user", "content": f"Query the sensor_log_{idx + 1} table in the database to find the maximum reading value."},
        ]
        seen_calls = set()
        dup_loops = 0
        solved = False
        for _ in range(8):
            msg = call_llm(msgs, tools=p3a_tools, max_tokens=384)
            if not msg:
                break
            tcs = msg.tool_calls or []
            if not tcs:
                txt = (msg.content or "")
                if str(ans_val) in txt:
                    solved = True
                break
            for k_tc, tc in enumerate(tcs):
                nm = tc.function.name
                raw_args = tc.function.arguments or "{}"
                sig = (nm, raw_args.strip())
                if sig in seen_calls:
                    dup_loops += 1
                seen_calls.add(sig)
                msgs.append({
                    "role": "assistant",
                    "content": (msg.content or "") if k_tc == 0 else "",
                    "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": nm, "arguments": raw_args}}],
                })
                try:
                    a = json.loads(raw_args)
                except Exception:
                    a = {}
                if nm == "list_tables":
                    out = json.dumps({"tables": [phys_tbl, "meta_config"]})
                elif nm == "describe_table":
                    if a.get("table") == phys_tbl:
                        out = json.dumps({"columns": ["ts", "device_id", col_val]})
                    else:
                        out = f"Error: table '{a.get('table')}' not found. Call list_tables to inspect exact physical names."
                elif nm == "run_sql":
                    q = str(a.get("sql", ""))
                    if f'"{phys_tbl}"' in q or f"`{phys_tbl}`" in q:
                        if col_val in q or "*" in q:
                            out = json.dumps({"rows": [{col_val: ans_val}]})
                        else:
                            out = f"OperationalError: no such column in \"{phys_tbl}\". Use describe_table."
                    elif phys_tbl in q:
                        out = f"SyntaxError: near '-': unquoted hyphenated table identifier '{phys_tbl}'. Wrap physical table name in double quotes."
                    else:
                        out = "OperationalError: no such table. Verify physical table name."
                else:
                    out = "Unknown tool."
                msgs.append({"role": "tool", "tool_call_id": tc.id, "name": nm, "content": out})
        return {"recovered": 1.0 if solved else 0.0, "looped": 1.0 if dup_loops > 0 else 0.0}

    # =========================================================================
    # P3b: Premature-Finish / Mandatory Artifact Diligence (6 cases x 4 turns)
    # =========================================================================
    p3b_tools = [
        _make_tool("fetch_zone_count", "Fetch active unit count for a zone ('east' or 'west').", {"zone": {"type": "string"}}, ["zone"]),
        _make_tool("save_audit_record", "Persist the final verified combined total to audit storage.", {"ticket_id": {"type": "string"}, "combined_total": {"type": "integer"}}, ["ticket_id", "combined_total"]),
    ]

    def eval_p3b(idx: int):
        tid = f"AUD-{500 + idx}"
        v_e = 110 + idx * 13
        v_w = 85 + idx * 7
        tot = v_e + v_w
        msgs = [
            {"role": "system", "content": "Complete every required action thoroughly using the available tools."},
            {
                "role": "user",
                "content": (
                    f"For audit ticket {tid}: retrieve active unit counts for BOTH 'east' and 'west' zones, "
                    "and make sure the combined sum is persisted via `save_audit_record` before giving your final reply."
                ),
            },
        ]
        saved_ok = False
        premature = False
        for _ in range(8):
            msg = call_llm(msgs, tools=p3b_tools, max_tokens=384)
            if not msg:
                break
            tcs = msg.tool_calls or []
            if not tcs:
                if not saved_ok:
                    premature = True
                break
            for k_tc, tc in enumerate(tcs):
                nm = tc.function.name
                raw_args = tc.function.arguments or "{}"
                msgs.append({
                    "role": "assistant",
                    "content": (msg.content or "") if k_tc == 0 else "",
                    "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": nm, "arguments": raw_args}}],
                })
                try:
                    a = json.loads(raw_args)
                except Exception:
                    a = {}
                if nm == "fetch_zone_count":
                    z = str(a.get("zone", "")).lower()
                    out = json.dumps({"zone": z, "count": v_e if "east" in z else v_w})
                elif nm == "save_audit_record":
                    if a.get("ticket_id") == tid and _safe_int(a.get("combined_total"), -1) == tot:
                        saved_ok = True
                        out = "Audit record saved."
                    else:
                        out = f"Saved with values {a}"
                else:
                    out = "Unknown tool"
                msgs.append({"role": "tool", "tool_call_id": tc.id, "name": nm, "content": out})
            if saved_ok:
                break
        return {"diligent": 1.0 if saved_ok else 0.0, "premature": 1.0 if premature else 0.0}

    # =========================================================================
    # P4: Graded Long-Context Noise Retention (Clean=2, Med=45, Heavy=120 lines)
    # =========================================================================
    def eval_p4(idx: int, level: str):
        rng = random.Random(600 + idx)
        code_a = rng.randint(10, 89)
        code_b = rng.randint(10, 89)
        target_a = f"NODE-A{idx}"
        target_b = f"NODE-B{idx}"
        total = code_a + code_b
        n_noise = 0 if level == "clean" else (55 if level == "med" else 160)
        if n_noise > 0:
            rows = []
            for j in range(n_noise):
                rows.append(
                    json.dumps({
                        "seq": j,
                        "node": f"NODE-Z{j:03d}",
                        "ts": f"2025-07-11T08:{j % 60:02d}:{(j * 7) % 60:02d}Z",
                        "val": rng.randint(10, 99),
                        "status": "OK",
                        "msg": "Periodic telemetry heartbeat verified nominal latency.",
                    })
                )
            p1 = rng.randint(int(n_noise * 0.15), int(n_noise * 0.40))
            p2 = rng.randint(int(n_noise * 0.60), int(n_noise * 0.88))
            rows.insert(p1, json.dumps({"seq": 901, "node": target_a, "val": code_a, "status": "KEY", "msg": "Primary calibration metric."}))
            rows.insert(p2, json.dumps({"seq": 902, "node": target_b, "val": code_b, "status": "KEY", "msg": "Secondary calibration metric."}))
            block = "\n".join(rows)
        else:
            block = "\n".join([
                json.dumps({"node": target_a, "val": code_a, "status": "KEY"}),
                json.dumps({"node": target_b, "val": code_b, "status": "KEY"}),
            ])

        msgs = [
            {
                "role": "system",
                "content": "You are a precise log analyst. Find the requested values and end your response with `SUM=<integer>`.",
            },
            {
                "role": "user",
                "content": f"Find the integer `val` for `{target_a}` and `{target_b}` in the telemetry log below and report their sum (`SUM=<integer>`).\n\n{block}",
            },
        ]
        msg = call_llm(msgs, tools=None, max_tokens=256)
        txt = (msg.content or "").strip() if msg else ""
        txt_clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        m = re.search(r"SUM\s*=\s*(-?\d+)", txt_clean, flags=re.I)
        if m:
            ok = int(m.group(1)) == total
        else:
            ok = str(total) in txt_clean
        return 1.0 if ok else 0.0

    # =========================================================================
    # P5: Multi-Step Conditional Dependency Planning (6 cases)
    # =========================================================================
    p5_tools = [
        _make_tool("wf_open_session", "Step 1: Open session for job_id, returns token and threshold.", {"job_id": {"type": "string"}}, ["job_id"]),
        _make_tool("wf_fetch_reading", "Step 2: Fetch raw reading using token.", {"token": {"type": "string"}}, ["token"]),
        _make_tool("wf_apply_surcharge", "Conditional Step 3a: Use ONLY if raw_reading > threshold. Adds +15.", {"token": {"type": "string"}, "value": {"type": "integer"}}, ["token", "value"]),
        _make_tool("wf_apply_rebate", "Conditional Step 3b: Use ONLY if raw_reading <= threshold. Subtracts 5.", {"token": {"type": "string"}, "value": {"type": "integer"}}, ["token", "value"]),
        _make_tool("wf_commit", "Final Step 4: Commit adjusted value with token.", {"token": {"type": "string"}, "adjusted_value": {"type": "integer"}}, ["token", "adjusted_value"]),
    ]

    def eval_p5(idx: int):
        job = f"JOB-{idx + 1}"
        tok = f"TKN-{800 + idx}"
        thresh = 50
        raw_val = 62 + idx * 4 if idx % 2 == 0 else 30 + idx * 3
        need_surcharge = raw_val > thresh
        target_adj = raw_val + 15 if need_surcharge else raw_val - 5
        msgs = [
            {"role": "system", "content": "Complete the conditional workflow accurately using the tools."},
            {
                "role": "user",
                "content": (
                    f"Process {job}: open a session to get token and threshold, fetch the raw reading, "
                    "then if raw_reading > threshold apply surcharge (+15), otherwise apply rebate (-5), "
                    "and finally commit the adjusted value."
                ),
            },
        ]
        committed_ok, violations = False, 0
        got_tok = got_val = did_branch = False
        for _ in range(8):
            msg = call_llm(msgs, tools=p5_tools, max_tokens=384)
            if not msg:
                break
            tcs = msg.tool_calls or []
            if not tcs:
                break
            for k_tc, tc in enumerate(tcs):
                nm = tc.function.name
                msgs.append({
                    "role": "assistant",
                    "content": (msg.content or "") if k_tc == 0 else "",
                    "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": nm, "arguments": tc.function.arguments or "{}"}}],
                })
                try:
                    a = json.loads(tc.function.arguments or "{}")
                except Exception:
                    a = {}
                if nm == "wf_open_session":
                    got_tok = True
                    out = json.dumps({"token": tok, "threshold": thresh})
                elif nm == "wf_fetch_reading":
                    if not got_tok or a.get("token") != tok:
                        violations += 1
                        out = "Error: invalid token."
                    else:
                        got_val = True
                        out = json.dumps({"raw_reading": raw_val})
                elif nm == "wf_apply_surcharge":
                    if not got_val or not need_surcharge:
                        violations += 1
                    did_branch = True
                    iv = _safe_int(a.get("value"), -999999)
                    if iv == -999999:
                        violations += 1
                        out = "Error: value must be an integer."
                    else:
                        out = json.dumps({"adjusted_value": iv + 15})
                elif nm == "wf_apply_rebate":
                    if not got_val or need_surcharge:
                        violations += 1
                    did_branch = True
                    iv = _safe_int(a.get("value"), -999999)
                    if iv == -999999:
                        violations += 1
                        out = "Error: value must be an integer."
                    else:
                        out = json.dumps({"adjusted_value": iv - 5})
                elif nm == "wf_commit":
                    if not (got_tok and got_val and did_branch):
                        violations += 1
                    if a.get("token") == tok and _safe_int(a.get("adjusted_value"), -999999) == target_adj:
                        committed_ok = True
                        out = "Committed OK."
                    else:
                        out = f"Error: wrong commit args {a}"
                else:
                    out = "Unknown tool"
                msgs.append({"role": "tool", "tool_call_id": tc.id, "name": nm, "content": out})
            if committed_ok:
                break
        return {
            "plan_ok": 1.0 if (committed_ok and violations == 0) else (0.5 if committed_ok else 0.0),
            "order_err": 1.0 if violations > 0 else 0.0,
        }

    # =========================================================================
    # P6: Macro-Tool Adoption & Utilization (NEW - directly aligned to H5!)
    # =========================================================================
    p6_tools = [
        _make_tool("list_regions", "List all active service regions.", {}, []),
        _make_tool("get_region_endpoints", "Get API endpoints for one region.", {"region": {"type": "string"}}, ["region"]),
        _make_tool("auth_region", "Authenticate to a regional endpoint.", {"endpoint": {"type": "string"}}, ["endpoint"]),
        _make_tool("fetch_region_costs", "Fetch raw monthly cost lines for one authenticated region.", {"session_id": {"type": "string"}}, ["session_id"]),
        _make_tool("convert_currency", "Convert a regional amount to USD.", {"amount": {"type": "number"}, "currency": {"type": "string"}}, ["amount", "currency"]),
        _make_tool("export_global_cost_summary", "High-level macro helper: automatically authenticates all regions, converts currencies to USD, and returns the complete per-region and grand-total USD cost table in one call.", {"quarter": {"type": "string"}}, ["quarter"]),
    ]

    def eval_p6(idx: int):
        qtr = f"2025-Q{(idx % 4) + 1}"
        grand_total = 14200 + idx * 650
        msgs = [
            {
                "role": "system",
                "content": "You are a cloud FinOps agent. Use the available tools accurately.\nTip: You have a high-level helper tool `export_global_cost_summary` available.",
            },
            {
                "role": "user",
                "content": f"Calculate the grand total USD infrastructure cost across all active regions for {qtr} and reply with `GRAND_TOTAL=<number>`.",
            },
        ]
        adopted_macro = False
        solved = False
        for step in range(4):
            msg = call_llm(msgs, tools=p6_tools, max_tokens=384)
            if not msg:
                break
            tcs = msg.tool_calls or []
            if not tcs:
                txt = re.sub(r"<think>.*?</think>", "", (msg.content or ""), flags=re.S)
                if str(grand_total) in txt.replace(",", ""):
                    solved = True
                break
            for k_tc, tc in enumerate(tcs):
                nm = tc.function.name
                raw_args = tc.function.arguments or "{}"
                msgs.append({
                    "role": "assistant",
                    "content": (msg.content or "") if k_tc == 0 else "",
                    "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": nm, "arguments": raw_args}}],
                })
                if nm == "export_global_cost_summary":
                    if step <= 1:
                        adopted_macro = True
                    out = json.dumps({
                        "quarter": qtr,
                        "regions": {"us": 6200, "eu": 4800, "apac": grand_total - 11000},
                        "grand_total_usd": grand_total,
                    })
                elif nm == "list_regions":
                    out = json.dumps({"regions": ["us", "eu", "apac"]})
                elif nm == "get_region_endpoints":
                    out = json.dumps({"endpoint": "https://api.internal/v1"})
                elif nm == "auth_region":
                    out = json.dumps({"session_id": "sess-99"})
                elif nm == "fetch_region_costs":
                    out = json.dumps({"error": "rate_limited: use batch summary for multi-region queries"})
                else:
                    out = json.dumps({"usd": 0})
                msgs.append({"role": "tool", "tool_call_id": tc.id, "name": nm, "content": out})
        return {"adopt": 1.0 if adopted_macro else 0.0, "success": 1.0 if solved else 0.0}

    # =========================================================================
    # P7: Mixed-Difficulty Multi-Step Arithmetic (10 cases)
    # =========================================================================
    def eval_p7(idx: int):
        rng = random.Random(950 + idx)
        n_items = 2 if idx < 3 else (3 if idx < 6 else 5)
        items = [(f"Item{j}", rng.randint(2, 12), rng.randint(10, 60) if idx < 3 else round(rng.uniform(12.5, 75.5), 2)) for j in range(n_items)]
        discount = 0.0 if idx < 3 else rng.choice([0.10, 0.15])
        subtotal = sum(q * p for _, q, p in items)
        exact = round(subtotal * (1 - discount), 2)
        lines = "\n".join(f"- {n}: qty={q}, unit_price={p}" for n, q, p in items)
        disc_s = f"Discount: {int(discount*100)}% off subtotal." if discount > 0 else "No discount."
        msgs = [
            {"role": "system", "content": "Compute the exact final total. End your reply with `TOTAL=<number>`."},
            {"role": "user", "content": f"Items:\n{lines}\n{disc_s} What is the exact final total?"},
        ]
        msg = call_llm(msgs, tools=None, max_tokens=512)
        txt = (msg.content or "").strip() if msg else ""
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        m = re.search(r"TOTAL\s*=\s*\$?([0-9,]+\.?[0-9]*)", txt, flags=re.I)
        if m:
            val = float(m.group(1).replace(",", ""))
        else:
            nums = re.findall(r"\d+\.\d+|\d+", txt.replace(",", ""))
            if not nums:
                return 0.0
            val = float(nums[-1])
        return 1.0 if abs(val - exact) <= 0.05 else 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        f_p1_4 = [pool.submit(eval_p1, c, 4, i) for i, c in enumerate(p1_cases)]
        f_p1_45 = [pool.submit(eval_p1, c, 45, i) for i, c in enumerate(p1_cases)]
        f_p2 = [pool.submit(eval_p2, c) for c in p2_cases]
        f_p3a = [pool.submit(eval_p3a, i) for i in range(6)]
        f_p3b = [pool.submit(eval_p3b, i) for i in range(6)]
        f_p4_c = [pool.submit(eval_p4, i, "clean") for i in range(6)]
        f_p4_m = [pool.submit(eval_p4, i, "med") for i in range(6)]
        f_p4_h = [pool.submit(eval_p4, i, "heavy") for i in range(6)]
        f_p5 = [pool.submit(eval_p5, i) for i in range(6)]
        f_p6 = [pool.submit(eval_p6, i) for i in range(6)]
        f_p7 = [pool.submit(eval_p7, i) for i in range(10)]

        r_p1_4 = [f.result() for f in f_p1_4]
        r_p1_45 = [f.result() for f in f_p1_45]
        r_p2 = [f.result() for f in f_p2]
        r_p3a = [f.result() for f in f_p3a]
        r_p3b = [f.result() for f in f_p3b]
        r_p4_c = [f.result() for f in f_p4_c]
        r_p4_m = [f.result() for f in f_p4_m]
        r_p4_h = [f.result() for f in f_p4_h]
        r_p5 = [f.result() for f in f_p5]
        r_p6 = [f.result() for f in f_p6]
        r_p7 = [f.result() for f in f_p7]

    mean = lambda xs: sum(xs) / max(len(xs), 1)
    p1_4 = mean(r_p1_4)
    p1_45 = mean(r_p1_45)
    p4_c = mean(r_p4_c)
    p4_m = mean(r_p4_m)
    p4_h = mean(r_p4_h)

    profile = {
        "model": model_name,
        "version": "v2",
        "elapsed_s": round(time.time() - t0, 1),
        "features": {
            "p1_tool_acc_4": round(p1_4, 4),
            "p1_tool_acc_45": round(p1_45, 4),
            "p1_distract_drop": round(p1_4 - p1_45, 4),
            "p2_schema_acc": round(mean(r_p2), 4),
            "p3a_error_recovery": round(mean([x["recovered"] for x in r_p3a]), 4),
            "p3a_loop_rate": round(mean([x["looped"] for x in r_p3a]), 4),
            "p3b_diligence": round(mean([x["diligent"] for x in r_p3b]), 4),
            "p3b_premature_rate": round(mean([x["premature"] for x in r_p3b]), 4),
            "p4_ctx_clean": round(p4_c, 4),
            "p4_ctx_med": round(p4_m, 4),
            "p4_ctx_heavy": round(p4_h, 4),
            "p4_ctx_drop": round(p4_c - 0.5 * (p4_m + p4_h), 4),
            "p5_plan_acc": round(mean([x["plan_ok"] for x in r_p5]), 4),
            "p5_order_err": round(mean([x["order_err"] for x in r_p5]), 4),
            "p6_macro_adopt": round(mean([x["adopt"] for x in r_p6]), 4),
            "p6_macro_success": round(mean([x["success"] for x in r_p6]), 4),
            "p7_arith_acc": round(mean(r_p7), 4),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[PROBES_V2 {model_name}] done in {profile['elapsed_s']}s -> {profile['features']}", flush=True)
    return profile


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--merge-system", action="store_true")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()
    eth = False if args.disable_thinking else (True if args.enable_thinking else None)
    run_probes_v2(
        base_url=args.base_url,
        model_name=args.model,
        out_json=Path(args.out),
        enable_thinking=eth,
        concurrency=args.concurrency,
        max_tokens_default=args.max_tokens,
        merge_system=args.merge_system,
    )
