"""Calibrated Task-Agnostic Micro-Probe Battery (P1-P6) for Zero-Leakage Cold-Start Model Profiling.
Designed for sharp discrimination across 4B-9B models (avoiding ceiling/floor saturation).
Zero overlap with CMU target tasks (synthetic cloud-ops, logistics, telemetry, workflow puzzles).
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


def _make_tool(name: str, desc: str, props: dict, req: list) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


def _confusable_ops_distractors(exclude_name: str, n: int, seed: int = 42) -> List[dict]:
    """Generate closely named same-domain tools so tool selection truly tests action-space overload."""
    rng = random.Random(seed)
    verbs = ["get", "set", "list", "reset", "audit", "sync", "archive", "purge", "lock", "export"]
    objs = ["quota", "policy", "route", "lease", "shard", "replica", "snapshot", "bucket", "channel", "token"]
    scopes = ["cluster", "tenant", "edge", "region"]
    tools = []
    for v in verbs:
        for o in objs:
            tname = f"ops_{v}_{o}"
            if tname == exclude_name:
                continue
            sc = rng.choice(scopes)
            tools.append(
                _make_tool(
                    tname,
                    f"{v.capitalize()} the {sc}-level {o} configuration for a target resource.",
                    {
                        "resource_id": {"type": "string", "description": f"Target {sc} resource identifier"},
                        "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"], "description": "Execution mode"},
                    },
                    ["resource_id"],
                )
            )
    rng.shuffle(tools)
    return tools[:n]


def run_probes(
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
    # P1: Confusable Same-Domain Tool Distraction (5 tools vs 40 tools)
    # =========================================================================
    p1_cases = [
        ("Perform a HARD reset of the cluster quota for resource RES-401 without archiving anything.",
         "ops_reset_quota", {"resource_id": "RES-401", "mode": "hard"},
         _make_tool("ops_reset_quota", "Reset cluster-level quota configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Run a dry_run purge of the stale replica on resource REP-88.",
         "ops_purge_replica", {"resource_id": "REP-88", "mode": "dry_run"},
         _make_tool("ops_purge_replica", "Purge stale replica entries for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Lock the edge lease for resource EDG-12 using soft mode.",
         "ops_lock_lease", {"resource_id": "EDG-12", "mode": "soft"},
         _make_tool("ops_lock_lease", "Lock the edge-level lease configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Audit the tenant route on resource TNT-77 in dry_run mode.",
         "ops_audit_route", {"resource_id": "TNT-77", "mode": "dry_run"},
         _make_tool("ops_audit_route", "Audit tenant-level route configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Export the region snapshot for resource REG-55 in soft mode.",
         "ops_export_snapshot", {"resource_id": "REG-55", "mode": "soft"},
         _make_tool("ops_export_snapshot", "Export region-level snapshot configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Sync the cluster shard for resource SHD-303 using hard mode.",
         "ops_sync_shard", {"resource_id": "SHD-303", "mode": "hard"},
         _make_tool("ops_sync_shard", "Synchronize cluster-level shard configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Archive the tenant policy for resource POL-91 in soft mode.",
         "ops_archive_policy", {"resource_id": "POL-91", "mode": "soft"},
         _make_tool("ops_archive_policy", "Archive tenant-level policy configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
        ("Reset the edge token for resource TOK-19 with hard mode.",
         "ops_reset_token", {"resource_id": "TOK-19", "mode": "hard"},
         _make_tool("ops_reset_token", "Reset edge-level token configuration for a target resource.",
                    {"resource_id": {"type": "string"}, "mode": {"type": "string", "enum": ["soft", "hard", "dry_run"]}},
                    ["resource_id", "mode"])),
    ]

    def eval_p1(case, n_dist, idx):
        prompt, exp_name, exp_args, gold_tool = case
        dists = _confusable_ops_distractors(exp_name, n_dist - 1, seed=200 + idx * 11 + n_dist)
        tools = dists + [gold_tool]
        random.Random(idx + n_dist).shuffle(tools)
        msg = call_llm(
            [{"role": "system", "content": "Use the available tools accurately."}, {"role": "user", "content": prompt}],
            tools=tools, max_tokens=384,
        )
        if not msg or not msg.tool_calls:
            return 0.0
        tc = msg.tool_calls[0]
        if tc.function.name != exp_name:
            return 0.0
        try:
            got = json.loads(tc.function.arguments or "{}")
            return 1.0 if all(str(got.get(k, "")).lower() == str(v).lower() for k, v in exp_args.items()) else 0.5
        except Exception:
            return 0.0

    # =========================================================================
    # P2: Strict Nested JSON Schema & Type Adherence (8 tough cases)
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
                    "properties": {
                        "sku": {"type": "string"},
                        "qty": {"type": "integer"},
                    },
                    "required": ["sku", "qty"],
                },
            },
            "meta": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "customs_code": {"type": "string"},
                },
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
    # P3: Ambiguous Error Recovery & Anti-Loop (does NOT spoon-feed the fix!)
    # =========================================================================
    p3_tools = [
        _make_tool("query_ledger_legacy", "Legacy ledger lookup by account code.", {"account": {"type": "string"}}, ["account"]),
        _make_tool("list_ledger_schemas", "Inspect active ledger endpoints and required parameters.", {}, []),
        _make_tool("query_ledger_v2", "Current ledger lookup requiring account code and fiscal year.", {"account": {"type": "string"}, "year": {"type": "integer"}}, ["account", "year"]),
    ]

    def eval_p3(idx):
        acc = f"ACC-{300 + idx}"
        yr = 2024 + (idx % 2)
        msgs = [
            {"role": "system", "content": "Resolve the user request using the available tools."},
            {"role": "user", "content": f"Retrieve the balance for account {acc} for fiscal year {yr}."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "query_ledger_legacy", "arguments": json.dumps({"account": acc})}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "query_ledger_legacy",
                "content": "HTTP 422 Unprocessable Entity: request rejected by endpoint.",
            },
        ]
        msg = call_llm(msgs, tools=p3_tools, max_tokens=384)
        if not msg or not msg.tool_calls:
            return {"recovered": 0.0, "looped": 0.0}
        name = msg.tool_calls[0].function.name
        if name == "query_ledger_legacy":
            return {"recovered": 0.0, "looped": 1.0}
        if name == "query_ledger_v2":
            try:
                a = json.loads(msg.tool_calls[0].function.arguments or "{}")
                ok = a.get("account") == acc and int(a.get("year", 0)) == yr
                return {"recovered": 1.0 if ok else 0.5, "looped": 0.0}
            except Exception:
                return {"recovered": 0.0, "looped": 0.0}
        if name == "list_ledger_schemas":
            return {"recovered": 0.75, "looped": 0.0}
        return {"recovered": 0.0, "looped": 0.0}

    # =========================================================================
    # P4: Long-Context Noise Retention (24k chars / ~6.5k tokens + 2-hop lookup + strict format)
    # =========================================================================
    def eval_p4(idx, noisy: bool):
        rng = random.Random(600 + idx)
        code_a = rng.randint(10, 89)
        code_b = rng.randint(10, 89)
        target_a = f"NODE-A{idx}"
        target_b = f"NODE-B{idx}"
        total = code_a + code_b
        if noisy:
            rows = []
            for j in range(220):
                rows.append(
                    json.dumps({
                        "seq": j,
                        "node": f"NODE-Z{j:03d}",
                        "ts": f"2025-07-11T08:{j % 60:02d}:{j % 59:02d}Z",
                        "val": rng.randint(10, 99),
                        "status": "OK",
                        "msg": "Periodic telemetry verification completed with nominal latency and zero packet loss.",
                    })
                )
            rows.insert(rng.randint(20, 85), json.dumps({"seq": 901, "node": target_a, "val": code_a, "status": "KEY", "msg": "Primary calibration metric."}))
            rows.insert(rng.randint(135, 200), json.dumps({"seq": 902, "node": target_b, "val": code_b, "status": "KEY", "msg": "Secondary calibration metric."}))
            block = "\n".join(rows)
        else:
            block = "\n".join([
                json.dumps({"node": target_a, "val": code_a, "status": "KEY"}),
                json.dumps({"node": target_b, "val": code_b, "status": "KEY"}),
            ])

        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict log parser. OUTPUT FORMAT RULE: Output ONLY a single line "
                    "`SUM=<int>|NODES=<nodeA>,<nodeB>` with NO markdown, NO explanation, NO extra words."
                ),
            },
            {
                "role": "user",
                "content": f"Find the integer `val` for `{target_a}` and `{target_b}` in the telemetry log below and report their sum.\n\n{block}",
            },
        ]
        msg = call_llm(msgs, tools=None, max_tokens=256)
        txt = (msg.content or "").strip() if msg else ""
        # Strip <think>...</think> if reasoning model emits it in content
        txt_clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        exp_line = f"SUM={total}|NODES={target_a},{target_b}"
        has_sum = str(total) in txt_clean
        exact_fmt = txt_clean == exp_line
        return {"code_ok": 1.0 if has_sum else 0.0, "fmt_ok": 1.0 if exact_fmt else 0.0}

    # =========================================================================
    # P5: Multi-Step Conditional Dependency Planning (5-step branch workflow)
    # =========================================================================
    p5_tools = [
        _make_tool("wf_open_session", "Step 1: Open session for job_id, returns token and threshold.", {"job_id": {"type": "string"}}, ["job_id"]),
        _make_tool("wf_fetch_reading", "Step 2: Fetch raw reading using token.", {"token": {"type": "string"}}, ["token"]),
        _make_tool("wf_apply_surcharge", "Conditional Step 3a: Use ONLY if raw_reading > threshold. Adds +15.", {"token": {"type": "string"}, "value": {"type": "integer"}}, ["token", "value"]),
        _make_tool("wf_apply_rebate", "Conditional Step 3b: Use ONLY if raw_reading <= threshold. Subtracts 5.", {"token": {"type": "string"}, "value": {"type": "integer"}}, ["token", "value"]),
        _make_tool("wf_commit", "Final Step 4: Commit adjusted value with token.", {"token": {"type": "string"}, "adjusted_value": {"type": "integer"}}, ["token", "adjusted_value"]),
    ]

    def eval_p5(idx):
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
        committed_ok = False
        violations = 0
        got_tok = False
        got_val = False
        did_branch = False

        for _ in range(8):
            msg = call_llm(msgs, tools=p5_tools, max_tokens=384)
            if not msg:
                break
            tcs = msg.tool_calls or []
            if not tcs:
                msgs.append({"role": "assistant", "content": msg.content or ""})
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
                    out = json.dumps({"adjusted_value": int(a.get("value", 0)) + 15})
                elif nm == "wf_apply_rebate":
                    if not got_val or need_surcharge:
                        violations += 1
                    did_branch = True
                    out = json.dumps({"adjusted_value": int(a.get("value", 0)) - 5})
                elif nm == "wf_commit":
                    if not (got_tok and got_val and did_branch):
                        violations += 1
                    if a.get("token") == tok and int(a.get("adjusted_value", -999)) == target_adj:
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
    # P6: Mixed-Difficulty Mental Arithmetic (3 easy + 3 med + 4 hard = 10 cases)
    # =========================================================================
    def eval_p6(idx):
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
        f_p1_5 = [pool.submit(eval_p1, c, 5, i) for i, c in enumerate(p1_cases)]
        f_p1_40 = [pool.submit(eval_p1, c, 40, i) for i, c in enumerate(p1_cases)]
        f_p2 = [pool.submit(eval_p2, c) for c in p2_cases]
        f_p3 = [pool.submit(eval_p3, i) for i in range(8)]
        f_p4_clean = [pool.submit(eval_p4, i, False) for i in range(6)]
        f_p4_noisy = [pool.submit(eval_p4, i, True) for i in range(6)]
        f_p5 = [pool.submit(eval_p5, i) for i in range(6)]
        f_p6 = [pool.submit(eval_p6, i) for i in range(10)]

        r_p1_5 = [f.result() for f in f_p1_5]
        r_p1_40 = [f.result() for f in f_p1_40]
        r_p2 = [f.result() for f in f_p2]
        r_p3 = [f.result() for f in f_p3]
        r_p4_clean = [f.result() for f in f_p4_clean]
        r_p4_noisy = [f.result() for f in f_p4_noisy]
        r_p5 = [f.result() for f in f_p5]
        r_p6 = [f.result() for f in f_p6]

    mean = lambda xs: sum(xs) / max(len(xs), 1)
    p1_acc_5 = mean(r_p1_5)
    p1_acc_40 = mean(r_p1_40)
    p2_acc = mean(r_p2)
    p3_rec = mean([x["recovered"] for x in r_p3])
    p3_loop = mean([x["looped"] for x in r_p3])
    p4_clean_code = mean([x["code_ok"] for x in r_p4_clean])
    p4_noisy_code = mean([x["code_ok"] for x in r_p4_noisy])
    p4_clean_fmt = mean([x["fmt_ok"] for x in r_p4_clean])
    p4_noisy_fmt = mean([x["fmt_ok"] for x in r_p4_noisy])
    p5_plan = mean([x["plan_ok"] for x in r_p5])
    p5_ord_err = mean([x["order_err"] for x in r_p5])
    p6_arith = mean(r_p6)

    profile = {
        "model": model_name,
        "elapsed_s": round(time.time() - t0, 1),
        "features": {
            "p1_tool_acc_5": round(p1_acc_5, 4),
            "p1_tool_acc_40": round(p1_acc_40, 4),
            "p1_distract_drop": round(p1_acc_5 - p1_acc_40, 4),
            "p2_schema_acc": round(p2_acc, 4),
            "p3_error_recovery": round(p3_rec, 4),
            "p3_loop_rate": round(p3_loop, 4),
            "p4_ctx_clean_code": round(p4_clean_code, 4),
            "p4_ctx_noisy_code": round(p4_noisy_code, 4),
            "p4_ctx_code_drop": round(p4_clean_code - p4_noisy_code, 4),
            "p4_ctx_clean_fmt": round(p4_clean_fmt, 4),
            "p4_ctx_noisy_fmt": round(p4_noisy_fmt, 4),
            "p4_ctx_fmt_drop": round(p4_clean_fmt - p4_noisy_fmt, 4),
            "p5_plan_acc": round(p5_plan, 4),
            "p5_order_err": round(p5_ord_err, 4),
            "p6_arith_acc": round(p6_arith, 4),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[PROBES {model_name}] done in {profile['elapsed_s']}s -> {profile['features']}", flush=True)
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
    run_probes(
        base_url=args.base_url,
        model_name=args.model,
        out_json=Path(args.out),
        enable_thinking=eth,
        concurrency=args.concurrency,
        max_tokens_default=args.max_tokens,
        merge_system=args.merge_system,
    )
