"""Deterministic, noise-controlled multi-turn Agent Runner with full failure-mode telemetry."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from harnesses import ALL_HARNESS_NAMES, HarnessConfig, build_harness
from tasks import TaskEnvironment, load_task_instances


def _normalize_call_sig(name: str, args: dict) -> str:
    try:
        s = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except Exception:
        s = str(args)
    return f"{name}::{s}"


def _compact_observation(text: str, step: int, env: TaskEnvironment, limit: int) -> str:
    if len(text) <= limit:
        return text
    scratch = env.workspace / "_scratch"
    scratch.mkdir(exist_ok=True)
    fname = f"_scratch/obs_step{step}.txt"
    (env.workspace / fname).write_text(text, encoding="utf-8")
    head = text[: int(limit * 0.6)]
    tail = text[-int(limit * 0.25) :]
    return (
        f"{head}\n\n... [COMPACTED {len(text)} chars -> full text saved to `{fname}`] ...\n\n{tail}"
    )


def _prune_old_tool_messages(messages: List[dict], keep_last_turns: int) -> List[dict]:
    """Deterministically replace stale tool outputs older than keep_last_turns with 1-line stubs."""
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= keep_last_turns:
        return messages
    to_prune = set(tool_indices[:-keep_last_turns])
    out = []
    for i, m in enumerate(messages):
        if i in to_prune and len(str(m.get("content", ""))) > 240:
            mc = dict(m)
            first_line = str(m["content"]).splitlines()[0][:140]
            mc["content"] = f"[Pruned earlier observation ({len(str(m['content']))} chars): {first_line}...]"
            out.append(mc)
        else:
            out.append(m)
    return out


def _split_parallel_tool_turns(messages: List[dict]) -> List[dict]:
    """Ensure every assistant message has at most 1 tool_call so models like Llama-3.1
    whose Jinja template enforces single-tool-call turns never throw HTTP 400."""
    out: List[dict] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) > 1:
            tcs = m["tool_calls"]
            # Collect immediately following tool responses by tool_call_id
            j = i + 1
            resp_by_id = {}
            extra_tools = []
            while j < len(messages) and messages[j].get("role") == "tool":
                tid = messages[j].get("tool_call_id")
                if tid:
                    resp_by_id[tid] = messages[j]
                else:
                    extra_tools.append(messages[j])
                j += 1
            for k, tc in enumerate(tcs):
                out.append({
                    "role": "assistant",
                    "content": m.get("content", "") if k == 0 else "",
                    "tool_calls": [tc],
                })
                tid = tc.get("id")
                if tid in resp_by_id:
                    out.append(resp_by_id[tid])
                elif k < len(extra_tools):
                    out.append(extra_tools[k])
            i = j
        else:
            out.append(m)
            i += 1
    return out


def _safe_parse_args(raw_args: str) -> Tuple[Optional[dict], bool]:
    if not raw_args or not raw_args.strip():
        return {}, False
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            return parsed, False
        return None, True
    except Exception:
        return None, True


def run_episode(
    client: OpenAI,
    model_name: str,
    task_name: str,
    harness_name: str,
    example: dict,
    extra_body: Optional[dict] = None,
    max_tokens: int = 1536,
    merge_system: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    env = TaskEnvironment(task_name, example)
    try:
        hcfg = build_harness(task_name, harness_name, set(env.tools_map.keys()))
        tools_payload = [
            env.tools_map[n][0]
            for n in sorted(env.tools_map.keys())
            if hcfg.allowed_tools is None or n in hcfg.allowed_tools
        ]

        if merge_system:
            messages: List[dict] = [
                {"role": "user", "content": f"{hcfg.system_prompt}\n\n---\nTask:\n{env.user_prompt}"}
            ]
        else:
            messages = [
                {"role": "system", "content": hcfg.system_prompt},
                {"role": "user", "content": env.user_prompt},
            ]

        seen_calls: Dict[str, int] = {}
        consec_dup = 0
        last_sig = None

        stats = {
            "steps": 0,
            "tool_calls": 0,
            "tool_errors": 0,
            "malformed_tool_calls": 0,
            "dup_loop_calls": 0,
            "hook_blocks": 0,
            "prefinish_nudges": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "api_errors": 0,
            "stop_reason": "max_steps",
        }
        prefinish_used = 0

        for step in range(1, hcfg.max_steps + 1):
            stats["steps"] = step
            send_msgs = (
                _prune_old_tool_messages(messages, hcfg.prune_after_turns)
                if hcfg.compact_context
                else messages
            )
            send_msgs = _split_parallel_tool_turns(send_msgs)
            try:
                kwargs: Dict[str, Any] = dict(
                    model=model_name,
                    messages=send_msgs,
                    tools=tools_payload,
                    tool_choice="auto",
                    temperature=0.0,
                    seed=42,
                    max_tokens=max_tokens,
                )
                if extra_body:
                    kwargs["extra_body"] = extra_body
                resp = client.chat.completions.create(**kwargs)
            except Exception as e:
                err_s = str(e)
                stats["api_errors"] += 1
                if "maximum context length" in err_s.lower() or "too many tokens" in err_s.lower() or "context length" in err_s.lower():
                    stats["stop_reason"] = "context_overflow"
                else:
                    stats["stop_reason"] = f"api_error:{type(e).__name__}:{err_s[:80]}"
                break

            if resp.usage:
                stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
                stats["completion_tokens"] += resp.usage.completion_tokens or 0

            msg = resp.choices[0].message
            content_txt = msg.content or ""
            tcalls = msg.tool_calls or []

            # Append assistant turn
            asst_msg: Dict[str, Any] = {"role": "assistant", "content": content_txt}
            if tcalls:
                asst_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                    }
                    for tc in tcalls
                ]
            messages.append(asst_msg)

            if not tcalls:
                # Check if model emitted raw unparsed tool-call XML/JSON in text (diagnostic signal!)
                if "<tool_call>" in content_txt or '"arguments":' in content_txt:
                    stats["malformed_tool_calls"] += 1

                # H2 / C2 pre-finish verification hook
                if hcfg.prefinish_hook and prefinish_used < 2:
                    missing = env.prefinish_missing_checks()
                    if missing:
                        prefinish_used += 1
                        stats["prefinish_nudges"] += 1
                        messages.append({
                            "role": "user",
                            "content": (
                                "VERIFICATION HOOK: Before finishing, the following required items are still missing:\n- "
                                + "\n- ".join(missing)
                                + "\nPlease complete them now using the available tools."
                            ),
                        })
                        continue
                stats["stop_reason"] = "completed"
                break

            # Execute tool calls
            loop_abort = False
            for tc in tcalls:
                stats["tool_calls"] += 1
                tname = tc.function.name
                parsed_args, is_malformed = _safe_parse_args(tc.function.arguments or "")
                if is_malformed:
                    stats["malformed_tool_calls"] += 1
                    stats["tool_errors"] += 1
                    obs = f"Error: Malformed JSON arguments for tool '{tname}'. Please provide a valid JSON object."
                else:
                    sig = _normalize_call_sig(tname, parsed_args)
                    prev_cnt = seen_calls.get(sig, 0)
                    seen_calls[sig] = prev_cnt + 1
                    if prev_cnt >= 1:
                        stats["dup_loop_calls"] += 1
                    if sig == last_sig:
                        consec_dup += 1
                    else:
                        consec_dup = 1
                        last_sig = sig

                    if hcfg.anti_loop_hook and prev_cnt >= 1:
                        stats["hook_blocks"] += 1
                        obs = (
                            f"HOOK DENIED: You already called `{tname}` with the exact same arguments. "
                            "STOP repeating identical calls. Proceed to the next step or finish your task."
                        )
                    else:
                        obs, is_err = env.execute_tool(tname, parsed_args)
                        if is_err:
                            stats["tool_errors"] += 1
                        # Safety cap against infinite identical loops on Base harnesses (after 4 exact repeats)
                        if consec_dup >= 4:
                            loop_abort = True

                # Apply H4 observation compaction (or safety cap 8000 chars on base)
                obs = _compact_observation(obs, step, env, hcfg.obs_char_limit)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tname,
                    "content": obs,
                })

            if loop_abort:
                stats["stop_reason"] = "loop_abort"
                break

        ev = env.evaluate()
        return {
            "model": model_name,
            "task": task_name,
            "harness": harness_name,
            "instance_id": example.get("id", "unknown"),
            "template_id": example.get("template_id") or example.get("mode") or "default",
            **ev,
            **stats,
            "latency_s": round(time.time() - t0, 2),
        }
    finally:
        env.close()


def run_suite(
    base_url: str,
    model_name: str,
    tasks: List[str],
    harnesses: List[str],
    n_instances: int,
    out_jsonl: Path,
    concurrency: int = 4,
    enable_thinking: Optional[bool] = None,
    max_tokens: int = 1536,
    merge_system: bool = False,
):
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=120.0)
    extra_body = None
    if enable_thinking is not None:
        extra_body = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    # Resume support: load completed (model, task, harness, instance_id)
    done_keys = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done_keys.add((r["model"], r["task"], r["harness"], r["instance_id"]))
            except Exception:
                pass

    jobs = []
    for t in tasks:
        instances = load_task_instances(t, n_instances=n_instances)
        for h in harnesses:
            for ex in instances:
                key = (model_name, t, h, ex.get("id", "unknown"))
                if key not in done_keys:
                    jobs.append((t, h, ex))

    print(f"[{model_name}] Total pending jobs: {len(jobs)} (already done: {len(done_keys)})", flush=True)
    if not jobs:
        return

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    done_cnt = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_episode, client, model_name, t, h, ex, extra_body, max_tokens, merge_system
            )
            for (t, h, ex) in jobs
        ]
        with out_jsonl.open("a", encoding="utf-8") as fout:
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_cnt += 1
                if done_cnt % 12 == 0 or done_cnt == len(jobs):
                    elapsed = time.time() - t_start
                    rate = done_cnt / max(elapsed, 0.1)
                    eta = (len(jobs) - done_cnt) / max(rate, 1e-6)
                    print(
                        f"[{model_name}] {done_cnt}/{len(jobs)} ({elapsed:.0f}s, ETA {eta:.0f}s) "
                        f"last={rec['task']}/{rec['harness']} score={rec['cmu_score']:.2f} prog={rec['progress_score']:.2f} stop={rec['stop_reason']}",
                        flush=True,
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["budget", "attendance", "anomaly"])
    ap.add_argument("--harnesses", nargs="+", default=ALL_HARNESS_NAMES)
    ap.add_argument("--n-instances", type=int, default=18)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--merge-system", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1536)
    args = ap.parse_args()

    eth = False if args.disable_thinking else (True if args.enable_thinking else None)
    run_suite(
        base_url=args.base_url,
        model_name=args.model,
        tasks=args.tasks,
        harnesses=args.harnesses,
        n_instances=args.n_instances,
        out_jsonl=Path(args.out),
        concurrency=args.concurrency,
        enable_thinking=eth,
        max_tokens=args.max_tokens,
        merge_system=args.merge_system,
    )
