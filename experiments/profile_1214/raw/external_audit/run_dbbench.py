"""Original 16-arm DBBench evaluation against a user-managed local model and disposable DB."""

from __future__ import annotations
import argparse, asyncio, copy, hashlib, json, os, sys, time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from openai import AsyncOpenAI
import yaml

EXPERIMENTS = Path(__file__).resolve().parents[3]
DBBENCH_ROOT = EXPERIMENTS / "pilot_1214/vendor/external_audit/DBBench"
sys.path[:0] = [str(DBBENCH_ROOT), str(EXPERIMENTS / "environment_1215/stage8b")]
from legacy import LocalVLLMSession, build_16_arms, pick_stratified_tasks
from src.server.tasks.dbbench.task import DBBenchTask
import src.server.tasks.dbbench.result_processor as rp
from ast import literal_eval

rp.eval = literal_eval

MODEL_SPECS = {
    "Qwen3-8B": {"disable_thinking": True, "concurrency": 6},
    "Qwen3-8B-Int4": {"disable_thinking": True, "concurrency": 8},
    "Qwen3-1.7B": {"disable_thinking": True, "concurrency": 8},
    "Qwen3-4B": {"disable_thinking": True, "concurrency": 8},
    "Qwen3-14B-AWQ": {"disable_thinking": True, "concurrency": 5},
    "Qwen2.5-3B-Instruct": {"disable_thinking": False, "concurrency": 8},
    "Qwen2.5-7B-Instruct": {"disable_thinking": False, "concurrency": 6},
    "Qwen2.5-14B-Int4": {"disable_thinking": False, "concurrency": 2},
    "xLAM-2-3b-fc-r": {"disable_thinking": False, "concurrency": 8},
    "Llama-xLAM-2-8b-fc-r": {"disable_thinking": False, "concurrency": 6},
    "Llama-3.2-3B-Instruct": {"disable_thinking": False, "concurrency": 8},
    "Llama-3.1-8B-Instruct": {"disable_thinking": False, "concurrency": 6},
    "Hermes-3-Llama-3.1-8B": {"disable_thinking": False, "concurrency": 6},
    "Ministral-8B-Instruct-2410": {"disable_thinking": False, "concurrency": 6},
}


def load_done_keys(out_path: Path) -> Set[Tuple[str, int]]:
    done: Set[Tuple[str, int]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("api_errors", 0) == 0:
                    done.add((rec["arm"], int(rec["task_idx"])))
            except Exception:
                pass
    return done


async def run_model_arms(
    model_name: str,
    port: int,
    tasks_list: List[Tuple[int, str]],
    arms: List[Tuple[str, Dict[str, Any]]],
    base_tools: List[dict],
    out_path: Path,
):
    spec = MODEL_SPECS[model_name]
    done = load_done_keys(out_path)
    total_target = len(arms) * len(tasks_list)
    print(
        f"[{model_name}] Pending episodes: {total_target - len(done)}/{total_target}",
        flush=True,
    )
    if len(done) >= total_target:
        return

    client = AsyncOpenAI(
        base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", timeout=240.0
    )
    sem = asyncio.Semaphore(spec["concurrency"])
    t_model = time.time()

    with out_path.open("a", encoding="utf-8") as fh:
        for arm_idx, (arm_code, hcfg) in enumerate(arms):
            pending_tasks = [
                (idx, tp) for idx, tp in tasks_list if (arm_code, idx) not in done
            ]
            if not pending_tasks:
                continue
            task_obj = DBBenchTask(
                name=f"db_{arm_code}",
                data_file=str(os.environ["DBBENCH_DATA"]),
                db_file="",
                max_round=15,
                tools=copy.deepcopy(base_tools),
                harness=hcfg,
                env_driver="native_mysql",
                env_options={"host": "127.0.0.1", "port": int(os.environ["DBPORT"])},
                db_password=os.environ["MYSQL_ROOT_PASSWORD"],
            )
            t_arm = time.time()

            async def eval_one(idx: int, tp: str) -> dict:
                async with sem:
                    sess = LocalVLLMSession(
                        client,
                        model_name,
                        base_tools,
                        disable_thinking=spec["disable_thinking"],
                    )
                    t0 = time.time()
                    res = await task_obj.start_sample(idx, sess)
                    ep_s = round(time.time() - t0, 2)
                    rdict = res.result if isinstance(res.result, dict) else {}
                    correct = (
                        1.0
                        if (
                            float(rdict.get("reward", 0) or 0) >= 1.0
                            or sess.reward >= 1.0
                        )
                        else 0.0
                    )
                    status = (
                        res.status.value
                        if hasattr(res.status, "value")
                        else str(res.status)
                    )

                    sql_calls, sql_errors, dup_loops = 0, 0, 0
                    seen_sql = set()
                    for m in sess.history:
                        if not isinstance(m, dict):
                            continue
                        if m.get("role") == "assistant" and m.get("tool_calls"):
                            for tc in m["tool_calls"]:
                                fn = tc.get("function", {})
                                if fn.get("name") == "execute_sql":
                                    sql_calls += 1
                                    q = str(fn.get("arguments", "")).strip()
                                    if q in seen_sql:
                                        dup_loops += 1
                                    seen_sql.add(q)
                        elif m.get("role") == "tool":
                            c = str(m.get("content", ""))
                            if any(
                                k in c
                                for k in (
                                    "MySQL",
                                    "Error",
                                    "error",
                                    "1064",
                                    "1054",
                                    "1146",
                                    "Exception",
                                )
                            ):
                                sql_errors += 1

                    htrace = rdict.get("harness_trace") or {}
                    fires = {
                        k: (len(v) if isinstance(v, list) else 0)
                        for k in ("h2", "h3", "h4", "h5")
                        for v in [htrace.get(k, [])]
                    }
                    return {
                        "model": model_name,
                        "arm": arm_code,
                        "h2": int(hcfg["h2"]),
                        "h3": int(hcfg["h3"]),
                        "h4": int(hcfg["h4"]),
                        "h5": int(hcfg["h5"]),
                        "task_idx": idx,
                        "task_type": tp,
                        "correct": correct,
                        "status": status,
                        "turns": sess.llm_calls,
                        "sql_calls": sql_calls,
                        "sql_errors": sql_errors,
                        "dup_loops": dup_loops,
                        "prompt_tokens": sess.prompt_tokens,
                        "completion_tokens": sess.completion_tokens,
                        "api_errors": sess.api_errors,
                        "fires": fires,
                        "ep_s": ep_s,
                    }

            try:
                recs = await asyncio.gather(
                    *(eval_one(idx, tp) for idx, tp in pending_tasks)
                )
            finally:
                if task_obj.env_controller_background_task:
                    task_obj.env_controller_background_task.cancel()

            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                if r["api_errors"] == 0:
                    done.add((r["arm"], r["task_idx"]))
            fh.flush()
            acc = sum(r["correct"] for r in recs) / max(len(recs), 1)
            errs = sum(r["api_errors"] for r in recs)
            print(
                f"  [{model_name}] Arm {arm_idx+1:2d}/{len(arms)} ({arm_code}): "
                f"Acc={acc*100:5.1f}% | SQLErr={sum(r['sql_errors'] for r in recs)/len(recs):.2f} | "
                f"PTok={sum(r['prompt_tokens'] for r in recs)/len(recs):.0f} | APIErr={errs} | {time.time()-t_arm:.1f}s",
                flush=True,
            )
    print(
        f"[{model_name}] ALL 16 ARMS COMPLETE in {(time.time()-t_model)/60:.1f} min!",
        flush=True,
    )
    await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(MODEL_SPECS))
    args = parser.parse_args()
    data = Path(os.environ["DBBENCH_DATA"])
    if (
        hashlib.sha256(data.read_bytes()).hexdigest()
        != "cf8dec6fb8051f46e6171136824aaa8b8707c3affbb3185c0bad2b39bc6b71e2"
    ):
        raise ValueError("Expected the original DBBench standard.jsonl")
    tools = yaml.safe_load((DBBENCH_ROOT / "configs/tasks/dbbench.yaml").read_text())[
        "default"
    ]["parameters"]["tools"]
    out = EXPERIMENTS.parent / "build/dbbench" / f"db_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(
        run_model_arms(
            args.model,
            int(os.environ["LOCAL_PORT"]),
            pick_stratified_tasks(data),
            build_16_arms(),
            tools,
            out,
        )
    )
