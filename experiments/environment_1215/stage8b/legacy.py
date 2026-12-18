from __future__ import annotations
from typing import List, Tuple, Dict, Any
from types import SimpleNamespace
from pathlib import Path
import json,copy,itertools
def build_16_arms() -> List[Tuple[str, Dict[str, Any]]]:
    arms = []
    for h2, h3, h4, h5 in itertools.product([0, 1], repeat=4):
        code = f"C_{h2}{h3}{h4}{h5}"
        enabled = bool(h2 or h3 or h4 or h5)
        cfg = dict(enabled=enabled, h2=bool(h2), h3=bool(h3), h4=bool(h4), h5=bool(h5), h5_top_k=1)
        arms.append((code, cfg))
    return arms


def pick_stratified_tasks(data_file: Path, n_total: int = 40) -> List[Tuple[int, str]]:
    """Deterministic stratified sample across all 10 SQL operation types in standard.jsonl."""
    rows = [json.loads(l) for l in data_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_type: Dict[str, List[int]] = {}
    for idx, r in enumerate(rows):
        tp = str(r.get("type", ["other"])[0])
        by_type.setdefault(tp, []).append(idx)
    types = sorted(by_type.keys())
    pos = {t: 0 for t in types}
    chosen: List[Tuple[int, str]] = []
    while len(chosen) < min(n_total, len(rows)):
        progressed = False
        for t in types:
            if pos[t] < len(by_type[t]) and len(chosen) < n_total:
                chosen.append((by_type[t][pos[t]], t))
                pos[t] += 1
                progressed = True
        if not progressed:
            break
    return chosen


class LocalVLLMSession:
    def __init__(self, client: AsyncOpenAI, model: str, tools: List[dict], disable_thinking: bool):
        self.client = client
        self.model = model
        self.tools = copy.deepcopy(tools)
        self.disable_thinking = disable_thinking
        self.history: List[Any] = []
        self.full_history = True
        self.controller = SimpleNamespace(env_output=SimpleNamespace(history=[]))
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_calls = 0
        self.api_errors = 0
        self.reward = 0.0

    def set_tools(self, tools):
        self.tools = copy.deepcopy(tools)

    def set_full_history(self, flag: bool):
        self.full_history = flag

    def inject(self, item):
        if isinstance(item, dict) and "role" in item:
            self.history.append(copy.deepcopy(item))
        elif hasattr(item, "reward"):
            self.reward = float(getattr(item, "reward", 0) or 0)

    def cover(self, payload):
        self.history = [copy.deepcopy(x) for x in payload if isinstance(x, dict) and "role" in x]

    async def action(self):
        raw_msgs = [m for m in self.history if isinstance(m, dict) and "role" in m]
        # Merge consecutive user messages cleanly so strict chat templates (e.g., Mistral) never return HTTP 400
        msgs: List[Dict[str, Any]] = []
        for m in raw_msgs:
            if msgs and m.get("role") == "user" and msgs[-1].get("role") == "user":
                msgs[-1] = {**msgs[-1], "content": f"{msgs[-1].get('content', '')}\n\n{m.get('content', '')}"}
            else:
                msgs.append(copy.deepcopy(m))
        kw: Dict[str, Any] = dict(
            model=self.model,
            messages=msgs,
            tools=self.tools,
            tool_choice="auto",
            temperature=0.0,
            seed=42,
            max_tokens=1024,
        )
        if self.disable_thinking:
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        self.llm_calls += 1
        try:
            resp = await self.client.chat.completions.create(**kw)
            if resp.usage:
                self.prompt_tokens += int(resp.usage.prompt_tokens or 0)
                self.completion_tokens += int(resp.usage.completion_tokens or 0)
            msg = resp.choices[0].message
            asst: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                asst["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                    }
                    for tc in msg.tool_calls
                ]
        except Exception as e:
            self.api_errors += 1
            asst = {"role": "assistant", "content": f"API_ERROR: {e}"}

        self.history.append(copy.deepcopy(asst))
        return SimpleNamespace(messages=[asst])
