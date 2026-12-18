"""Blind GPU runner: this module never reads answer or supporting-fact files."""
import argparse
from datetime import datetime, timezone
import json
import platform
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, eager_attention_forward
from common import CFG, ROOT, filter_context, render, rows, save, sha


def event(kind, **kw):
    print(json.dumps(dict(event=kind, **kw)), flush=True)


class Experiment:
    def __init__(self):
        torch.set_num_threads(4)
        torch.manual_seed(CFG["seed"])
        torch.cuda.set_per_process_memory_fraction(CFG["gpu_memory_fraction"], 0)
        self.tokenizer = AutoTokenizer.from_pretrained(CFG["model_path"], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            CFG["model_path"], torch_dtype=torch.bfloat16, device_map="cuda:0",
            attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True).eval()
        self.layers = self.model.config.num_hidden_layers
        self.eos = self.model.generation_config.eos_token_id
        if isinstance(self.eos, int):
            self.eos = [self.eos]
        self.runtime = dict(torch=torch.__version__, transformers=transformers.__version__,
                            python=platform.python_version(), gpu=torch.cuda.get_device_name(),
                            layers=self.layers, heads=self.model.config.num_attention_heads,
                            model_config_sha256=sha(ROOT / "config.json"),
                            allocated_gib=torch.cuda.memory_allocated() / 2**30)
        event("loaded", **self.runtime)

    def encode(self, task, indices):
        content, spans = render(task, indices)
        prompt = self.tokenizer.apply_chat_template(
            [dict(role="system", content=CFG["system_prompt"]), dict(role="user", content=content)],
            tokenize=False, add_generation_prompt=True, enable_thinking=CFG["enable_thinking"])
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        origin = prompt.index(content)
        per_paragraph = {}
        for i, start, end in spans:
            per_paragraph[i] = [j for j, (a, b) in enumerate(encoded.offset_mapping)
                                if b > origin + start and a < origin + end and b > a]
        context = sorted(set(j for js in per_paragraph.values() for j in js))
        assert 2 <= len(context) < len(encoded.input_ids)
        assert len(encoded.input_ids) <= CFG["max_input_tokens"], (task["id"], len(encoded.input_ids))
        return encoded.input_ids, per_paragraph, context

    @torch.inference_mode()
    def probe(self, ids_list, context, kept_tokens, observed=True, return_logits=False, check_reference=False):
        ids = torch.tensor([ids_list], device="cuda:0")
        collected = []
        reference_checks = []
        native = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def observe(module, query, key, value, attention_mask, **kwargs):
            if module.layer_idx >= self.layers - 4:
                keys = repeat_kv(key, module.num_key_value_groups)
                logits = torch.matmul(query[:, :, -1:, :].float(), keys.transpose(-2, -1).float())
                logits *= kwargs["scaling"]
                if attention_mask is not None:
                    logits += attention_mask[:, :, -1:, :keys.shape[-2]]
                attention = logits.softmax(-1)
                p = logits[..., context].softmax(-1)
                entropy = -(p * p.clamp_min(1e-30).log()).sum(-1) / np.log(len(context))
                collected.append(dict(ae=float(entropy.mean()),
                                      mass_context=float(attention[..., context].sum(-1).mean()),
                                      mass_kept=float(attention[..., kept_tokens].sum(-1).mean())))
                if check_reference:
                    mask = attention_mask[:, :, -1:, :] if attention_mask is not None else None
                    _, ref = eager_attention_forward(module, query[:, :, -1:, :], key, value, mask,
                                                     scaling=kwargs["scaling"], dropout=0.0)
                    rp = ref.float()[..., context]
                    rp /= rp.sum(-1, keepdim=True)
                    reference_entropy = -(rp * rp.clamp_min(1e-30).log()).sum(-1) / np.log(len(context))
                    event("same_qk_reference", layer=module.layer_idx, ae=float(entropy.mean()),
                          reference_ae=float(reference_entropy.mean()),
                          max_head_difference=float((entropy-reference_entropy).abs().max()))
                    reference_checks.append(dict(layer=module.layer_idx,
                                                 mean_error=float((entropy.mean()-reference_entropy.mean()).abs()),
                                                 max_head_error=float((entropy-reference_entropy).abs().max())))
            return native(module, query, key, value, attention_mask, **kwargs)

        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            if observed:
                ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
            out = self.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = native
        p = out.logits[0, -1].float().softmax(-1)
        features = dict(logit_entropy=float(-(p * p.clamp_min(1e-30).log()).sum()),
                        logit_max_probability=float(p.max()))
        if observed:
            assert len(collected) == 4
            features.update({k: float(np.mean([x[k] for x in collected])) for k in collected[0]})
            assert 0 <= features["ae"] <= 1.000001
        torch.cuda.synchronize()
        result = dict(features=features, seconds=time.perf_counter() - start)
        if return_logits:
            result["logits"] = out.logits.detach().cpu()
        if check_reference:
            result["same_qk_reference"] = reference_checks
        return result

    @torch.inference_mode()
    def generate(self, ids_list):
        ids = torch.tensor([ids_list], device="cuda:0")
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=CFG["max_new_tokens"],
            do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.eos, use_cache=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        generated = output[0, len(ids_list):].tolist()
        return dict(text=self.tokenizer.decode(generated, skip_special_tokens=True).strip(),
                    token_ids=generated, input_tokens=len(ids_list), output_tokens=len(generated),
                    seconds=seconds, truncated=not generated or generated[-1] not in self.eos)

    def validate(self):
        task = dict(id="synthetic_measurement_only", question="Where does person alpha live?",
                    context=[[f"Record {i}", [f"Person {i} lives in town {i}."]]
                             for i in range(10)])
        ids, segments, context = self.encode(task, list(range(10)))
        kept = sorted(set(j for i in range(4) for j in segments[i]))
        measured = self.probe(ids, context, kept, return_logits=True, check_reference=True)
        native = self.probe(ids, context, kept, observed=False, return_logits=True)
        repeated = self.probe(ids, context, kept)
        native_logits = native.pop("logits")
        maxdiff = float((measured.pop("logits") - native_logits).abs().max())
        assert maxdiff == 0, maxdiff
        assert measured["features"] == repeated["features"]
        assert len(measured["same_qk_reference"]) == 4
        assert max(x["mean_error"] for x in measured["same_qk_reference"]) < .005
        assert max(x["max_head_error"] for x in measured["same_qk_reference"]) < .03
        self.model.config._attn_implementation = "eager"
        try:
            with torch.inference_mode():
                out = self.model(input_ids=torch.tensor([ids], device="cuda:0"),
                                 output_attentions=True, use_cache=False, logits_to_keep=1)
            entropies = []
            for layer in out.attentions[-4:]:
                p = layer[0, :, -1, :].float()[:, context]
                assert p.shape == (self.model.config.num_attention_heads, len(context))
                p = p / p.sum(-1, keepdim=True)
                entropies.append(float((-(p * p.clamp_min(1e-30).log()).sum(-1) / np.log(len(context))).mean()))
            ae_error = abs(float(np.mean(entropies)) - measured["features"]["ae"])
            event("reference_check", measured=measured["features"], eager_layer_entropy=entropies,
                  context_tokens=len(context), input_tokens=len(ids),
                  eager_vs_sdpa_logits_maxdiff=float((out.logits.cpu()-native_logits).abs().max()),
                  outer_backend=self.model.config._attn_implementation,
                  inner_backend=self.model.model.config._attn_implementation,
                  attention_backend=self.model.model.layers[-1].self_attn.config._attn_implementation)
            # Changing the entire backend changes hidden states; this is a sensitivity
            # diagnostic, not a reference on identical Q/K. Gate on the same-Q/K check above.
            del out
        finally:
            self.model.config._attn_implementation = "sdpa"
        first, second = self.generate(ids), self.generate(ids)
        assert first["token_ids"] == second["token_ids"]
        result = dict(logits_max_difference=maxdiff, repeated_features_equal=True,
                      full_backend_ae_abs_difference=ae_error, repeated_greedy_ids_equal=True,
                      probe=measured, runtime=self.runtime)
        save(ROOT / "results" / "validation.json", result)
        event("validated", logits_max_difference=maxdiff, eager_ae_abs_error=ae_error)

    def run(self, split):
        data_split = "train" if split == "smoke" else split
        data = rows(ROOT / "data" / f"{data_split}_inputs.jsonl")
        if split == "smoke":
            data = data[:CFG["smoke_count"]]
        invocation = dict(started=datetime.now(timezone.utc).isoformat(), split=split,
                          runtime=self.runtime,
                          config_sha256=sha(ROOT / "config.json"),
                          code_sha256=sha(__file__), common_sha256=sha(ROOT / "common.py"),
                          data_sha256=sha(ROOT / "data" / f"{data_split}_inputs.jsonl"))
        folder = ROOT / "results" / split
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / f"invocation_{time.time_ns()}.json", invocation)
        for index, task in enumerate(data):
            path = folder / f'{task["id"]}.json'
            if path.exists():
                old = json.loads(path.read_text())
                assert old["config_sha256"] == invocation["config_sha256"]
                assert old["code_sha256"] == invocation["code_sha256"]
                continue
            start = time.perf_counter()
            kept, scores, features = filter_context(task)
            ids_full, segments, context = self.encode(task, list(range(10)))
            ids_filtered, _, filtered_context = self.encode(task, kept)
            kept_tokens = sorted(set(j for i in kept for j in segments[i]))
            features.update(question_tokens=len(self.tokenizer.encode(task["question"], add_special_tokens=False)),
                            context_tokens=len(context), filtered_context_tokens=len(filtered_context))
            preparation_seconds = time.perf_counter() - start
            probe = self.probe(ids_full, context, kept_tokens)
            features.update(probe["features"])
            # Persist pre-action evidence before generating either outcome.
            pre = dict(id=task["id"], features=features, kept=kept, bm25_scores=scores,
                       probe_seconds=probe["seconds"], preparation_seconds=preparation_seconds,
                       config_sha256=invocation["config_sha256"], code_sha256=invocation["code_sha256"])
            save(folder / f'{task["id"]}.pre.json', pre)
            branches = {}
            order = [("h0", ids_full), ("hF", ids_filtered)]
            if index % 2:
                order.reverse()
            for name, ids in order:
                branches[name] = self.generate(ids)
            result = dict(**pre, branches=branches, branch_order=[name for name, _ in order],
                          total_seconds=time.perf_counter() - start)
            save(path, result)
            event("completed", split=split, index=index + 1, total=len(data), id=task["id"],
                  seconds=round(result["total_seconds"], 3),
                  tokens=[branches[h]["output_tokens"] for h in ["h0", "hF"]])
        save(folder / "finished.json", dict(completed=len(data), at=datetime.now(timezone.utc).isoformat()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate", "smoke", "train", "test"])
    args = parser.parse_args()
    if args.command in ["train", "test"]:
        frozen = json.loads((ROOT / "protocol_frozen.json").read_text())
        for file, expected in frozen["sha256"].items():
            assert sha(ROOT / file) == expected, f"Frozen file changed: {file}"
    if args.command == "test":
        selector = json.loads((ROOT / "frozen_selectors.json").read_text())
        assert selector["config_sha256"] == sha(ROOT / "config.json")
        assert selector["analysis_code_sha256"] == sha(ROOT / "analyze.py")
    exp = Experiment()
    if args.command == "validate":
        exp.validate()
    else:
        exp.run(args.command)


if __name__ == "__main__":
    main()
