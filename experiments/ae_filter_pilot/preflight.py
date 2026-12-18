"""CPU tokenizer audit over the preselected, unlabeled questions."""
from transformers import AutoTokenizer
from common import CFG, ROOT, filter_context, rows, save
from run_experiment import Experiment

exp = Experiment.__new__(Experiment)
exp.tokenizer = AutoTokenizer.from_pretrained(CFG["model_path"], local_files_only=True)
records = []
for split in ["train", "test"]:
    for task in rows(ROOT / "data" / f"{split}_inputs.jsonl"):
        kept, _, _ = filter_context(task)
        full, _, context = exp.encode(task, list(range(10)))
        filtered, _, _ = exp.encode(task, kept)
        records.append(dict(id=task["id"], split=split, full_tokens=len(full),
                            filtered_tokens=len(filtered), context_tokens=len(context)))
save(ROOT / "results" / "length_audit.json", records)
print(dict(n=len(records), max_full_tokens=max(x["full_tokens"] for x in records)))
