"""Download public data and persist blind inputs separately from scoring labels."""
import json
import random
import requests
import pyarrow as pa
import pyarrow.parquet as pq
from common import CFG, ROOT, save, sha

REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
BASE = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REVISION}/distractor/"
FILES = {"train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
         "test": ["validation-00000-of-00001.parquet"]}


def download(url, path):
    if path.exists():
        return
    temporary = path.with_suffix(path.suffix + ".part")
    print("downloading", url, flush=True)
    with requests.get(url, stream=True, timeout=(20, 90)) as r:
        r.raise_for_status()
        with temporary.open("wb") as out:
            for block in r.iter_content(1024 * 1024):
                out.write(block)
    temporary.replace(path)


def main():
    metadata = {}
    all_ids, all_questions = set(), set()
    for split, count in [("train", CFG["train_count"]), ("test", CFG["test_count"])]:
        paths = [ROOT / "data" / name for name in FILES[split]]
        for path in paths:
            download(BASE + path.name, path)
        table = pa.concat_tables([pq.read_table(path) for path in paths])
        identifiers = table.column("id").to_pylist()
        eligible = sorted(range(len(table)), key=lambda i: identifiers[i])
        random.Random(CFG["seed"] + (split == "test")).shuffle(eligible)
        selected = []
        for i in eligible:
            item = table.slice(i, 1).to_pylist()[0]
            item["_id"] = item.pop("id")
            item["context"] = list(zip(item["context"]["title"], item["context"]["sentences"]))
            item["supporting_facts"] = list(zip(item["supporting_facts"]["title"], item["supporting_facts"]["sent_id"]))
            if len(item["context"]) != 10:
                continue
            norm = " ".join(item["question"].lower().split())
            if item["_id"] in all_ids or norm in all_questions:
                continue
            selected.append(item)
            all_ids.add(item["_id"])
            all_questions.add(norm)
            if len(selected) == count:
                break
        assert len(selected) == count
        blind = [dict(id=x["_id"], question=x["question"], context=x["context"], split=split)
                 for x in selected]
        gold = {x["_id"]: dict(answer=x["answer"], supporting_facts=x["supporting_facts"])
                for x in selected}
        (ROOT / "data" / f"{split}_inputs.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in blind))
        save(ROOT / "data" / f"{split}_gold.json", gold)
        metadata[split] = dict(revision=REVISION, sources=[dict(url=BASE + p.name, sha256=sha(p)) for p in paths],
                               total_records=len(table), eligibility="10 context paragraphs; unique ID and normalized question",
                               selected_ids=[x["id"] for x in blind],
                               inputs_sha256=sha(ROOT / "data" / f"{split}_inputs.jsonl"))
        print(split, "selected", len(blind), flush=True)
        del table
    save(ROOT / "data" / "manifest.json", metadata)


if __name__ == "__main__":
    main()
