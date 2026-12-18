"""CPU-only, label-free input preparation shared by inference and verification."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def filter_context(task):
    assert set(task) <= {"id", "question", "context", "split"}
    docs = [words(title + " " + " ".join(sentences)) for title, sentences in task["context"]]
    assert len(docs) == 10
    counts = [Counter(d) for d in docs]
    df = Counter(t for c in counts for t in c)
    mean_len = sum(map(len, docs)) / len(docs)
    scores = []
    for doc, count in zip(docs, counts):
        score = 0.0
        for token in set(words(task["question"])):
            freq = count[token]
            idf = math.log1p((len(docs) - df[token] + 0.5) / (df[token] + 0.5))
            norm = CFG["bm25_k1"] * (1 - CFG["bm25_b"] + CFG["bm25_b"] * len(doc) / mean_len)
            score += idf * freq * (CFG["bm25_k1"] + 1) / (freq + norm)
        scores.append(score)
    ranked = sorted(range(len(docs)), key=lambda j: (-scores[j], j))
    k = CFG["filter_top_k"]
    kept = sorted(ranked[:k])
    meta = dict(bm25_max=max(scores), bm25_mean=sum(scores) / 10,
                bm25_boundary_margin=scores[ranked[k - 1]] - scores[ranked[k]],
                bm25_kept_share=sum(scores[j] for j in kept) / max(sum(scores), 1e-12))
    return kept, scores, meta


def render(task, indices):
    content = "Context:\n"
    spans = []
    for i in indices:
        title, sentences = task["context"][i]
        content += f"[Paragraph {i + 1}]\n"
        start = len(content)
        content += title + "\n" + " ".join(sentences)
        spans.append((i, start, len(content)))
        content += "\n\n"
    content += "Question: " + task["question"]
    return content, spans
