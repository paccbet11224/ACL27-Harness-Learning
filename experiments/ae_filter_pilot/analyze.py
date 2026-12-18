"""Fit on development data, freeze policy, then score held-out decisions."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
import re
import string
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import CFG, ROOT, rows, save, sha


def official_functions():
    # Execute only the three unmodified pure answer-scoring functions; avoid ujson dependency.
    source = ROOT / "sources" / "hotpot_evaluate_v1.py"
    names = {"normalize_answer", "f1_score", "exact_match_score"}
    body = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {x.name for x in body} == names
    namespace = dict(re=re, string=string, Counter=Counter)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


SCORER = official_functions()


def load_records(split):
    source = "train" if split == "smoke" else split
    inputs = rows(ROOT / "data" / f"{source}_inputs.jsonl")
    if split == "smoke":
        inputs = inputs[:CFG["smoke_count"]]
    return [json.loads((ROOT / "results" / split / f'{x["id"]}.json').read_text()) for x in inputs]


def score(records, gold):
    f1, em = [], []
    for record in records:
        texts = [record["branches"][h]["text"] for h in ["h0", "hF"]]
        answer = gold[record["id"]]["answer"]
        f1.append([SCORER["f1_score"](text, answer)[0] for text in texts])
        em.append([float(SCORER["exact_match_score"](text, answer)) for text in texts])
    return np.asarray(f1), np.asarray(em)


def dataset_summary(records, f1, em):
    delta = f1[:, 1] - f1[:, 0]
    return dict(n=len(records), f1_h0=float(f1[:, 0].mean()), f1_hF=float(f1[:, 1].mean()),
                em_h0=float(em[:, 0].mean()), em_hF=float(em[:, 1].mean()),
                beneficial=int((delta > 0).sum()), harmful=int((delta < 0).sum()),
                tied=int((delta == 0).sum()),
                truncated={h:sum(r["branches"][h]["truncated"] for r in records) for h in ["h0", "hF"]},
                total_seconds=float(sum(r["total_seconds"] for r in records)),
                probe_seconds=float(sum(r["probe_seconds"] for r in records)),
                empty_outputs=sum(not r["branches"][h]["text"] for r in records for h in ["h0", "hF"]))


def smoke():
    records = load_records("smoke")
    gold = json.loads((ROOT / "data" / "train_gold.json").read_text())
    summary = dataset_summary(records, *score(records, gold))
    summary["features"] = {name:dict(min=min(r["features"][name] for r in records),
                                         max=max(r["features"][name] for r in records))
                           for name in CFG["base_features"] + [CFG["ae_feature"]]}
    save(ROOT / "results" / "smoke_summary.json", summary)
    print(json.dumps(summary, indent=2))


def fit():
    assert not (ROOT / "frozen_selectors.json").exists(), "Do not overwrite frozen policies"
    records = load_records("train")
    gold = json.loads((ROOT / "data" / "train_gold.json").read_text())
    f1, em = score(records, gold)
    target = f1[:, 1] - f1[:, 0]
    cv = KFold(CFG["cv_folds"], shuffle=True, random_state=CFG["seed"])
    policies = {}
    for name, features in [("B", CFG["base_features"]),
                           ("B_AE", CFG["base_features"] + [CFG["ae_feature"]])]:
        x = np.array([[r["features"][f] for f in features] for r in records])
        search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                              {"ridge__alpha":CFG["ridge_alphas"]},
                              scoring="neg_mean_squared_error", cv=cv, n_jobs=1)
        search.fit(x, target)
        scaler = search.best_estimator_.named_steps["standardscaler"]
        model = search.best_estimator_.named_steps["ridge"]
        prediction = ((x - scaler.mean_) / scaler.scale_) @ model.coef_ + model.intercept_
        assert np.allclose(prediction, search.predict(x), atol=1e-12)
        policies[name] = dict(features=features, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                              coefficient=model.coef_.tolist(), intercept=float(model.intercept_),
                              alpha=float(model.alpha),
                              cv_mse=(-search.cv_results_["mean_test_score"]).tolist())
    frozen = dict(created=datetime.now(timezone.utc).isoformat(), policies=policies,
                  fixed_best="hF" if f1[:, 1].mean() > f1[:, 0].mean() else "h0",
                  train_ids=[r["id"] for r in records], config_sha256=sha(ROOT / "config.json"),
                  analysis_code_sha256=sha(__file__), summary=dataset_summary(records, f1, em),
                  training_records_sha256={r["id"]:sha(ROOT / "results" / "train" / f'{r["id"]}.json') for r in records})
    save(ROOT / "frozen_selectors.json", frozen)
    print(json.dumps(dict(summary=frozen["summary"], fixed_best=frozen["fixed_best"],
                         alphas={name:p["alpha"] for name,p in policies.items()}), indent=2))


def bootstrap_mean(values, indices):
    values = np.asarray(values)
    distribution = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(distribution, [.025, .975]).tolist())


def evaluate():
    frozen = json.loads((ROOT / "frozen_selectors.json").read_text())
    assert frozen["config_sha256"] == sha(ROOT / "config.json")
    assert frozen["analysis_code_sha256"] == sha(__file__)
    records = load_records("test")
    n = len(records)
    choices = dict(h0=np.zeros(n, dtype=int), hF=np.ones(n, dtype=int))
    predictions = {}
    for name, policy in frozen["policies"].items():
        x = np.array([[r["features"][f] for f in policy["features"]] for r in records])
        predictions[name] = ((x - policy["mean"]) / policy["scale"]) @ np.asarray(policy["coefficient"]) + policy["intercept"]
        choices[name] = (predictions[name] > 0).astype(int)
    choices["fixed_best"] = choices[frozen["fixed_best"]]
    # Persist predictions before loading held-out gold labels.
    decisions = {r["id"]: dict(choice={k:int(v[i]) for k,v in choices.items()},
                               predicted_gain={k:float(v[i]) for k,v in predictions.items()})
                 for i,r in enumerate(records)}
    save(ROOT / "results" / "test_decisions_before_scoring.json", decisions)
    gold = json.loads((ROOT / "data" / "test_gold.json").read_text())
    f1, em = score(records, gold)
    idx = np.random.default_rng(CFG["seed"]).integers(n, size=(CFG["bootstrap_samples"], n))
    values, policies = {}, {}
    for name, selected in choices.items():
        values[name] = f1[np.arange(n), selected]
        e = em[np.arange(n), selected]
        generated = [r["branches"][["h0", "hF"][selected[i]]] for i,r in enumerate(records)]
        model_seconds = np.array([x["seconds"] for x in generated])
        if name in ["B", "B_AE"]:
            model_seconds += np.array([r["probe_seconds"] for r in records])
        policies[name] = dict(f1=bootstrap_mean(values[name], idx), em=bootstrap_mean(e, idx),
                              filter_count=int(selected.sum()), selected_truncated=sum(x["truncated"] for x in generated),
                              mean_model_call_seconds=float(model_seconds.mean()),
                              mean_output_tokens=float(np.mean([x["output_tokens"] for x in generated])),
                              mean_input_tokens=float(np.mean([x["input_tokens"] for x in generated])))
    contrasts = {name:bootstrap_mean(a-b,idx) for name,a,b in [
        ("primary_B_AE_minus_B",values["B_AE"],values["B"]),
        ("B_AE_minus_fixed_best",values["B_AE"],values["fixed_best"]),
        ("B_minus_fixed_best",values["B"],values["fixed_best"]),
        ("hF_minus_h0",values["hF"],values["h0"]) ]}
    delta=f1[:,1]-f1[:,0]
    summary=dict(dataset=dataset_summary(records,f1,em), policies=policies,contrasts=contrasts,
                 frozen_selectors_sha256=sha(ROOT / "frozen_selectors.json"),
                 retrospective_fixed_decode_oracle_f1=float(f1.max(axis=1).mean()),
                 routing_disagreements=int((choices["B"]!=choices["B_AE"]).sum()),
                 primary_positive_questions=int((values["B_AE"]>values["B"]).sum()),
                 primary_negative_questions=int((values["B_AE"]<values["B"]).sum()),
                 prediction_mse={name:float(np.mean((p-delta)**2)) for name,p in predictions.items()})
    detailed=[]
    for i,r in enumerate(records):
        detailed.append(dict(id=r["id"],answer=gold[r["id"]]["answer"],
                             f1_h0=float(f1[i,0]),f1_hF=float(f1[i,1]),delta=float(delta[i]),
                             features=r["features"],decisions=decisions[r["id"]],
                             primary_difference=float(values["B_AE"][i]-values["B"][i])))
    save(ROOT / "results" / "test_scored.json", detailed)
    save(ROOT / "results" / "summary.json", summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["smoke","fit","evaluate"])
    args=parser.parse_args()
    {"smoke":smoke,"fit":fit,"evaluate":evaluate}[args.command]()
