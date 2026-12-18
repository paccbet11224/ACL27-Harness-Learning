"""Export a flat result table and a compact self-contained reproducibility archive."""
import csv
import json
from pathlib import Path
import zipfile
from common import ROOT,rows,sha
from analyze import load_records

scored=json.loads((ROOT/'results/test_scored.json').read_text())
tasks={r['id']:r for r in rows(ROOT/'data/test_inputs.jsonl')}
raw={r['id']:r for r in load_records('test')}
flat=[]
for r in scored:
    original=raw[r['id']]
    flat.append(dict(id=r['id'],question=tasks[r['id']]['question'],gold_answer=r['answer'],
                     h0_answer=original['branches']['h0']['text'],hF_answer=original['branches']['hF']['text'],
                     h0_f1=r['f1_h0'],hF_f1=r['f1_hF'],filter_gain=r['delta'],ae=r['features']['ae'],
                     B_filters=r['decisions']['choice']['B'],B_AE_filters=r['decisions']['choice']['B_AE'],
                     B_predicted_gain=r['decisions']['predicted_gain']['B'],
                     B_AE_predicted_gain=r['decisions']['predicted_gain']['B_AE'],
                     primary_f1_difference=r['primary_difference'],probe_seconds=original['probe_seconds'],
                     h0_seconds=original['branches']['h0']['seconds'],hF_seconds=original['branches']['hF']['seconds']))
with (ROOT/'results/test_results.csv').open('w',newline='',encoding='utf-8-sig') as out:
    writer=csv.DictWriter(out,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
archive=ROOT.parent/'AE_filter_pilot_artifacts_2026-11-26.zip'
files=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix not in ['.parquet','.part','.pyc']
       and '__pycache__' not in p.parts and 'matplotlib_cache' not in p.parts]
files.append(ROOT.parent/'AE_filter_pilot_results_2026-11-26.md')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for p in sorted(files):out.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
print(dict(csv_rows=len(flat),archive_files=len(files),archive_bytes=archive.stat().st_size,sha256=sha(archive)))
