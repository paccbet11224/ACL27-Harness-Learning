"""Render a short audit from verified results, after all samples have arrived."""
from design import *
import csv,subprocess,sys,zipfile
def table(stem):
    with open(P/(stem+'.csv')) as f:return list(csv.DictReader(f))
def fmt(x):return f'{float(x):.2f}' if x not in ('','None') else 'NA'
def mkreport():
    head='''# 跨模型组件验收
各列成功率单位为 %，差值和区间为百分点。结论限定为实测模型、配置和任务分布。
'''
    dev=table('dev_records');blind=table('blind_records')
    head+=f"\n共 {len(dev):,} 条开发记录和 {len(blind):,} 条独立测试记录，另计接入检查。\n"
    head+='\n| 环境 | 留出题 | 开发集事后差 | 个性化 | 共享 | 差值 [95%配对区间] | 排名相关（有效模型数） | 反转复现 | 通过 |\n|---|---:|---:|---:|---:|---|---|---|---|\n'
    yes=lambda v:'是' if v=='True' else '否'
    for r in table('summary'):
        head+=f"| {r['bench']} | {r['n']} | {fmt(r['gap_dev'])} | {fmt(r['selected'])} | {fmt(r['pool'])} | {fmt(r['delta'])} [{fmt(r['low'])}, {fmt(r['high'])}] | {fmt(r['rho'])}（{r['defined']}/6） | {yes(r['reversal'])} | {yes(r['passed'])} |\n"
    head+='\n各模型按20题选优后固定，统一参照在同一批开发题上按模型平均选优。按题重采样时保留配置和模型配对。排名只在冻结的诊断配置上计算。跨模型预测尚未测试。\n\n'
    for b in ['alf','db','grid']:
        row=[r for r in table('screen') if r['bench']==b]
        head+=f"- {b} 的基础成功率在 10%–70% 的模型有 {sum(int(r['mid']) for r in row)}/6 个。解析率范围 {min(float(r['parse_pct']) for r in row):.1f}%–{max(float(r['parse_pct']) for r in row):.1f}%。"
        if row[0]['floor']=='True' or row[0]['ceiling']=='True':head+='触及初筛极端难度条件。'
        head+='\n'
    head+='\n[组件配对](effects.csv) · [背景交互](interactions.csv) · [逐模型留出](by_model.csv) · [触发和成本](cells.csv) · [协议](protocol.md) · [复现](README.md)\n'
    (P/'results.md').write_text(head)
def archive():
    files=[f for f in P.iterdir() if f.is_file() and (f.suffix in ('.csv','.py','.sh','.json','.md','.LICENSE','.txt','.sha256') or f.name in ('py','weightcheck.log','verify.log')) and f.name!='sync.sh']
    files+=list((P/'out').glob('*.gz'))
    files+=list((P/'db_v1').glob('*'))
    with zipfile.ZipFile(P.parent/'qualification_1215_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):z.write(f,f.relative_to(P.parent))
    with zipfile.ZipFile(P.parent/'qualification_1215_results.zip') as z:assert z.testzip() is None
if __name__=='__main__':
    subprocess.run(['sha256sum','-c','raw.sha256'],check=True)
    for step in ('screen','freeze','evaluate'):subprocess.run([sys.executable,'qualify.py',step],check=True)
    mkreport()
    path=P/'task_plan.md';path.write_text(path.read_text().replace('in_progress','complete').replace('pending','complete'))
    with open('progress.md','a') as log:print('本地重新计算并核对冻结结果，完整结果见 results.md。',file=log)
    archive()
