"""Exploratory label diagnostics after seeing some model results. Never change labels or outcomes."""
from legacy import pick_stratified_tasks,Path
import csv,json,collections
root=Path(__file__).resolve().parent
data=list(map(json.loads,(root/'standard.jsonl').open()))
tasks=dict(pick_stratified_tasks(root/'standard.jsonl'))
# Narrow group: sum, max directly disagree with supplied rows. Broader group includes
# absent fields, ambiguity, dependence on interpretation of count, and contradictory years.
conflict={
69:'Won=11 的唯一一行 RR2 Pts. 是 12，SUM 返回 12。',
70:'Glenferrie Oval 的唯一一行 Crowd 是 8,000，去分隔符后总数 8000。',
71:'23,3% 对应 Population 为 4.911，分隔符的两种解读均与 1 不符。',
84:'Number One(s) 最大值为 4，来自表尾的 Billie Eilish。'}
unclear={
3:'表中找不到两队直接交手，同队参加多场，缺少唯一对比场次。',
18:'PF=13 唯一一行 Home losses 为 0，按行计数为 1。',
19:'Deaths=106 000 的记录只有一条，Crude Death Rate 的值为 91。需区分取值或计数。',
35:'GT numbers 为多段区间，按数值、区间个数或展开数量理解均有多解风险。',
52:'按校名含 California 的最早顺位可复现标签，按学校所在地则需额外地理信息。',
85:'按德国所有记录最大年份是 1970，仅看 Remarks 含 pylon 则是 1962。',
86:'问题询问数量，Highest point 字段为地名，Height 无有效数字。',
87:'无 Team 列，按其余条件可得 2011 和 2017，最大年份为 2017。',
93:'无车手列，全表均值 167.74，按附带 SQL 的车号 8 为 164.67。'}
assert not set(conflict)&set(unclear)
records=[]
for i,k in sorted(tasks.items()):
    item=data[i]
    flag='conflict' if i in conflict else 'review' if i in unclear else 'write' if k in ['UPDATE','INSERT'] else 'unflagged'
    records.append(dict(idx=i,kind=k,flag=flag,description=item['description'],label=item['label'][0] if flag!='write' else '(table hash)',note=(conflict|unclear).get(i,'')))
with (root/'label_checks.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
print(collections.Counter(x['flag'] for x in records))
r=list(csv.DictReader((root/'changes.csv').open()))
models=sorted({t['model'] for t in r})
ids=set.intersection(*[{int(t['idx']) for t in r if t['model']==m and t['h5']==f} for m in models for f in '10'])
for name,group in [('all',ids),('exclude conflicts',ids-set(conflict)),('exclude conflicts + review',ids-set(conflict|unclear)),('no aggregation', {i for i in ids if not tasks[i].startswith('aggregation')}),('writes',{i for i in ids if i>=100}),('other queries',{i for i in ids if i<100 and not tasks[i].startswith('aggregation')})]:
    print(name,len(group),'[3B change, 4B change] in pp')
    for f in '10':
        def change(m,col):
            rows=[t for t in r if int(t['idx']) in group and t['model']==m and t['h5']==f]
            assert len(rows)==len(group)
            return round(100*sum(int(t[col]) for t in rows)/len(rows),2)
        print(' H5',f,'historical',[change(m,'old_change') for m in models],'rerun',[change(m,'change') for m in models])
