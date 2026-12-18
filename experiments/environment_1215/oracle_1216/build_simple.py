"""Readable side-by-side results from the frozen comparisons. No imputation."""
import csv, json
from pathlib import Path
base=Path(__file__).resolve().parent
root=base/'h3'
plan=json.loads((root/'choices.json').read_text())['eight']
models=plan['models']
short=['Qwen2.5-3B','Qwen3-4B','Qwen3-8B','Hermes-3-8B']
cards=['求平均值','求总和','找最大值','找最小值','数有几条','直接查值']
rows=[]
for r in range(1,4):
    with (root/f'confirm{r}_all.csv').open() as f:
        outcomes={(a['model'],int(a['idx']),a['mask']):int(a['y']) for a in csv.DictReader(f)}
    assert len(outcomes)==5376
    for i in range(480):
        t=i//16 if i<96 else (i-96)//64
        for j,m in enumerate(models):
            a,b=plan['shared'],plan['individual'][j]
            if (m,i,a) not in outcomes:
                assert i>=96 and j==0 and a==b
                continue
            rows.append((i,t,j,outcomes[m,i,a],outcomes[m,i,b]))
def score(data):
    return len(data),sum(x[3] for x in data),sum(x[4] for x in data)
def pair(label,data,den):
    n,a,b=score(data)
    delta=b-a
    print(label,n,a,b,delta,round(100*delta/den,2))
    if n==den:
        vals=[f'{v/n:.2%}<small>{v} / {n}</small>' for v in (a,b)]
    else:
        assert n==288 and delta==0
        vals=['配置相同','配置相同']
    note=f'多对 {delta} 次' if delta>0 else f'少对 {-delta} 次' if delta<0 else '持平'
    return f'<tr><th>{label}</th><td>{vals[0]}</td><td>{vals[1]}</td><td class="{"up" if delta>=0 else "down"}">{note}<small>{100*delta/den:+.2f} 个百分点</small></td></tr>'
def table(items):
    return '<table><thead><tr><th>模型</th><th>统一配置</th><th>分别选配置</th><th>变化</th></tr></thead><tbody>'+''.join(items)+'</tbody></table>'
by_model=table([pair(m,[x for x in rows if x[2]==j],1440) for j,m in enumerate(short)])
sub=[x for x in rows if x[0]<96]
assert score(sub)==(1152,707,777)
assert score(rows)[2]-score(rows)[1]==220
full=table([pair(m,[x for x in sub if x[2]==j],288) for j,m in enumerate(short)]+[pair('四模型合计',sub,1152)])
types=[]
with (root/'paired_by_type.csv').open() as f:
    for t,(label,ref) in enumerate(zip(cards,csv.DictReader(f))):
        _,a,b=score([x for x in rows if x[1]==t])
        d=b-a
        assert abs(100*d/960-float(ref['all']))<1e-8
        types.append(f'<div>{label}<strong class="{"up" if d>0 else "down"}">{"多" if d>0 else "少"}对 {abs(d)} 次</strong></div>')
page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>分别给模型选配置，能多答对多少题？</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f8;color:#162f43;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:880px;margin:0 auto;padding:32px 16px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.3;margin:6px 0 16px}}
h2,summary{{font-size:18px;font-weight:700}}details,section{{background:white;border:1px solid #dce4eb;border-radius:14px;padding:18px;margin:16px 0}}summary{{cursor:pointer}}h2,p{{margin:0 0 10px}}
table{{width:100%;border-collapse:collapse;text-align:right}}td,th{{padding:10px 4px;border-bottom:1px solid #e3eaef}}th:first-child{{text-align:left}}thead{{color:#516579;font-size:.88em}}td{{font-weight:650}}small{{display:block;color:#546979;font-size:.82em;font-weight:400}}.up{{color:#00745d}}.down{{color:#af412b}}aside{{background:#e1efed;padding:16px;border-radius:12px}}.types{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px}}.types div{{background:#f4f7fa;text-align:center;padding:10px 0;border-radius:8px}}strong{{display:block}}a{{color:#16577e}}
@media(max-width:560px){{main{{padding:16px 8px}}section,details{{padding:10px}}table{{font-size:12px}}td,th{{padding:9px 1px}}.types{{grid-template-columns:1fr 1fr}}}}
</style><main>
<small>数据库问答　/　480 道新题　/　四个模型　/　每题重复三次</small>
<h1>每个模型单独选配置，<span class="up">平均每 100 次多答对约 4 次</span></h1>
<p>先用 48 道练习题试完 8 套配置。一种做法给四个模型统一用平均成绩最好的那套，另一种给每个模型用它自己成绩最好的那套。选好后固定，再做新题。</p>
<aside>六类题一样多时，分别选配置净多答对 <b>220 次</b>，相当于正确率提高 <b>3.82 个百分点</b>。如果按题库中各类题的比例估算，差值为 −0.86 个百分点，无法确定哪种做法更好。</aside>
<section><h2>哪些模型进步了？</h2>{by_model}
<small>每个模型比较 480 × 3 = 1,440 次。Qwen2.5-3B 两种做法选中同一套配置，差值为零。它只跑了前 96 题，所以这里不填它的全程正确率。四个模型合计按 5,760 次比较计算差值。</small></section>
<details open><summary>哪些题多答对了，哪些题少答对了？</summary><div class="types">{''.join(types)}</div><small>每类 80 道题 × 4 个模型 × 3 轮，共 960 次比较。直接查值指查出某条记录的内容，例如李四的成绩。</small></details>
<details><summary>查看四个模型都有完整正确率的 96 道题</summary><p>这 96 题包含在上面的 480 题里，每个模型答了 288 次。</p>{full}</details>
<small>本次选配置用到了每个模型的练习成绩，尚未验证靠模型画像能否预测配置。<a href="oracle.html">查看完整分析</a></small></main></html>'''
(base/'simple.html').write_text(page)
