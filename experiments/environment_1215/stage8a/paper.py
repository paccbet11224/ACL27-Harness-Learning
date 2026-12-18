"""Audit ALFWorld Table 11 without assuming a hidden pairing of the binary outcomes."""
from pathlib import Path
from math import comb
from statistics import mean
import csv,re,subprocess

out=Path(__file__).resolve().parent
pdf=out.parents[1]/'model_profile/2605.22166v3.pdf'
page=subprocess.check_output(['pdftotext','-layout','-f','19','-l','19',str(pdf),'-'],text=True)
rows=re.findall(r'ALFWorld\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+WebShop',page)
assert len(rows)==18
N=109
def count(s):
    n=round(float(s)*N/100)
    assert abs(100*n/N-float(s))<=.0101,(s,n)
    return n

def p_bound(x,y):
    # Extremize two-sided exact McNemar over every possible overlap.
    probs=[]
    for common in range(max(0,x+y-N),min(x,y)+1):
        discord=x+y-2*common
        tail=sum(comb(discord,k) for k in range(min(x,y)-common+1))
        probs.append(min(1,2*tail/2**discord))
    return min(probs),max(probs)
panel={}
with (out/'paper.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['model','base_wins','as_wins','life_wins','as_delta_pp','p_min','p_max'])
    for b,a,l,m in rows:
        x,y,z=map(count,[b,a,l])
        panel[m]=(x,y,z)
        w.writerow([m,x,y,z,round((y-x)*100/N,3),*p_bound(x,y)])
        print(m,x,y,z,round((y-x)*100/N,2),*[f'{p:.5g}' for p in p_bound(x,y)])
print('positive',sum(v[1]>v[0] for v in panel.values()),'negative',sum(v[1]<v[0] for v in panel.values()))
for label,models in [('all',list(panel)),('same series',['Qwen2.5-7B-Ins','Qwen2.5-14B-Ins']),('cross series',['Qwen2.5-7B-Ins','Qwen3.5-9B'])]:
    for n in [2,3]:
        mat=[panel[m][:n] for m in models]
        shared=max(map(mean,zip(*mat)))
        personal=mean(map(max,mat))
        print(label,'arms',n,'shared, per model, gap pp',*[round(s*100/N,3) for s in (shared,personal,personal-shared)])
