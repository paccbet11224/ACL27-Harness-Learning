"""Secondary descriptive breakdown. Keep every episode in the primary metric."""
from analysis import *
import gzip,re
def tags(p):
    r=json.load(gzip.open(p))
    orphan=bad=0
    for call in r['calls']:
        m=call['response']['choices'][0]['message']
        if m.get('tool_calls'):continue
        txt=m.get('content') or ''
        for a in re.findall(r'<tool_call>(.*?)</tool_call>',txt,flags=re.S):
            orphan+=1
            try:json.loads(a)
            except ValueError:bad+=1
    return dict(idx=r['idx'],model=r['model'],mask=r['mask'],orphan=orphan,bad_json=bad,zero_sql=int(not r['sql']),no_native=int(not sum(bool(c['response']['choices'][0]['message'].get('tool_calls')) for c in r['calls'])))
def main():
    t=pd.read_csv(root/'dev.csv',dtype={'mask':str})
    q=pd.DataFrame([tags(p) for p in (root/'runs/msq4cuda/dev').glob('*/*.json.gz')])
    d=t.merge(q,on=['idx','model','mask'],validate='one_to_one')
    assert len(d)==len(t)
    d['malformed']=(d.bad_json>0).astype(int)
    d['clipped']=(d['clip']>0).astype(int)
    d['fixed']=(d.h2>0).astype(int)
    d['noncommit']=1-d.submitted
    d.to_csv(root/'diagnostics.csv',index=False)
    cols=['y','normalized','submitted','zero_sql','no_native','malformed','clipped','overflow','limit','fixed','prompt','completion','turns','elapsed']
    print(d.groupby('model')[cols].sum().round(2).to_string())
    d.groupby(['model','mask'])[cols].sum().to_csv(root/'cost.csv')
    d.groupby('model')[cols].sum().to_csv(root/'cost_totals.csv')
    if len(t)!=1536:return
    x=matrix(d);maskset=['malformed','overflow','clipped','no_native','noncommit','zero_sql']
    output=[]
    for flag in maskset:
        f=matrix(d,y=flag).astype(bool)
        # optimistic repair for all flagged failures, not a causal estimate
        v=np.maximum(x,f)
        print('optimistic repair',flag,'gap',round(gap(v.mean(-1))*100,3),'pages any',f.any((0,1)).sum())
        for a,b,i,j in reversal(x):
            if min((x[i,b]-x[i,a]).mean(),(x[j,a]-x[j,b]).mean())<=0:continue
            good=~f[[i,j]][:,[a,b]].any((0,1))
            pair=(x[i,b]-x[i,a],x[j,a]-x[j,b])
            row=dict(on=models[i],off=models[j],lo=plus[a],hi=plus[b],flag=flag,pages_at_risk=sum(~good))
            for tag,values in zip(['on','off'],pair):
                row[tag+'_raw']=sum(values)
                row[tag+'_flagged']=sum(values[~good])
                row[tag+'_unflagged']=sum(values[good])
            output.append(row)
    pd.DataFrame(output).to_csv(root/'edge_diagnostics.csv',index=False)
if __name__=='__main__':main()
