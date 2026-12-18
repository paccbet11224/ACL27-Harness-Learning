from analyze import *
def fake():
    return pd.DataFrame([dict(model=m,arm=a,idx=j,kind=str(j//2),score=(a==arms[i])*100) for i,m in enumerate(models) for a in arms for j in range(20)])
for split in (True,False):
    d=fake()
    z,det=stats('test',d,bykind=split)
    assert z['own']==100 and z['pool']==25 and z['oracle_gap']==75 and np.isclose(z['rho'],1)
    assert np.isclose(z['interaction_corr'],1)
    d['score']=(d.arm=='0000')*100
    z,det=stats('test',d,bykind=split)
    assert z['own']==z['other']==z['pool']==100 and z['oracle_gap']==0 and np.isclose(z['interaction_rms'],0)
    d['score']=0
    z,det=stats('test',d,bykind=split)
    assert z['rho_defined']==0 and z['oracle_gap']==0
print('Synthetic controls passed')
