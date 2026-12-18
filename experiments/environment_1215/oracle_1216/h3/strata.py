"""Sensitivity to a comparator that also knows the type. Exploratory only."""
from analysis import *
def read(path,n):return matrix(pd.read_csv(root/path,dtype={'mask':str}),n=n)
def main():
    d=read('dev.csv',48).reshape(4,8,6,8)
    x=np.array([read(f'confirm{k}.csv',96) for k in [1,2,3]]).mean(0).reshape(4,8,6,16)
    v=x.mean(3).transpose(2,0,1)
    k,h=order(d.mean((2,3)))
    rows=[];diffs=[]
    for j in range(6):
        ids,f=order(d[:,:,j].mean(2))
        p=x[np.arange(4),ids,j].mean(0);q=x[:,f,j].mean(0)
        diffs.append(p-q)
        rows.append(dict(op=ops[j],personal=' '.join(plus[l] for l in ids),shared=plus[f],fixed_delta=100*(p-q).mean(),test_best_shared=plus[order(v[j])[1]],apparent_gap=100*gap(v[j])))
    table=pd.DataFrame(rows)
    table.to_csv(root/'type_fair.csv',index=False)
    print(table.round(3).to_string(index=False))
    bt=boot(np.arange(96)//16,np.ones(6)/6)
    print('type-conditioned operational pp and interval',np.mean(diffs)*100,np.quantile(bt@np.ravel(diffs),[.025,.975])*100)
    print('type-conditioned apparent gap',gap(v).mean()*100)
    matrix_all=x.reshape(4,8,96)
    bestidx=order(matrix_all.mean(2))[1]
    sel=matrix_all[np.arange(4),k].mean(0)
    dif=sel[None,:]-matrix_all.mean(0)
    # Deviations vs all: one-dimensional comparison sensitivity, not simultaneous.
    for j in [bestidx,h]:
        print(plus[j],'mean and nominal 95% two sided marginal interval',100*dif[j].mean(),100*np.quantile(bt@dif[j],[.025,.975]))
    print('for each model: fixed selection gap over test-best shared',100*(matrix_all[np.arange(4),k].mean(1)-matrix_all[:,bestidx].mean(1)))
if __name__=='__main__':main()
