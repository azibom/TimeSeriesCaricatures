from pathlib import Path
import numpy as np
import pandas as pd

# Match historical chart prefixes at seven-day decision intervals; keep futures hidden.
p=pd.concat([pd.read_csv(f,index_col="date").SOL for f in
 ["data/crypto_2024_2025.csv","data/crypto_2026.csv"]]).sort_index()
p.index=pd.to_datetime(p.index)
assert p.index.equals(pd.date_range(p.index.min(),p.index.max())) and (p>0).all()
r=np.log(p).diff()
rows=[]
for i in range(7,len(p)-3,7):
    past=r.iloc[i-6:i+1].to_numpy()
    amplitude=np.sqrt(np.mean(past**2))
    shape=past.cumsum()/max(amplitude,1e-10)
    future=r.iloc[i+1:i+4].sum()
    rows.append((p.index[i],shape,past.sum(),int(future>0),future,p.index[i+3]))
train=[a for a in rows if a[5].year<=2025]
test=[a for a in rows if a[0].year==2026]
x=np.stack([a[1] for a in train])
ends=np.array([a[2] for a in train])
labels=np.array([a[3] for a in train])
out=[]
for date,shape,end,up,future,_ in test:
    near=np.argsort(np.mean((x-shape)**2,axis=1))[:12]
    base=np.argsort(abs(ends-end))[:12]
    out.append((date,up,labels[near].mean(),labels[base].mean(),labels.mean(),future))
df=pd.DataFrame(out,columns=['date','up','shape','net_move','unconditional','return_3d'])
folder=Path('artifacts/sol-shape-continuation');folder.mkdir(exist_ok=True)
df.to_csv(folder/'predictions.csv',index=False)
loss=lambda col:(df[col]-df.up)**2
rng=np.random.default_rng(11)
diff=(loss('shape')-loss('net_move')).to_numpy()
starts=rng.integers(len(diff),size=(5000,(len(diff)+3)//4))
idx=((starts[:,:,None]+np.arange(4))%len(diff)).reshape(len(starts),-1)[:,:len(diff)]
print(len(train),len(test),{c:loss(c).mean() for c in ['shape','net_move','unconditional']},np.quantile(diff[idx].mean(axis=1),[.025,.975]))
# User's illustrative event: large down day, three-day rebound, nonoverlapping futures
cut=r.loc[:'2025'].quantile(.10)
events=[]
for i in range(1,len(p)-3):
    if p.index[i].year!=2026 or r.iloc[i]>cut or (events and i-events[-1]<=3): continue
    events.append(i)
y=np.array([r.iloc[i+1:i+4].sum() for i in events])
print('shock',cut,len(y),sum(y>0),'full recovery',sum(y>=-r.iloc[events].to_numpy()),'all',df.up.mean())
