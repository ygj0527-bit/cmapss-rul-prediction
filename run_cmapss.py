"""NASA FD001 civilian simulated equipment RUL learning exercise."""
from pathlib import Path
import io, json, hashlib, zipfile
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
import matplotlib.pyplot as plt

URL='https://data.nasa.gov/docs/legacy/CMAPSSData.zip'
SHA='74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f'
p=Path('CMAPSSData.zip')
if not p.exists(): urllib.request.urlretrieve(URL,p)
assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA, 'Unexpected archive; inspect provenance before using'
z=zipfile.ZipFile(p)
cols=['unit','cycle']+['setting_'+str(i) for i in range(1,4)]+['sensor_'+str(i).zfill(2) for i in range(1,22)]
def load(name):
    d=pd.read_csv(z.open(name),sep=r'\s+',header=None,names=cols)
    assert not d.isna().any().any() and np.isfinite(d).all().all()
    assert not d.duplicated(['unit','cycle']).any()
    d=d.sort_values(['unit','cycle']).reset_index(drop=True)
    assert (d.groupby('unit').cycle.apply(lambda x: np.array_equal(x.to_numpy(),np.arange(1,len(x)+1)))).all()
    return d
train=load('train_FD001.txt')
assert train.shape==(20631,26) and train.unit.nunique()==100
# All training trajectories end in failure; use their ends ONLY to construct labels.
train['rul']=train.groupby('unit').cycle.transform('max')-train.cycle
split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
di,vi=next(split.split(train,groups=train.unit))
dev=train.iloc[di].copy(); fullval=train.iloc[vi].copy()
assert set(dev.unit).isdisjoint(fullval.unit)
# One predeclared virtual observation endpoint per held-out engine.
rng=np.random.default_rng(2026)
cut={}
for u,g in fullval.groupby('unit'):
    cut[int(u)]=int(np.floor(len(g)*rng.uniform(.30,.90)))
val=fullval[fullval.cycle<=fullval.unit.map(cut)].copy()
sensorcols=[c for c in cols if c.startswith('sensor_') and dev[c].nunique()>1]
constant=[c for c in cols[2:] if dev[c].nunique()==1]
# Only observable current/previous five cycles, never center or look forward.
def features(d):
    x=d[['cycle']+sensorcols].copy()
    rolls=d.groupby('unit')[sensorcols].rolling(5,min_periods=1).mean().reset_index(level=0,drop=True)
    assert rolls.index.equals(d.index)
    for c in sensorcols:x[c+'_mean5']=rolls[c]
    assert np.isfinite(x).all().all()
    return x
X=features(dev); V=features(val); vlast=val.groupby('unit').tail(1)
Vlast=V.loc[vlast.index]
train_life=float(dev.groupby('unit').cycle.max().median())
# Simple baseline based on training median total life minus observed age.
# Hyperparameters fixed before evaluation. Select among baseline/Ridge/RF by validation RMSE.
models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),
        'forest':RandomForestRegressor(n_estimators=160,max_depth=14,min_samples_leaf=5,random_state=42,n_jobs=4)}
for name,m in models.items():m.fit(X,dev.rul)
def preds(x):
    return {'age_median':np.maximum(0,train_life-x.cycle.to_numpy()),
            **{name:np.maximum(0,m.predict(x)) for name,m in models.items()}}
def metrics(y,p):
    e=np.asarray(p)-np.asarray(y)
    return {'rmse':float(np.sqrt(mean_squared_error(y,p))),'mae':float(mean_absolute_error(y,p)),
            'bias':float(e.mean()),'overestimates':int((e>0).sum()),'underestimates':int((e<0).sum()),
            'n':int(len(y))}
vp=preds(Vlast)
vm={k:metrics(vlast.rul,v) for k,v in vp.items()}
chosen=min(vm,key=lambda k:vm[k]['rmse'])
# Write selection manifest before even reading official test labels.
sel={'validation':vm,'selected':chosen,'validation_cuts':cut,'train_units':sorted(map(int,dev.unit.unique())),
     'validation_units':sorted(map(int,val.unit.unique())),'retained_sensors':sensorcols,'constant_columns':constant,
     'features':list(X.columns),'baseline_median_train_life':train_life,
     'train_rows':len(dev),'val_full_rows':len(fullval),'val_observed_rows':len(val)}
Path('selection.json').write_text(json.dumps(sel,indent=2))
# Final test, one prediction per engine's last observed cycle; no fitting/tuning.
test=load('test_FD001.txt')
assert test.shape==(13096,26) and test.unit.nunique()==100
last=test.groupby('unit').tail(1)
assert np.array_equal(last.unit.to_numpy(),np.arange(1,101))
T=features(test).loc[last.index]
truth=pd.read_csv(z.open('RUL_FD001.txt'),sep=r'\s+',header=None).iloc[:,0].to_numpy()
assert len(truth)==100 and np.isfinite(truth).all() and (truth>=0).all()
tp=preds(T)
tested={k:metrics(truth,tp[k]) for k in dict.fromkeys(['age_median',chosen])}
out=pd.DataFrame({'unit':last.unit.to_numpy(),'observed_cycle':last.cycle.to_numpy(),'true_rul':truth,'age_median':tp['age_median'],'selected':tp[chosen]})
out['error']=out.selected-out.true_rul
out.to_csv('fixed_test_predictions.csv',index=False)
result={**sel,'test':tested,'test_rows':len(test),'test_engines':len(last),'train_life_range':[int(train.groupby('unit').cycle.max().min()),int(train.groupby('unit').cycle.max().max())],'val_rul_range':[int(vlast.rul.min()),int(vlast.rul.max())],
        'test_rul_range':[int(truth.min()),int(truth.max())],'archive_sha256':SHA,'feature_count':X.shape[1]}
Path('results.json').write_text(json.dumps(result,indent=2))
plt.rcParams.update({'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.19,'font.size':10})
green='#087f5b'; blue='#315c72'; orange='#bb5431'
def save(fig,name):fig.tight_layout();fig.savefig(name,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,2.7))
for u in sorted(dev.unit.unique())[:3]:
    g=dev[dev.unit==u];ax.plot(g.cycle,g.rul,label=f'Train unit {u}')
ax.set(xlabel='Observed cycle',ylabel='True RUL (cycles)');ax.legend();save(fig,'rul_examples.png')
fig,ax=plt.subplots(figsize=(7,2.8))
vals=[v['rmse'] for v in vm.values()]
bars=ax.bar(['Age baseline','Ridge','Random forest'],vals,color=[blue if k!=chosen else green for k in vm],width=.55)
for bar,v in zip(bars,vals):ax.annotate(f'{v:.1f}',(bar.get_x()+bar.get_width()/2,v),xytext=(0,4),textcoords='offset points',ha='center')
ax.set(ylabel='Validation RMSE (cycles)',ylim=(0,max(vals)*1.22));save(fig,'validation_rmse.png')
fig,ax=plt.subplots(figsize=(6.8,3.2));ax.scatter(out.true_rul,out.selected,s=23,alpha=.72,c=green,edgecolor='none')
mx=max(out.true_rul.max(),out.selected.max())+5;ax.plot([0,mx],[0,mx],'--',c=blue,lw=1);ax.set(xlabel='True RUL (cycles)',ylabel='Predicted RUL (cycles)',xlim=(0,mx),ylim=(0,mx));save(fig,'test_scatter.png')
fig,ax=plt.subplots(figsize=(7,2.8));ax.hist(out.error,bins=15,color=green,alpha=.85,edgecolor='white');ax.axvline(0,color=blue,ls='--');ax.set(xlabel='Prediction - true RUL (cycles)',ylabel='Test engines');save(fig,'error_hist.png')
fig,ax=plt.subplots(figsize=(7,3));x=np.arange(2);wid=.32
for i,k in enumerate(tested):
    v=[tested[k]['mae'],tested[k]['rmse']];bars=ax.bar(x+(i-(len(tested)-1)/2)*wid,v,width=wid,color=[blue,green][i],label=k)
    for b,h in zip(bars,v):ax.annotate(f'{h:.1f}',(b.get_x()+b.get_width()/2,h),xytext=(0,4),textcoords='offset points',ha='center')
ax.set_xticks(x,['MAE','RMSE']);ax.set_ylabel('Cycles (lower is better)');ax.legend();ax.set_ylim(0,max(v['rmse'] for v in tested.values())*1.25);save(fig,'test_comparison.png')
print(json.dumps({k:result[k] for k in ['selected','train_rows','val_full_rows','val_observed_rows','feature_count','constant_columns','baseline_median_train_life','val_rul_range','validation','test','train_life_range','test_rul_range']},indent=2))
