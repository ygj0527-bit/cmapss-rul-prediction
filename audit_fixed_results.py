"""Audit regenerated engine-level predictions; export aggregate only."""
from pathlib import Path
import json,math
import numpy as np,pandas as pd
r=json.load(open('results.json')); d=pd.read_csv('fixed_test_predictions.csv')
assert len(d)==100 and d.unit.is_unique
assert set(r['train_units']).isdisjoint(r['validation_units'])
assert len(r['features'])==31 and r['selected']=='forest'
assert np.allclose(d.error,d.selected-d.true_rul)
e=(d.selected-d.true_rul).to_numpy();eb=(d.age_median-d.true_rul).to_numpy()
for key,a in [('forest',e),('age_median',eb)]:
 m=r['test'][key]
 assert math.isclose(float(np.sqrt(np.mean(a*a))),m['rmse'],rel_tol=1e-9)
 assert math.isclose(float(np.mean(np.abs(a))),m['mae'],rel_tol=1e-9)
 assert math.isclose(float(np.mean(a)),m['bias'],rel_tol=1e-9,abs_tol=1e-9)
 assert int((a>0).sum())==m['overestimates']
rng=np.random.default_rng(42)
ids=rng.integers(0,len(e),size=(5000,len(e)))
rmse=np.sqrt(np.mean(e[ids]**2,axis=1)); base=np.sqrt(np.mean(eb[ids]**2,axis=1))
ci=lambda x:[float(v) for v in np.quantile(x,[.025,.975])]
out={'engines':len(e),'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(np.abs(e))),
 'bias':float(e.mean()),'overestimate_count':int((e>0).sum()),'absolute_error_p90':float(np.quantile(np.abs(e),.9)),
 'rmse_bootstrap_95_interval':ci(rmse),'paired_rmse_reduction_bootstrap_95_interval':ci(1-rmse/base),
 'note':'Paired engine resampling of a fixed simulated test set (5000 replicates, seed 42); no retraining or real-fleet inference.'}
Path('reports').mkdir(exist_ok=True);Path('reports/independent_audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
