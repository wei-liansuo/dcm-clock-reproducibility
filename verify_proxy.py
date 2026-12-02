
"""Compare the observable budget score with held-out maximum pilot offset error."""
import json
import sys
from pathlib import Path

import numpy as np

from sim_pair_reference import Settings, filter_and_smooth, reference_model

evidence=Path(sys.argv[1])
results={}
scale=1e6/1500
model=reference_model(Settings())
for group,loss in ((5,"0.3"),(7,"0.7")):
    runs=[]
    for i in range(1,6):
        with np.load(evidence/f"run_{i}_outputs.npz",allow_pickle=False) as arr:
            idx=arr["group"]==group
            readings=arr["seen_readings_us"][idx]-scale*arr["radial_velocity_m_s"][idx]
            received=arr["received"][idx]
            pilot=np.stack([filter_and_smooth(r,m,*model)[2][:,0] for r,m in zip(readings,received)])
            proxy=np.max(np.abs(np.diff(pilot,axis=1)),axis=1)
            np.testing.assert_allclose(proxy,arr["policy_score_us"][idx],atol=1e-8)
            max_error=np.max(np.abs(pilot-arr["clock_state"][idx,:,0]),axis=1)
            runs.append({"median_absolute_discrepancy_us":float(np.median(np.abs(max_error-proxy))),
                         "pearson_r":float(np.corrcoef(proxy,max_error)[0,1])})
    results[loss]={"runs":runs,
                   "mean_run_median_absolute_discrepancy_us":float(np.mean([r["median_absolute_discrepancy_us"] for r in runs])),
                   "mean_run_pearson_r":float(np.mean([r["pearson_r"] for r in runs]))}
Path(sys.argv[2]).write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print([(k,round(v["mean_run_median_absolute_discrepancy_us"],2)) for k,v in results.items()])

