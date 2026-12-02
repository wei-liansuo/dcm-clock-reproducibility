
"""Replay the new fitted model, perturb the DDIM threshold, and sweep Gaussian delay variance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from experiment import (
    Cohort, DRAWS, FIXED_STEPS, Diffusion, GROUPS, INTERVAL_Z, PRIMARY, SETTINGS,
    diffusion_schedule, gaussian_baselines, generated_offsets,
    reference_model, save, steady_state_lower_bound,
)


def fit_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(i,evidence,destination):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records=fit_record(evidence/f"run_{i}_scores.json")
    with np.load(evidence/f"run_{i}_outputs.npz",allow_pickle=False) as out:
        data=Cohort(out["clock_state"],out["seen_readings_us"],out["received"],out["range_m"],
                    out["radial_velocity_m_s"],out["group"],out["jump_cycle"])
        feature=torch.from_numpy(data.model_arrays()[0])
        starter=torch.randn((len(feature),DRAWS,2,SETTINGS.cycles),
                            generator=torch.Generator().manual_seed(records["seeds"]["draws"]))
        net=Diffusion("full").eval()
        models=torch.load(evidence/f"run_{i}_weights.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(models["full"])
        sch=diffusion_schedule(torch.device("cpu"))
        base=generated_offsets(net,feature[:16],starter[:16],sch,np.full(16,FIXED_STEPS)).mean(axis=1,dtype=np.float64)
        np.testing.assert_allclose(base,out["full"][:16],atol=2e-5,rtol=1e-6)
        result={"maximum_replay_error_us":float(np.max(np.abs(base-out["full"][:16]))),"groups":{}}
        k=np.flatnonzero(np.isin(data.group,(5,7)))
        scores=out["policy_score_us"][k]
        midpoint=records["validation_pilot_midpoint_us"]
        scale=records["validation_pilot_iqr_us"]
        for shift in (-.5,.5):
            linear=np.clip(4*(scores-(midpoint+shift*scale))/scale,-50,50)
            budget=(10*np.clip(np.rint((10+40/(1+np.exp(-linear)))/10),1,5)).astype(int)
            pred=generated_offsets(net,feature[k],starter[k],sch,budget).mean(axis=1,dtype=np.float64)
            for g,rate in ((5,"0.3"),(7,"0.7")):
                loc=data.group[k]==g
                truth=data.states[k[loc],:,0]
                rmse=float(np.sqrt(np.mean((pred[loc]-truth)**2)))
                result["groups"].setdefault(rate,{})[str(shift)]={
                    "target_loss":float(rate),"steps":float(budget[loc].mean()),"rmse_us":rmse,
                    "rmse_minus_original_us":rmse-records["scores"][f"stress_{rate}_markov"]["point"]["adaptive"]["rmse_us"],
                }
            np.savez_compressed(destination/f"threshold_run_{i}_{shift:+.1f}.npz",indices=k,steps=budget,offset_us=pred)
    save(destination/f"threshold_run_{i}.json",result)
    print(f"Replay and threshold perturbations finished for trial {i}",flush=True)
    return result


def theoretical_sweep(evidence):
    table={}
    base=reference_model(SETTINGS)
    for ratio in (0.,1.,10.,100.,1600.):
        # The fixed noise is 5-us timestamp jitter and 10-us other delay.
        measurement=25+100+25*ratio
        values=[]
        for i in range(1,6):
            with np.load(evidence/f"run_{i}_outputs.npz",allow_pickle=False) as arr:
                take=arr["group"]<4
                selected=arr["group"][take]
                masks=arr["received"][take]
                zeros=np.zeros_like(masks,dtype=float)
                reference=Cohort(arr["clock_state"][take],zeros,masks,zeros,zeros,selected,arr["jump_cycle"][take])
                _,_,vars=gaussian_baselines(reference,PRIMARY,nominal=True,variances=np.full_like(zeros,measurement))
                values.append([float(np.sqrt(vars[selected==g].mean())) for g in range(4)])
        table[str(ratio)]={
            "gaussian_window_root_risk_us":np.mean(values,axis=0).tolist(),
            "steady_state_scalar_bound_us":[steady_state_lower_bound(1-loss,*base[:-1],measurement) for loss in (.1,.3,.5,.7)],
        }
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs=[pool.submit(replay,i,a.evidence,a.output) for i in range(1,6)]
        rows=[j.result() for j in jobs]
    combined={}
    for rate in ("0.3","0.7"):
        combined[rate]={k:{m:float(np.mean([x["groups"][rate][k][m] for x in rows]))
                            for m in ("steps","rmse_us","rmse_minus_original_us")}
                        for k in ("-0.5","0.5")}
    result={
        "max_replay_delta_us":max(x["maximum_replay_error_us"] for x in rows),
        "threshold":combined,"delay_to_timestamp_variance_ratio":theoretical_sweep(a.evidence),
    }
    save(a.output/"verified_diagnostics.json",result)
    print(json.dumps({"max_replay_delta_us":result["max_replay_delta_us"],"threshold":combined}))
if __name__=="__main__":
    main()

