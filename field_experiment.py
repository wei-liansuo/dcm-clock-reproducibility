
"""Withhold archived ROS/SmartMesh elapsed-time residuals in public field logs."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from experiment import (
    DRAWS, FIXED_STEPS, Diffusion, Transformer, diffusion_schedule,
    generated_offsets, receive_probabilities, save, transformer_offset,
)

LOGGERS = ("usv1","usv2","usv3")
LENGTH = 64
RATES = (.3,.7)


def take_windows(csv_path):
    with csv_path.open(encoding="utf-8") as f:
        for logger, rows in groupby(csv.DictReader(f),key=lambda row:row["logger"]):
            data = np.array([(int(r["csv_line_id"]),int(r["ros_timestamp_ns"]),int(r["mesh_timestamp_ms"])) for r in rows])
            assert len(data) == 512
            divide = np.flatnonzero((np.diff(data[:,2])!=500)|(np.diff(data[:,1])<=0))+1
            blocks = [part[n:n+LENGTH] for part in np.split(data,divide)
                      for n in range(0,len(part)-LENGTH+1,LENGTH)]
            assert logger in LOGGERS and len(blocks)>2
            blocks = np.stack(blocks)
            baseline = blocks[0,0]
            sample_cycle = (blocks[:,:,2]-baseline[2])/500
            y = (blocks[:,:,1]-baseline[1]) / 1e3 - 1000*(blocks[:,:,2]-baseline[2])
            coeff = np.polyfit(sample_cycle[:2].ravel(),y[:2].ravel(),1)
            residual = y - np.polyval(coeff,sample_cycle)
            cal = residual[:2]
            scale = max(1.4826*np.median(np.abs(cal-np.median(cal))),1)
            q_floor = (.02*scale)**2
            r_var = max(np.mean(np.diff(cal,n=2,axis=1)**2)/6,q_floor)
            q_var = max(np.mean(np.diff(cal,axis=1)**2)-2*r_var,q_floor)
            yield logger, blocks[2:,:,0], residual[2:], {
                "calibration_block_row_ids":blocks[:2,:,0].tolist(),
                "scored_windows":int(len(blocks)-2),
                "background_us_intercept":float(coeff[1]),
                "background_us_per_mesh_cycle":float(coeff[0]),
                "cal_mad_scale_us":float(scale),
                "random_walk_q_us2":float(q_var),
                "random_walk_r_us2":float(r_var),
            }


def masks(count, rate, seed):
    rng = np.random.default_rng(seed)
    p = 1-rate
    _, p01,p11 = receive_probabilities(p,.7)
    u = rng.uniform(size=(count,LENGTH))
    gamma = np.empty_like(u,dtype=bool)
    gamma[:,0] = u[:,0] < p
    for i in range(1,LENGTH):
        gamma[:,i] = u[:,i] < np.where(gamma[:,i-1],p11,p01)
    return gamma


def interpolation(y, have):
    epochs = np.arange(LENGTH)
    if not have.any():
        return np.zeros_like(y)
    return np.interp(epochs,epochs[have],y[have])


def scalar_rts(y,mask,q,r,prior):
    mean,v,prior_v = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for i in range(LENGTH):
        base = mean[i-1] if i else 0.
        prior_v[i] = v[i-1]+q if i else prior
        gain = prior_v[i]/(prior_v[i]+r) if mask[i] else 0.
        mean[i] = base+gain*(y[i]-base)
        v[i] = (1-gain)*prior_v[i]
    for i in range(LENGTH-2,-1,-1):
        mean[i] += (v[i]/prior_v[i+1]) * (mean[i+1]-mean[i])
    return mean


def experiment(timestamps, weights, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = list(take_windows(timestamps))
    sch = diffusion_schedule(torch.device("cpu"))
    out.mkdir(parents=True,exist_ok=False)
    for trial in range(1,6):
        states = torch.load(weights/f"run_{trial}_weights.pt",map_location="cpu",weights_only=True)
        diffuse = Diffusion("full").eval()
        diffuse.load_state_dict(states["full"])
        tf = Transformer().eval()
        tf.load_state_dict(states["transformer"])
        results = []
        per_rate = {}
        for loss in RATES:
            y = np.concatenate([x[2] for x in data])
            n = len(y)
            gamma = masks(n,loss,np.random.SeedSequence([213020, trial, int(loss*10)]))
            center = np.array([np.median(line[have]) if have.any() else 0. for line,have in zip(y,gamma)])
            subtract_mean = y-center[:,None]
            scale = np.concatenate([np.full(len(x[2]),x[3]["cal_mad_scale_us"]) for x in data])
            q = np.concatenate([np.full(len(x[2]),x[3]["random_walk_q_us2"]) for x in data])
            r = np.concatenate([np.full(len(x[2]),x[3]["random_walk_r_us2"]) for x in data])
            position = np.broadcast_to(np.linspace(-1,1,LENGTH),gamma.shape)
            zero = np.zeros_like(y)
            condition = np.stack((np.where(gamma,subtract_mean/scale[:,None],0),gamma,position,zero,zero),axis=1)
            features = torch.from_numpy(condition.astype(np.float32))
            initial = torch.randn((n,DRAWS,2,LENGTH),generator=torch.Generator().manual_seed(288510+trial))
            pred_diff = generated_offsets(diffuse,features,initial,sch,np.full(n,FIXED_STEPS)).mean(axis=1,dtype=np.float64)
            pred_tf = transformer_offset(tf,features)
            linear = np.stack([interpolation(v,m) for v,m in zip(subtract_mean,gamma)])
            smooth = np.stack([scalar_rts(v,m,a,b,s**2) for v,m,a,b,s in zip(subtract_mean,gamma,q,r,scale)])
            predictions = {
                "linear":linear+center[:,None],"rw_rts":smooth+center[:,None],
                "transformer":pred_tf*scale[:,None]/100+center[:,None],
                "dcm":pred_diff*scale[:,None]/100+center[:,None],
            }
            held = ~gamma
            report = {
                name: {"rmse_ms":float(np.sqrt(np.mean((x[held]-y[held])**2))/1000),
                       "mae_ms":float(np.mean(np.abs(x[held]-y[held]))/1000)}
                for name,x in predictions.items()
            }
            per_rate[str(loss)] = report
            results.append(gamma)
            np.savez_compressed(
                out/f"trial_{trial}_loss_{int(loss*100)}.npz",
                target_proxy_us=y, retained=gamma, logger_index=np.repeat(np.arange(len(data)),[len(x[2]) for x in data]),
                csv_line=np.concatenate([x[1] for x in data]), **predictions,
            )
        save(out/f"trial_{trial}_scores.json",per_rate)
        print("OpenSwarm masking repeat",trial,"complete",flush=True)
    grouping = {}
    for loss in RATES:
        all_metrics = {}
        for trial in range(1,6):
            with np.load(out/f"trial_{trial}_loss_{int(loss*100)}.npz",allow_pickle=False) as z:
                withheld = ~z["retained"]
                for name in ("linear","rw_rts","transformer","dcm"):
                    error = (z[name]-z["target_proxy_us"])[withheld]/1000
                    all_metrics.setdefault(name+".rmse_ms",[]).append(float(np.sqrt(np.mean(error**2))))
                    all_metrics.setdefault(name+".mae_ms",[]).append(float(np.mean(np.abs(error))))
        grouping[str(loss)] = {k:{"mean":float(np.mean(v)),"sd":float(np.std(v,ddof=1)),"runs":v}
                                for k,v in all_metrics.items()}
    report = {"source_rows": {x[0]:x[3] for x in data},"windows":sum(len(x[2]) for x in data),
              "mask_repeats":5,"nominal_mesh_interval_ms":500,"metrics":grouping}
    save(out/"verified_field_summary.json",report)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timestamps",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    stats=experiment(a.timestamps,a.weights,a.output)
    for loss,row in stats["metrics"].items():
        print(loss,{key:round(value["mean"],3) for key,value in row.items() if key.endswith(".rmse_ms")})

