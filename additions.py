"""Score supplementary DiT and April arrays, and audit the mask-conditioned risks."""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
from rebuild_tables import LOSSES, FS, RUNS, HERE, interval, sign_p, rmse, write, describe
from sim_pair_reference import Settings, reference_model, filter_and_smooth


def static_cost():
    # Count dense multiply-accumulates for the learned linear maps and attention
    # products in experiment.Diffusion. Includes padded convolution taps. The
    # stride-2 transposed convolution is counted on the input grid before cropping.
    cond = dict(kernels=64*5*4*(3+7+15),qkvo=4*64*12*12,attention=2*64*64*12,
                radial=64*1*3*12,gate=64*2*1*3)
    forward=dict(time_mlp=2*32**2,input=64*19*16*3,enc_dec=2*(2*64*16*16*3 + 32*16),
              down=32*16*24*4,mid_cond=32*17*24,mid=2*32*24*24*3+32*24,
              up=32*24*16*4,merge=64*32*16,out=64*16*2*3)
    return dict(condition=cond,per_draw_step=forward,per_window=sum(cond.values())+8*20*sum(forward.values()),
                per_step=sum(forward.values()),condition_once=sum(cond.values()),fp32_weight_bytes=17138*4)


def mask_example():
    # Exact 64-cycle clock trajectory covariance for the observable offset.
    A,Q,P,r=reference_model(Settings())
    M=np.zeros((64,64,2,2))
    M[0,0]=P
    for j in range(1,64):
        M[j,j]=A@M[j-1,j-1]@A.T+Q
        M[j,:j]=A@M[j-1,:j]
        M[:j,j]=M[j,:j].transpose(0,2,1)
    offset=M[:,:,0,0]
    cases={"even_cycles_0_to_62":np.arange(0,64,2),"first_32":np.arange(32),
           "last_32":np.arange(32,64),"first_and_last_16":np.r_[0:16,48:64]}
    result={}
    def posterior(obs):
        return offset-offset[:,obs]@np.linalg.solve(offset[np.ix_(obs,obs)]+np.eye(len(obs))*r,offset[obs,:])
    for key,obs in cases.items():
        mask=np.isin(np.arange(64),obs)
        Pm=posterior(obs)
        rts=filter_and_smooth(np.zeros(64),mask,A,Q,P,r)[3][:,0,0]
        np.testing.assert_allclose(np.diag(Pm),rts,atol=1e-8,rtol=1e-10)
        # Evaluate each possible one-row addition and compare to conditioning afresh.
        errors=[]
        for j in np.flatnonzero(~mask):
            diff=np.trace(Pm)-np.trace(posterior(np.r_[obs,j]))
            reduction=np.sum(Pm[:,j]**2)/(r+Pm[j,j])
            errors.append(abs(diff-reduction))
        if max(errors)>1e-6: raise RuntimeError("Posterior trace check failed")
        result[key]={"root_risk_us":math.sqrt(np.mean(rts)), "max_trace_update_error_us2":float(max(errors))}
    return result


def report(src,out,scores,field):
    ext=HERE
    if (ext/'R2_SHA256SUMS').exists():
        for line in (ext/'R2_SHA256SUMS').read_text(encoding='utf-8').splitlines():
            h,name=line.split(maxsplit=1)
            if hashlib.sha256((ext/name).read_bytes()).hexdigest()!=h:
                raise ValueError("R2 input digest mismatch for "+name)
    protocol=json.loads(src.read("replacement_evidence/protocol.json"))
    groups=[(f,round(p*100),m) for f,p,m in protocol["groups"]]
    bygroup={key:[] for key in groups}
    excess={p:[] for p in LOSSES}
    extra={loss:[] for loss in (30,70)}
    heldcounts=[]
    for run in RUNS:
        a = src.arrays(f"replacement_evidence/run_{run}_outputs.npz")
        with np.load(ext/f"dit_evidence/dit_{run}.npz",allow_pickle=False) as f:
            y=f['offset_us']
        log=json.loads((ext/f'dit_evidence/dit_{run}.json').read_text(encoding='utf-8'))
        if log['seeds'] != json.loads(src.read(f'replacement_evidence/run_{run}_scores.json'))['seeds']:
            raise ValueError("Paired seed mismatch")
        if log['fit']['params']!=17758 or log['fit']['selected_epoch']!=1+int(np.argmin(log['fit']['val_loss'])):
            raise ValueError('checkpoint selection')
        for g,(f,p,m) in enumerate(groups):
            take=a['group']==g
            v=rmse(y[take],a['clock_state'][take,:,0])
            np.testing.assert_allclose(v, log['scores'][f'{f}_{p/100}_{m}']['rmse_us'],atol=1e-8)
            bygroup[f,p,m].append(v)
            if f=="gaussian":
                e=np.mean((a['full'][take]-a['rts'][take])**2)
                excess[p].append(e)
        for loss in extra:
            with np.load(ext/f'april_evidence/trial_{run}_loss_{loss}.npz',allow_pickle=False) as f:
                held=~f['retained']
                np.testing.assert_equal(held.shape,(15,64))
                np.testing.assert_array_equal(f['logger_index'],np.repeat(np.arange(3),5))
                np.testing.assert_array_equal(f['csv_line'],np.tile(np.arange(130,450).reshape(5,64),(3,1)))
                heldcounts.append((run,loss,int(held.sum())))
                row=[rmse(f[m][held],f['target_proxy_us'][held])/1000 for m in ("linear","rw_rts","transformer","dcm")]
                extra[loss].append(row)
        rec=json.loads((ext/'april_evidence/verified_field_summary.json').read_text(encoding='utf-8'))
        for loss in extra:
            for i,m in enumerate(("linear","rw_rts","transformer","dcm")):
                np.testing.assert_allclose(extra[loss][-1][i],rec["metrics"][str(loss/100)][m+".rmse_ms"]["runs"][run-1],atol=1e-10)
    comparisons=[]
    rows=[]
    t3=[]
    for group,vals in bygroup.items():
        a=scores[group]
        a["dit"]=y=np.asarray(vals)
        f,p,m=group
        d=a["full"]-y
        comparisons.append([f,p,m,*vals,*d,*interval(d),sign_p(d)])
        if m=="markov":
            t3.append([f.title(),f"{p}%"]+[describe(a[k]) for k in ("kf","rts","robust_rts","transformer","full","dit")])
    write(out/'DiT_paired.csv',['Scenario','Loss (%)','Mask',*[f"DiT {i}" for i in RUNS],
          *[f"DCM minus DiT {i}" for i in RUNS],'Mean (us)','95% low (us)','95% high (us)','Sign p'],comparisons)
    write(out/'Table_3.csv',['Case','Loss','KF','RTS','Robust RTS','Transformer','DCM-Clock','DiT'],t3)
    for month,data in [('March',field),('April',extra)]:
        for rate, values in data.items():
            rows.append([month,f'{rate}%']+[describe(x,3) for x in np.asarray(values).T])
    write(out/'Table_9.csv',['Trial','Loss','Linear interpolation','Random-walk RTS','Transformer','DCM-Clock'],rows)
    write(out/'April_hidden_rows.csv',['Repeat','Target loss (%)','Hidden rows'],heldcounts)
    write(out/'Gaussian_excess.csv',['Loss (%)',*[f'Mean square DCM minus RTS, run {r} (us^2)' for r in RUNS],
                                    'Mean conditional excess (us^2)'],[[k,*v,np.mean(v)] for k,v in excess.items()])
    pack=dict(mask_cases=mask_example(),cost=static_cost(),excess={k:np.mean(v) for k,v in excess.items()})
    (out/'Analytic_checks.json').write_text(json.dumps(pack,indent=2)+'\n',encoding='utf-8')
    print('Checked paired DiT predictions and April logger residuals. Conditional excess in us^2:',pack['excess'])
