"""Time-domain adaptation of DiT for the DCM-Clock paired benchmark.
Reference design: Peebles and Xie (ICCV 2023), doi:10.1109/ICCV51070.2023.00387.
This small reimplementation uses one clock cycle per token, no latent codec,
and the exact training and DDIM functions of the archived experiment.
"""
import argparse
import json
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import platform
import numpy as np
import torch
from torch import nn
import experiment as ex


def modulate(y, shift, scale):
    return y * (1 + scale[:, None, :]) + shift[:, None, :]


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(approximate='tanh'), nn.Linear(4*width, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 6*width))

    def forward(self, y, t):
        u, v, a, r, s, b = self.ada(t).chunk(6, dim=-1)
        q = modulate(self.norm1(y), u, v)
        y = y + a[:,None,:] * self.attention(q, q, q, need_weights=False)[0]
        return y + b[:,None,:] * self.ff(modulate(self.norm2(y), r, s))


class ClockDiT(nn.Module):
    def __init__(self, mode="clock_dit"):
        super().__init__()
        if mode != "clock_dit":
            raise ValueError(mode)
        d = 20
        self.register_buffer("freq",torch.exp(-math.log(10000) * torch.arange(16)/16))
        self.time = nn.Sequential(nn.Linear(32,32), nn.SiLU(), nn.Linear(32,d))
        self.embed = nn.Linear(7,d)
        self.layers = nn.ModuleList([Block(d) for _ in range(2)])
        self.end = nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.af = nn.Sequential(nn.SiLU(), nn.Linear(d,2*d))
        self.head = nn.Linear(d,2)
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in [b.ada[-1] for b in self.layers] + [self.af[-1],self.head]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def condition(self,x,intervention="none"):
        if intervention!="none": raise ValueError(intervention)
        return x

    def forward(self,noisy,step,conditioned):
        phase = step[:,None]*self.freq[None]
        t = self.time(torch.cat([phase.sin(),phase.cos()],dim=-1))
        y = self.embed(torch.cat([noisy,conditioned],dim=1).transpose(1,2))
        for block in self.layers:
            y = block(y,t)
        shift,scale = self.af(t).chunk(2,dim=-1)
        return self.head(modulate(self.end(y),shift,scale)).transpose(1,2)


def trial(run, root, out, replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("starting",run,flush=True)
    report = json.loads((root/f"run_{run}_scores.json").read_text(encoding="utf-8"))
    p = json.loads((root/"protocol.json").read_text(encoding="utf-8"))
    config = p["arguments"]
    seeds = report['seeds']
    schedule = ex.diffusion_schedule(torch.device("cpu"))
    test = ex.cohort(config['test'],seeds['test'],ex.GROUPS)
    with np.load(root/f"run_{run}_outputs.npz",allow_pickle=False) as saved:
        for name,values in [('clock_state',test.states),('received',test.received),
                            ('range_m',test.range_m),('radial_velocity_m_s',test.speed_m_s),
                            ('seen_readings_us',np.where(test.received,test.readings,0)),('group',test.group)]:
            np.testing.assert_allclose(saved[name],values,atol=1e-9,rtol=1e-12)
    state = out/f"dit_{run}.pt"
    if replay:
        net = ClockDiT().eval()
        net.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
    else:
        tr = ex.cohort(config['train'],seeds['train'],ex.PRIMARY)
        val = ex.cohort(config['validation'],seeds['validation'],ex.PRIMARY)
        # Provide the network class to the unchanged R1 training loop in this worker.
        previous = ex.Diffusion
        try:
            ex.Diffusion = ClockDiT
            net, log = ex.fit('clock_dit',tr,val,seeds['model'],config['epochs'],schedule)
        finally:
            ex.Diffusion = previous
        torch.save(net.state_dict(),state)
        print("fitted",run,log['params'],log['selected_epoch'],flush=True)
    feature=torch.from_numpy(test.model_arrays()[0])
    initial=torch.randn((len(feature),ex.DRAWS,2,ex.SETTINGS.cycles),generator=torch.Generator().manual_seed(seeds['draws']))
    pred=ex.generated_offsets(net,feature,initial,schedule,np.full(len(feature),ex.FIXED_STEPS)).mean(axis=1,dtype=np.float64)
    if not np.isfinite(pred).all(): raise ValueError("nonfinite")
    if replay:
        with np.load(out/f"dit_{run}.npz",allow_pickle=False) as f:
            np.testing.assert_allclose(pred,f['offset_us'],atol=1e-5,rtol=1e-6)
            print('maximum replay difference (us)',run,np.max(np.abs(pred-f['offset_us'])),flush=True)
    else:
        np.savez_compressed(out/f"dit_{run}.npz",offset_us=pred)
        scores={f"{fam}_{loss}_{mask}":ex.point_scores(pred[test.group==g],test.states[test.group==g,:,0])
                for g,(fam,loss,mask) in enumerate(ex.GROUPS)}
        ex.save(out/f"dit_{run}.json",dict(run=run,fit=log,seeds=seeds,scores=scores,
            python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device="cpu",threads=1))
    print("finished",run,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=Path("replacement_evidence"))
    cli.add_argument('--out',type=Path,default=Path('dit_refit'))
    cli.add_argument('--replay',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    args = cli.parse_args()
    if not args.replay: args.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(trial,r,args.source,args.out,args.replay) for r in range(1,6)]
        for job in jobs: job.result()
