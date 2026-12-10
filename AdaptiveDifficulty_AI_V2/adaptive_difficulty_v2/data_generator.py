"""Generate causal synthetic decision windows; no real player claims."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from feature_extraction import FEATURES
from policy import EASY,HARD,LO,HI,TARGETS,teacher,level
PROFILES=['Beginner','Intermediate','Advanced','Improving','Inconsistent','Declining']
RULE={'exploration_probability':0.20}

def generate(players=800,windows=100,seed=42):
    rng=np.random.default_rng(seed); ids=np.arange(players); profiles=ids%6
    base=np.array([1.2,2.8,4.4,1.0,2.8,4.5])[profiles]+rng.normal(0,.50,players)
    def random_config(n): return np.clip(EASY+rng.uniform(0,1,(n,1))*(HARD-EASY)+rng.uniform(-.12,.12,(n,6)),LO,HI)
    cfg=random_config(players); historic=np.full(players,.65); cumulative=np.zeros(players); frames=[]
    for w in range(windows):
        progress=w/max(windows-1,1)
        skill=base+np.where(profiles==3,3.6*progress,0)-np.where(profiles==5,3.4*progress,0)+np.where(profiles==4,rng.normal(0,1.2,players),rng.normal(0,.22,players))
        current=level(cfg)
        # Actual sampled platforms within each bound; higher gaps/narrow widths increase demand.
        widths=rng.uniform(cfg[:,0,None],cfg[:,1,None],(players,10)); vg=rng.uniform(cfg[:,2,None],cfg[:,3,None],(players,10)); hg=rng.uniform(cfg[:,4,None],cfg[:,5,None],(players,10))
        demand=1.6*(2.6-widths)+.9*vg+1.05*hg-0.8
        effort=skill[:,None]-demand+rng.normal(0,.35,(players,10))
        p=1/(1+np.exp(-(1.15*effort+1.05)))
        outcomes=rng.random((players,10))<p
        # Dwell time is correlated with task demand and player skill; failures usually take longer.
        dwell=np.clip(1.2+.40*np.maximum(0,-effort)+.28*(~outcomes)+rng.lognormal(-1.3,.55,(players,10)),.1,15)
        successes=outcomes.sum(1); average=dwell.mean(1); trend=outcomes[:,5:].mean(1)-outcomes[:,:5].mean(1)
        x=np.c_[cfg,successes,10-successes,average]; nxt=teacher(x,trend,historic); label=level(nxt)
        # Training data includes non-feature audit IDs, not profile/latent skill as predictors.
        f=pd.DataFrame(np.c_[cfg,successes,10-successes,average],columns=FEATURES)
        f['SuccessJumps']=successes;f['FailedJumps']=10-successes
        f.insert(0,'WindowID',w);f.insert(0,'SessionID',[f'S{i:04d}_{w//20:02d}' for i in ids]);f.insert(0,'PlayerID',[f'P{i:04d}' for i in ids]);f.insert(3,'PlayerProfile',np.array(PROFILES)[profiles]);f['CurrentDifficulty']=current; f['DifficultyLevel']=label; f[TARGETS]=nxt
        frames.append(f)
        cumulative+=successes;historic=cumulative/(10*(w+1))
        explore=rng.random(players)<RULE['exploration_probability']; cfg=np.where(explore[:,None],random_config(players),nxt)
    return pd.concat(frames,ignore_index=True).sort_values(['PlayerID','WindowID']).reset_index(drop=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--players',type=int,default=800);p.add_argument('--windows',type=int,default=100);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',default='AdaptiveDifficultyDataset.csv');a=p.parse_args();d=generate(a.players,a.windows,a.seed);d.to_csv(a.output,index=False,float_format='%.6f');print(d.shape);print(d.DifficultyLevel.value_counts().sort_index())
