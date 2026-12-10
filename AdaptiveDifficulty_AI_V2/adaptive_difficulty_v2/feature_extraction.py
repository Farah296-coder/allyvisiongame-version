"""Causal feature extraction. A configuration change or new session resets the window."""
import numpy as np
import pandas as pd
import json
from pathlib import Path
FEATURES = ['PlatformWidthMin','PlatformWidthMax','VerticalDistanceMin','VerticalDistanceMax','HorizontalDistanceMin','HorizontalDistanceMax','SuccessJumps','FailedJumps','AverageTimeOnPlatform']
CONFIG = FEATURES[:6]
RANGES = [(0.5,3.0),(0.7,3.5),(0.1,2.3),(0.3,2.8),(0.0,1.8),(0.3,3.5),(0,10),(0,10),(0.1,15.0)]
# Prototype ranges, not verified physics limits.
TIME_FALLBACK = 2.0

def validate_config(values):
    a=np.asarray(values,dtype=float)
    if a.shape!=(6,) or not np.isfinite(a).all(): raise ValueError('Six finite configuration bounds required')
    if any(not lo<=v<=hi for v,(lo,hi) in zip(a,RANGES[:6])) or any(a[i]>a[i+1] for i in (0,2,4)):
        raise ValueError('Invalid configuration bounds; do not infer them from realized gaps')
    return a

def window_features(config, success, times, window=10, fallback=TIME_FALLBACK):
    """Latest window attempt slots; invalid outcomes do not become failures. None until full valid window."""
    if window<1: raise ValueError('window must be positive')
    a=validate_config(config); s=np.asarray(success,dtype=float)[-window:]; t=np.asarray(times,dtype=float)[-window:]
    if len(s)!=len(t): raise ValueError('Outcome and time lengths differ')
    if len(s)<window or not np.isin(s,[0,1]).all(): return None
    valid=t[np.isfinite(t)&(t>=0.1)&(t<=15)]
    mean=float(valid.mean()) if len(valid) else fallback
    return np.r_[a,s.sum(),len(s)-s.sum(),mean].astype(np.float32)

def extract_features(raw, window=10, *, allow_time_proxy=False, config_overrides=None):
    """Raw dataframe: PlayerID, SessionID, JumpID, Success, TimeOnPlatform and six config fields.
    Original CSV aliases are accepted, but missing bounds require explicit developer overrides.
    Invalid config rows reset history; duplicate attempt keys raise; first 9 attempts are skipped.
    Returns features plus audit identifiers, never future records.
    """
    df=raw.copy().rename(columns={k:v for k,v in {'MinVerticalGap':'VerticalDistanceMin','MaxVerticalGap':'VerticalDistanceMax','MaxHorizontalGap':'HorizontalDistanceMax'}.items() if v not in raw})
    for k,v in (config_overrides or {}).items():
        if k not in CONFIG: raise ValueError('Unknown configuration override: '+k)
        if k not in df: df[k]=v
    if 'TimeOnPlatform' not in df and allow_time_proxy and 'TimeBetweenJumps' in df: df['TimeOnPlatform']=df['TimeBetweenJumps']
    keys=['PlayerID','SessionID','JumpID']; required=keys+CONFIG+['Success','TimeOnPlatform']
    missing=[k for k in required if k not in df]
    if missing: raise ValueError('Missing required columns: '+', '.join(missing))
    if df[keys].isna().any().any(): raise ValueError('Missing attempt identifier')
    df['JumpID']=pd.to_numeric(df.JumpID,errors='raise')
    if df.duplicated(keys).any(): raise ValueError('Duplicate attempt identifiers')
    for c in CONFIG+['Success','TimeOnPlatform']: df[c]=pd.to_numeric(df[c],errors='coerce')
    rows=[]
    for (pid,sid),g in df.sort_values(keys).groupby(keys[:2],sort=False):
        prev=None; outcomes=[]; times=[]
        for r in g.itertuples(index=False):
            cfg=np.array([getattr(r,c) for c in CONFIG]);
            try: validate_config(cfg)
            except ValueError: prev=None; outcomes=[]; times=[]; continue
            if prev is None or not np.array_equal(prev,cfg): outcomes=[]; times=[]; prev=cfg
            outcomes.append(r.Success); times.append(r.TimeOnPlatform)
            outcomes=outcomes[-window:]; times=times[-window:]
            f=window_features(cfg,outcomes,times,window)
            if f is not None: rows.append(dict(zip(FEATURES,f))|dict(PlayerID=pid,SessionID=sid,JumpID=r.JumpID))
    return pd.DataFrame(rows,columns=keys+FEATURES)

def validate_input(x):
    a=np.asarray(x,dtype=np.float32)
    if a.ndim==1: a=a[None,:]
    if a.ndim!=2 or a.shape[1]!=9 or not np.isfinite(a).all(): raise ValueError('Expected finite [N,9] input')
    for row in a:
        # float32 tolerance at the prototype range boundaries
        validate_config(np.round(row[:6].astype(float),6))
        if not np.all(row[6:8]==np.floor(row[6:8])) or min(row[6:8])<0 or row[6:8].sum()!=10 or not 0.099999<=row[8]<=15: raise ValueError('Expected 10 valid attempts and time in [0.1,15]')
    return a
