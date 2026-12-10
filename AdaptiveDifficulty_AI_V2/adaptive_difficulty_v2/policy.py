import numpy as np
from feature_extraction import RANGES,CONFIG
LO=np.array([a for a,b in RANGES[:6]]); HI=np.array([b for a,b in RANGES[:6]])
EASY=np.array([2.2,3.,.3,.7,.1,.7]); HARD=np.array([.65,1.05,1.7,2.5,1.4,3.1]); SIGN=np.sign(HARD-EASY)
STEP=np.array([.26,.30,.20,.26,.23,.33]); TARGETS=['Next'+c for c in CONFIG]
def level(c):
 return np.clip(np.floor(np.mean((np.asarray(c)-EASY)/(HARD-EASY),axis=-1)*4+1.5),1,5).astype(int)
def score(x): return x[...,6]/10-.065*np.clip(x[...,8]-2,-1,4)
def direction(x):
 s=score(x); return np.where(s>=.79,1,np.where(s<=.48,-1,0))
def guard(x,pred):
 x=np.atleast_2d(np.asarray(x,dtype=float)); pred=np.atleast_2d(np.asarray(pred,dtype=float)); c=x[:,:6]; d=direction(x)[:,None]*SIGN
 if not np.isfinite(pred).all(): raise ValueError('Nonfinite model output')
 y=np.clip(c+d*np.clip(d*(pred-c),0,STEP),LO,HI)
 for i in (0,2,4):
  bad=y[:,i]>y[:,i+1]; increasing=d[:,i]>0
  y[:,i]=np.where(bad & increasing,y[:,i+1],y[:,i]); y[:,i+1]=np.where(bad & ~increasing,y[:,i],y[:,i+1])
 return y
def teacher(x,trend,history):
 s=score(x); d=direction(x); mag=np.where(d>0,.28+1.8*np.maximum(s-.79,0),.28+1.3*np.maximum(.48-s,0)); mag=np.clip(mag+.13*d*trend+.12*d*(history-.65),.18,1.)
 pace=np.clip((x[:,8]-1.5)/3,0,1); fail=x[:,7]/10
 weights=np.stack([.70+.30*fail,.75+.25*fail,.85-.25*pace,.90-.22*pace,.65+.35*pace,.70+.30*pace],axis=1)
 weights[:,4:]=np.where((d>0)[:,None],1-.40*pace[:,None],weights[:,4:]); weights[:,2:4]=np.where((d<0)[:,None],.7+.3*pace[:,None],weights[:,2:4]); return guard(x,x[:,:6]+d[:,None]*SIGN*STEP*mag[:,None]*weights)
