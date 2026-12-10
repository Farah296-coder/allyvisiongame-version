import numpy as np,pandas as pd
from feature_extraction import extract_features,window_features,FEATURES

def main():
    c=[1.4,2,.9,1.5,.6,1.8];raw=pd.DataFrame([dict(zip(FEATURES[:6],c))|dict(PlayerID='test',SessionID='1',JumpID=i,Success=int(i%3!=0),TimeOnPlatform=(2. if i!=4 else np.nan)) for i in range(1,12)])
    f=extract_features(raw);assert len(f)==2;assert f.iloc[0].SuccessJumps==7;assert f.iloc[0].FailedJumps==3;assert f.iloc[0].AverageTimeOnPlatform==2
    assert window_features(c,[1]*9,[2]*9) is None;assert window_features(c,[1]*9+[np.nan],[2]*10) is None;assert window_features(c,[1]*10,[np.nan]*10)[-1]==2
    raw.loc[10,'PlatformWidthMin']=1.3;assert len(extract_features(raw))==1
    print('Feature extraction tests passed')
if __name__=='__main__':main()
