"""Train grouped models and export standard-operator MLP."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
from xgboost import XGBClassifier
from feature_extraction import FEATURES
from export_v2 import export
from policy import TARGETS,guard,level
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
LABELS=np.arange(5)
def metrics(y,p):
    return dict(accuracy=accuracy_score(y,p),precision_macro=precision_score(y,p,average='macro',zero_division=0),recall_macro=recall_score(y,p,average='macro',zero_division=0),f1_macro=f1_score(y,p,average='macro',zero_division=0),confusion_matrix=confusion_matrix(y,p,labels=LABELS).tolist(),per_class=classification_report(y,p,labels=LABELS,target_names=['1','2','3','4','5'],output_dict=True,zero_division=0),mean_absolute_level_error=float(np.mean(abs(y-p))))
def split(d):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42).split(d,groups=d.PlayerID))
    v,t=next(GroupShuffleSplit(n_splits=1,test_size=.50,random_state=43).split(d.iloc[b],groups=d.iloc[b].PlayerID));return a,b[v],b[t]
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',default='AdaptiveDifficultyDataset.csv');p.add_argument('--output-dir',default='.');args=p.parse_args();out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.dataset);x=d[FEATURES].to_numpy(np.float32);y=d.DifficultyLevel.to_numpy(int)-1;a,v,t=split(d)
    sets=[set(d.PlayerID.iloc[i]) for i in (a,v,t)];assert not any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    sc=StandardScaler().fit(x[a]);z=sc.transform(x);joblib.dump(sc,out/'scaler.pkl');(out/'scaler.json').write_text(json.dumps(dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),feature_order=FEATURES),indent=2))
    models={'Random Forest':RandomForestClassifier(n_estimators=45,max_depth=14,min_samples_leaf=3,n_jobs=4,random_state=42),'XGBoost':XGBClassifier(n_estimators=90,max_depth=5,learning_rate=.09,subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=42,objective='multi:softprob',eval_metric='mlogloss'),'Neural Network':MLPClassifier(hidden_layer_sizes=(64,64),activation='relu',max_iter=35,batch_size=256,random_state=42,tol=1e-5,n_iter_no_change=12)}
    results={};fitted={}
    for name,m in models.items():
        start=time.monotonic();m.fit(z[a],y[a]);fitted[name]=m;results[name]={'validation':metrics(y[v],m.predict(z[v])),'fit_seconds':time.monotonic()-start};print(name,'validation F1',results[name]['validation']['f1_macro'],flush=True)
    best=max(results,key=lambda n:results[n]['validation']['f1_macro']);chosen='Neural Network'
    reason=f'Neural network uses standard MatMul/Add/Relu/Softmax; validation best: {best}; macro-F1 difference {results[best]["validation"]["f1_macro"]-results[chosen]["validation"]["f1_macro"]:.6f}. Unity operator portability prioritized over tree ensemble operators.'
    for name,m in fitted.items():results[name]['test']=metrics(y[t],m.predict(z[t]))
    model=fitted[chosen]; target=d[TARGETS].to_numpy(np.float32); reg=MLPRegressor(hidden_layer_sizes=(64,64),max_iter=45,batch_size=256,random_state=42,tol=1e-6,n_iter_no_change=10); reg.fit(z[a],target[a]); joblib.dump(dict(classifier=model,regressor=reg),out/'model.pkl');export(model,reg,sc,out/'AdaptiveDifficultyModel.onnx')
    report=dict(selection=chosen,selection_reason=reason,validation_best=best,split={k:{'rows':len(i),'players':int(d.PlayerID.iloc[i].nunique())} for k,i in [('train',a),('validation',v),('test',t)]},models=results)
    def rm(y,p): return dict(mae=mean_absolute_error(y,p),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=r2_score(y,p),per_feature_mae=dict(zip(TARGETS,mean_absolute_error(y,p,multioutput='raw_values').tolist())))
    report['regression']={k:{'raw':rm(target[i],reg.predict(z[i])),'guarded':rm(target[i],guard(x[i],reg.predict(z[i]))),'no_change_baseline':rm(target[i],x[i,:6])} for k,i in [('validation',v),('test',t)]}; report['final_geometry_level']=metrics(y[t],level(guard(x[t],reg.predict(z[t])))-1); report['head_geometry_agreement']=float(np.mean(model.predict(z[t])==level(guard(x[t],reg.predict(z[t])))-1))
    (out/'evaluation_results.json').write_text(json.dumps(report,indent=2));d.iloc[t][['PlayerID','SessionID','WindowID']+FEATURES+['DifficultyLevel']+TARGETS].to_csv(out/'heldout_test.csv',index=False)
    samples=x[t[:100]].tolist();probs=model.predict_proba(z[t[:100]]).tolist();(out/'inference_fixtures.json').write_text(json.dumps(dict(inputs=samples,expected_probabilities=probs,expected_configuration=reg.predict(z[t[:100]]).tolist()),indent=2))
    meta=dict(model=chosen,selection_reason=reason,opset=13,ir_version=8,input={'name':'features','shape':['N',9],'dtype':'float32','scale':'raw; standardization folded into first layer'},output={'name':'probabilities','shape':['N',5],'dtype':'float32','decode':'argmax across columns + 1'},feature_order=FEATURES,labels={str(i+1):s for i,s in enumerate(['Very Easy','Easy','Medium','Hard','Very Hard'])},architecture=[9,64,64,5],window=10,synthetic_only=True,sample_input=samples[0],sample_expected_probabilities=probs[0],sample_expected_level=int(np.argmax(probs[0])+1))
    meta['outputs']=[meta.pop('output'),dict(name='next_configuration',shape=['N',6],dtype='float32',order=TARGETS,postprocessing='Required: policy.guard, then policy.level for final consistent class')]; meta['sample_expected_configuration']=reg.predict(z[t[:1]])[0].tolist(); meta['sample_guarded_configuration']=guard(x[t[:1]],reg.predict(z[t[:1]]))[0].tolist(); meta['architecture']={'classifier':[9,64,64,5],'regressor':[9,64,64,6]};
    (out/'model_metadata.json').write_text(json.dumps(meta,indent=2));print(reason,flush=True)
if __name__=='__main__':main()
