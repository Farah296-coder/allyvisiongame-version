"""AI-only inference; always apply guarded recommendations before handing off to the game."""
from pathlib import Path
import numpy as np
from feature_extraction import validate_input,CONFIG
from policy import guard,level,direction
ROOT=Path(__file__).resolve().parent
NAMES=['Very Easy','Easy','Medium','Hard','Very Hard']
class Predictor:
 def __init__(self,model=ROOT/'AdaptiveDifficultyModel.onnx'):
  try:
   import onnxruntime as ort
  except ImportError:
   import cv2
   self.net=cv2.dnn.readNetFromONNX(str(model)); self.engine='OpenCV DNN'
  else:
   self.net=ort.InferenceSession(str(model),providers=['CPUExecutionProvider']); self.engine='ONNX Runtime'
 def raw(self,x):
  x=validate_input(x)
  if self.engine=='ONNX Runtime': p,c=self.net.run(['probabilities','next_configuration'],{'features':x})
  else:
   self.net.setInput(x); p,c=self.net.forward(['probabilities','next_configuration'])
  return np.asarray(p).reshape(-1,5),np.asarray(c).reshape(-1,6)
 def predict(self,x):
  x=validate_input(x); p,c=self.raw(x); g=guard(x,c); lv=level(g)
  return [dict(DifficultyLevel=int(l),DifficultyName=NAMES[l-1],ClassifierLevel=int(np.argmax(pr)+1),ClassProbabilities=pr.tolist(),Action={-1:'Ease',0:'Maintain',1:'Harder'}[int(di)],**dict(zip(CONFIG,row.tolist()))) for l,pr,di,row in zip(lv,p,direction(x),g)]
if __name__=='__main__':
 import json
 p=Predictor(); x=[[1.4,2,.9,1.5,.6,1.8,3,7,3.5],[1.4,2,.9,1.5,.6,1.8,6,4,2],[1.4,2,.9,1.5,.6,1.8,10,0,1.5]]; print(json.dumps(p.predict(x),indent=2))
