from pathlib import Path
from onnx_export import vi,bs,tensor,value,node
def export(classifier,regressor,scaler,path):
 nodes=[]; initial=[]
 for prefix,model,out,soft in [('c',classifier,'probabilities',True),('r',regressor,'next_configuration',False)]:
  src='features'; weights=[w.copy() for w in model.coefs_]; biases=[b.copy() for b in model.intercepts_]; weights[0]/=scaler.scale_[:,None]; biases[0]-=scaler.mean_@weights[0]
  for i,(w,b) in enumerate(zip(weights,biases)):
   wn=f'{prefix}W{i}';bn=f'{prefix}B{i}';m=f'{prefix}M{i}';z=f'{prefix}Z{i}';initial.extend([tensor(wn,w),tensor(bn,b)]);nodes.append(node('MatMul',[src,wn],m)); last=i==len(weights)-1; nodes.append(node('Add',[m,bn],out if last and not soft else z));src=z
   if not last: src=f'{prefix}H{i}';nodes.append(node('Relu',[z],src))
   elif soft: nodes.append(node('Softmax',[z],out))
 graph=b''.join(bs(1,n) for n in nodes)+bs(2,'AdaptiveDifficultyV2')+b''.join(bs(5,t) for t in initial)+bs(11,value('features',['N',9]))+bs(12,value('probabilities',['N',5]))+bs(12,value('next_configuration',['N',6]))
 Path(path).write_bytes(vi(1,8)+bs(2,'AdaptiveDifficulty V2')+bs(7,graph)+bs(8,vi(2,13)))
