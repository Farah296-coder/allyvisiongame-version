"""Minimal standard ONNX protobuf writer for ReLU/softmax MLP, opset 13."""
import numpy as np
from pathlib import Path
def varint(n):
    out=bytearray()
    while n>=128: out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def vi(k,n):return varint(k<<3)+varint(int(n))
def bs(k,b):
    if isinstance(b,str):b=b.encode()
    return varint(k<<3|2)+varint(len(b))+b
def tensor(name,a):
    a=np.asarray(a,dtype='<f4');return b''.join(vi(1,d) for d in a.shape)+vi(2,1)+bs(8,name)+bs(9,a.tobytes())
def value(name,shape):
    dims=b''.join(bs(1,bs(2,d) if isinstance(d,str) else vi(1,d)) for d in shape)
    return bs(1,name)+bs(2,bs(1,vi(1,1)+bs(2,dims)))
def node(op,inputs,output):return b''.join(bs(1,x) for x in inputs)+bs(2,output)+bs(3,output)+bs(4,op)
def export_mlp(model,scaler,path):
    assert model.activation=='relu' and model.out_activation_=='softmax'
    nodes=[];initial=[];src='features';weights=[w.copy() for w in model.coefs_];biases=[b.copy() for b in model.intercepts_]
    weights[0]=weights[0]/scaler.scale_[:,None];biases[0]=biases[0]-scaler.mean_@weights[0]
    for i,(w,b) in enumerate(zip(weights,biases)):
        wn=f'W{i}';bn=f'B{i}';m=f'M{i}';z=f'Z{i}';initial.extend([tensor(wn,w),tensor(bn,b)])
        nodes.extend([node('MatMul',[src,wn],m),node('Add',[m,bn],z)])
        src=f'H{i}' if i<len(weights)-1 else 'probabilities';nodes.append(node('Relu' if i<len(weights)-1 else 'Softmax',[z],src))
    graph=b''.join(bs(1,n) for n in nodes)+bs(2,'AdaptiveDifficulty')+b''.join(bs(5,t) for t in initial)+bs(11,value('features',['N',9]))+bs(12,value('probabilities',['N',5]))
    Path(path).write_bytes(vi(1,8)+bs(2,'AdaptiveDifficulty Python')+bs(7,graph)+bs(8,vi(2,13)))
