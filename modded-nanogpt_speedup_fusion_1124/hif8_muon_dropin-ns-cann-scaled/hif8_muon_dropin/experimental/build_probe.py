"""Experimental CPU metadata compilation only; no NPU numerical acceptance."""
import argparse,hashlib,importlib,json,os,sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--target',choices=['a5','a5pr'],required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
import torch,torch_npu
import hif8_muon_dropin
pkg=Path(hif8_muon_dropin.__file__).resolve().parent
sys.path.insert(0,str(pkg/'_vendor'))
os.environ['_HIF8_MUON_COMPILE_TARGET']=a.target
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
os.environ.setdefault('MAX_JOBS','2')
api=importlib.import_module('easyasc.'+a.target)
import easyasc.directlaunch as directlaunch
from hif8_muon_dropin.kernels.muon_producer import momentum_easyasc_producer
from hif8_muon_dropin.kernels.muon_fp32 import momentum_easyasc_fp32_producer
from lut_proto import momentum_easyasc_lut_producer,inverse_reference,inverse_lookup
from hif8_muon_dropin.build import cann_root,identity
out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
directlaunch.MODULE_NAME='hif8_inverse_lut_probe_'+a.target
m=api.DirectLaunchManager(out_dir=str(out),cann_path=str(cann_root()))
m.old=api.OpExec(momentum_easyasc_producer)
m.fp32=api.OpExec(momentum_easyasc_fp32_producer)
m.lut=api.OpExec(momentum_easyasc_lut_producer)
m.reference=api.OpExec(inverse_reference)
m.lookup=api.OpExec(inverse_lookup)
rows=257
q=torch.empty((rows,128),dtype=torch.uint8)
s=torch.empty((1,rows),dtype=torch.float32)
g=torch.empty((rows,128),dtype=torch.float32)
y=torch.empty((rows,128),dtype=torch.bfloat16)
lut=torch.empty((1,32768),dtype=torch.float32)
bind={0:[0,-1],1:[-1,0],2:[0,-1],3:[0,-1],4:[-1,0],5:[0,-1]}
m.old(q,s,g,q,s,y,rows,.95,15.0,shape_bindings=bind)
m.fp32(g,g,g,y,rows,.95,shape_bindings={0:[0,-1],1:[0,-1],2:[0,-1],3:[0,-1]})
m.lut(q,s,g,lut,q,s,y,rows,.95,15.0,16,shape_bindings={0:[0,-1],1:[-1,0],2:[0,-1],3:[-1,-1],4:[0,-1],5:[-1,0],6:[0,-1]})
m.reference(lut,lut,32768,shape_bindings={0:[-1,0],1:[-1,0]})
m.lookup(lut,lut,lut,32768,16,shape_bindings={0:[-1,0],1:[-1,-1],2:[-1,0]})
m.compile()
source=Path(__file__).parent/'lut_proto.py'
lib=next(out.glob(directlaunch.MODULE_NAME+'*.so'))
record={'scope':'build only; NPU not run; LUT index units and exactness unvalidated','identity':identity(target=a.target),'prototype_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'library':str(lib),'library_sha256':hashlib.sha256(lib.read_bytes()).hexdigest()}
(out/'probe_build.json').write_text(json.dumps(record,indent=2)+'\n')
print('PROTOTYPE_BUILD_ONLY',out)
