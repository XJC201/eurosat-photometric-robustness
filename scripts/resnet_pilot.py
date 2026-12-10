"""Reproducible ResNet-18 pilot using pinned public Hugging Face weights.

Uses a stratified subset of training/validation only. Never loads test images.
The architecture implements the standard 2-2-2-2 BasicBlock ResNet-18 [He 2016]
and verifies compatibility by strictly loading all 1000-class pretrained tensors.
No torchvision dependency is required for this local pilot.
"""
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import io
import json
import os
import platform
import threading
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import psutil
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
MEAN = torch.tensor([.485,.456,.406])[:,None,None]
STD = torch.tensor([.229,.224,.225])[:,None,None]
MODEL_DIR = ROOT/'data/models/resnet18.tv_in1k'

def photometric(image, brightness=1.0, saturation=1.0):
    """Same Pillow backend and fixed operation order for training/evaluation."""
    out = ImageEnhance.Brightness(image).enhance(float(brightness))
    return ImageEnhance.Color(out).enhance(float(saturation))

class BasicBlock(nn.Module):
    expansion=1
    def __init__(self,inplanes,planes,stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(inplanes,planes,3,stride=stride,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(planes)
        self.relu=nn.ReLU(inplace=True)
        self.conv2=nn.Conv2d(planes,planes,3,padding=1,bias=False)
        self.bn2=nn.BatchNorm2d(planes)
        self.downsample=None
        if stride!=1 or inplanes!=planes:
            self.downsample=nn.Sequential(nn.Conv2d(inplanes,planes,1,stride=stride,bias=False),nn.BatchNorm2d(planes))
    def forward(self,x):
        identity=x
        out=self.relu(self.bn1(self.conv1(x)))
        out=self.bn2(self.conv2(out))
        if self.downsample is not None: identity=self.downsample(x)
        return self.relu(out+identity)

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,64,7,stride=2,padding=3,bias=False)
        self.bn1=nn.BatchNorm2d(64)
        self.relu=nn.ReLU(inplace=True)
        self.maxpool=nn.MaxPool2d(3,stride=2,padding=1)
        self.layer1=nn.Sequential(BasicBlock(64,64),BasicBlock(64,64))
        self.layer2=nn.Sequential(BasicBlock(64,128,2),BasicBlock(128,128))
        self.layer3=nn.Sequential(BasicBlock(128,256,2),BasicBlock(256,256))
        self.layer4=nn.Sequential(BasicBlock(256,512,2),BasicBlock(512,512))
        self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        self.fc=nn.Linear(512,1000)
    def forward(self,x):
        x=self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x=self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x),1))

def pretrained_model(seed=507):
    torch.manual_seed(seed)
    model=ResNet18()
    weights=torch.load(MODEL_DIR/'pytorch_model.bin',map_location='cpu',weights_only=True)
    model.load_state_dict(weights,strict=True)
    model.fc=nn.Linear(512,10)
    return model

def set_regime(model,regime):
    for parameter in model.parameters(): parameter.requires_grad_(True)
    if regime=='partial':
        for part in [model.conv1,model.bn1,model.layer1,model.layer2,model.layer3]:
            for parameter in part.parameters(): parameter.requires_grad_(False)

def training_mode(model,regime):
    model.train()
    if regime=='partial':
        # Disabling gradients alone does not freeze running BN statistics.
        for part in [model.conv1,model.bn1,model.layer1,model.layer2,model.layer3]: part.eval()

class PeakRSS:
    """Peak process resident memory sampled every 10 ms; includes model/data."""
    def __enter__(self):
        self.process=psutil.Process()
        self.peak=self.process.memory_info().rss
        self.stop=threading.Event()
        def poll():
            while not self.stop.wait(.01): self.peak=max(self.peak,self.process.memory_info().rss)
        self.worker=threading.Thread(target=poll,daemon=True);self.worker.start()
        return self
    def __exit__(self,*args):
        self.peak=max(self.peak,self.process.memory_info().rss)
        self.stop.set();self.worker.join()
    @property
    def gib(self): return self.peak/(1024**3)

class EuroSATSubset(Dataset):
    def __init__(self,frame,brightness=1.0,saturation=1.0,augment=False,seed=507):
        self.images=[]
        self.labels=frame.label.to_numpy(dtype=np.int64)
        self.ids=frame.image_id.to_numpy()
        self.brightness=brightness;self.saturation=saturation;self.augment=augment
        self.rng=np.random.default_rng(seed)
        for record in frame.image:
            with Image.open(io.BytesIO(record['bytes'])) as im: self.images.append(im.convert('RGB').copy())
    def __len__(self): return len(self.labels)
    def __getitem__(self,index):
        b,s=self.brightness,self.saturation
        if self.augment: b,s=self.rng.uniform(.75,1.25),self.rng.uniform(.5,1.5)
        im=photometric(self.images[index],b,s).resize((224,224),Image.Resampling.BILINEAR)
        a=np.array(im,dtype=np.float32)/255.
        x=torch.from_numpy(a).permute(2,0,1).contiguous()
        return (x-MEAN)/STD,int(self.labels[index])

def stratified_subset(frame,per_class,seed):
    rng=np.random.default_rng(seed)
    indices=[]
    for label in sorted(frame.label.unique()):
        candidates=np.flatnonzero(frame.label.to_numpy()==label)
        indices.extend(rng.choice(candidates,size=min(per_class,len(candidates)),replace=False).tolist())
    return frame.iloc[indices].reset_index(drop=True)

def evaluate(model,dataset,batch_size):
    model.eval();pred=[];truth=[]
    with torch.inference_mode():
        for x,y in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
            pred.extend(model(x).argmax(1).tolist());truth.extend(y.tolist())
    return {'accuracy':float(accuracy_score(truth,pred)),
            'macro_f1':float(f1_score(truth,pred,average='macro'))},pred

def clipping(frame):
    totals=[]
    for b in [1.25,1.5]:
        high=existing=newly=channels=0
        for raw in frame.image:
            with Image.open(io.BytesIO(raw['bytes'])) as im: x=np.asarray(im.convert('RGB'),dtype=np.float32)
            high+=int((x*b>255).sum());existing+=int((x==255).sum())
            newly+=int(((x<255)&(x*b>255)).sum());channels+=x.size
        totals.append({'brightness':b,'raw_over_range_channel_fraction':high/channels,
                       'original_255_channel_fraction':existing/channels,
                       'newly_over_range_channel_fraction':newly/channels,
                       'split':'validation','n_images':len(frame)})
    return totals

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--benchmark-only',action='store_true')
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--train-per-class',type=int,default=200)
    parser.add_argument('--val-per-class',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--regime',choices=['full','partial'],default='full')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(507);np.random.seed(507)
    root=ROOT/'analysis/cnn_pilot';root.mkdir(parents=True,exist_ok=True)
    frame_train=pd.read_parquet(ROOT/'data/eurosat/train-00000-of-00001.parquet')
    frame_val=pd.read_parquet(ROOT/'data/eurosat/validation-00000-of-00001.parquet')
    train=stratified_subset(frame_train,args.train_per_class,507)
    val=stratified_subset(frame_val,args.val_per_class,508)
    (root/'subset_ids.json').write_text(json.dumps({'train':train.image_id.tolist(),'validation':val.image_id.tolist()},indent=2))
    dataset=EuroSATSubset(train)
    batch=next(iter(DataLoader(dataset,batch_size=args.batch_size,shuffle=False)))
    weights_hash=hashlib.sha256((MODEL_DIR/'pytorch_model.bin').read_bytes()).hexdigest()
    result={'device':'CPU','cpu_model':platform.processor(),'platform':platform.platform(),
            'machine':platform.machine(),'logical_cpu_count':os.cpu_count(),
            'torch_version':torch.__version__,'threads':args.threads,'mps_available':torch.backends.mps.is_available(),
            'model':'timm/resnet18.tv_in1k','model_revision':json.loads((MODEL_DIR/'metadata.json').read_text())['sha'],
            'weights_sha256':weights_hash,'strict_pretrained_load':True,
            'n_train':len(train),'n_validation':len(val),'subset_seed_train':507,'subset_seed_validation':508,
            'train_per_class':args.train_per_class,'validation_per_class':args.val_per_class,
            'test_images_loaded':False,'batch_size':args.batch_size,'input_size':[224,224],
            'benchmark':[],'epochs':[],'pilot_conditions':[],'regime':args.regime}
    criterion=nn.CrossEntropyLoss()
    for regime in ['partial','full']:
        model=pretrained_model();set_regime(model,regime);training_mode(model,regime)
        optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=1e-4)
        x,y=batch
        # One warm-up update followed by three measured full optimization steps.
        optimizer.zero_grad(set_to_none=True);criterion(model(x),y).backward();optimizer.step()
        with PeakRSS() as memory:
            start=time.perf_counter()
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True);criterion(model(x),y).backward();optimizer.step()
            elapsed=time.perf_counter()-start
        row={'regime':regime,'steps':3,'batch_size':len(y),'mean_step_seconds':elapsed/3,
             'peak_process_rss_gib':memory.gib,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
        result['benchmark'].append(row);print('BENCHMARK',json.dumps(row),flush=True)
        del model,optimizer;gc.collect()
    (root/'benchmark.json').write_text(json.dumps(result,indent=2))
    if args.benchmark_only: return
    # Fresh pretrained weights: benchmark optimizer updates do not enter pilot.
    model=pretrained_model();set_regime(model,args.regime)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    generator=torch.Generator().manual_seed(507)
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0)
    vdataset=EuroSATSubset(val)
    best=-1.;best_state=None
    for epoch in range(args.epochs):
        training_mode(model,args.regime);loss_sum=0.;n=0
        with PeakRSS() as memory:
            start=time.perf_counter()
            for step,(x,y) in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(model(x),y);loss.backward();optimizer.step()
                loss_sum+=loss.item()*len(y);n+=len(y)
                if (step+1)%20==0: print('PROGRESS',epoch+1,step+1,'/',len(loader),flush=True)
            train_seconds=time.perf_counter()-start
            start=time.perf_counter();metrics,_=evaluate(model,vdataset,args.batch_size)
            validation_seconds=time.perf_counter()-start
        row={'epoch':epoch+1,'train_seconds':train_seconds,'validation_seconds':validation_seconds,
             'peak_process_rss_gib':memory.gib,'train_loss':loss_sum/n,**metrics}
        result['epochs'].append(row);print('EPOCH',json.dumps(row),flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            result['selected_epoch']=epoch+1
        (root/'results_in_progress.json').write_text(json.dumps(result,indent=2))
    model.load_state_dict(best_state)
    model_dir=ROOT/'data/checkpoints';model_dir.mkdir(parents=True,exist_ok=True)
    torch.save(best_state,model_dir/'resnet18_plain_pilot.pt')
    conditions=[('clean',1.,1.)]+[('brightness',b,1.) for b in [.5,.75,1.25,1.5]]+[
        ('saturation',1.,s) for s in [0.,.5,1.5,2.]]
    all_predictions={}
    for name,b,s in conditions:
        data=EuroSATSubset(val,brightness=b,saturation=s)
        start=time.perf_counter();metrics,pred=evaluate(model,data,args.batch_size)
        row={'condition':name,'factor':b if name=='brightness' else s if name=='saturation' else 1.,
             'seconds':time.perf_counter()-start,**metrics}
        result['pilot_conditions'].append(row);all_predictions[f'{name}_{row["factor"]}']=pred
        print('EVALUATION',json.dumps(row),flush=True)
    result['clipping_full_validation']=clipping(frame_val)
    result['environment']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
    (root/'results.json').write_text(json.dumps(result,indent=2))
    (root/'predictions.json').write_text(json.dumps({'image_ids':val.image_id.tolist(),'y_true':val.label.tolist(),'predictions':all_predictions}))
    print('SAVED',root/'results.json',flush=True)

if __name__=='__main__': main()
