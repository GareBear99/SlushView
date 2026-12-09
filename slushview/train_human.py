"""Fine-tune SlushView CNN on own our-human renders, held-out measure.
Usage: .venv-sv/bin/python -m slushview.train_human
Reads slushview-human/train + test PNGs (96px colour+normal), 64px train.
Init from slushview-cnn weights. Outputs slushview-human/ weights/report/sheet.
"""
import os, json, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from .cnn import SlushViewCNN, count_params
from .model import psnr
AZ=list(range(0,360,45)); PX=64
def load(d):
    idx=sorted({int(f[:4]) for f in os.listdir(d) if f.endswith(".png") and "normal" not in f})
    idx=[i for i in idx if all(os.path.exists(f"{d}/{i:04d}_az{az:03d}.png") and os.path.exists(f"{d}/{i:04d}_az{az:03d}_normal0001.png") for az in AZ)]
    fronts=np.empty((len(idx),PX,PX,3),np.float32); targets=np.empty((len(idx),48,PX,PX),np.float32)
    for k,i in enumerate(idx):
        for j,az in enumerate(AZ):
            c=np.asarray(Image.open(f"{d}/{i:04d}_az{az:03d}.png").convert("RGB").resize((PX,PX)))/255.
            n=np.asarray(Image.open(f"{d}/{i:04d}_az{az:03d}_normal0001.png").convert("RGB").resize((PX,PX)))/255.
            if az==0: fronts[k]=c
            targets[k,j*6:j*6+3]=c.transpose(2,0,1); targets[k,j*6+3:j*6+6]=n.transpose(2,0,1)
    return fronts,targets
def evaluate(model,tf,tt):
    model.eval(); per={}; copy={}; pern={}
    with torch.no_grad():
        for i in range(len(tf)):
            p=model(torch.from_numpy(tf[i]).permute(2,0,1)[None])[0].numpy()
            for j,az in enumerate(AZ):
                if az==0: continue
                gt=tt[i,j*6:j*6+3].transpose(1,2,0); gn=tt[i,j*6+3:j*6+6].transpose(1,2,0)
                per.setdefault(az,[]).append(psnr(p[j*6:j*6+3].transpose(1,2,0),gt))
                pern.setdefault(az,[]).append(psnr(p[j*6+3:j*6+6].transpose(1,2,0),gn))
                copy.setdefault(az,[]).append(psnr(tf[i],gt))
    f=lambda d:{str(k):round(float(np.mean(v)),2) for k,v in d.items()}
    return {"colour_psnr":f(per),"copy_front_psnr":f(copy),"normal_psnr":f(pern),
            "mean_colour_psnr":round(float(np.mean([np.mean(v) for v in per.values()])),2),
            "mean_copy_front_psnr":round(float(np.mean([np.mean(v) for v in copy.values()])),2),
            "back180_psnr":round(float(np.mean(per[180])),2),
            "back180_copy_psnr":round(float(np.mean(copy[180])),2)}
def main():
    torch.set_num_threads(4); t0=time.time()
    fronts,targets=load("slushview-human/train"); tf,tt=load("slushview-human/test")
    print("train",len(fronts),"test",len(tf),flush=True)
    model=SlushViewCNN(base=24)
    model.load_state_dict(torch.load("slushview-cnn/slushview-cnn.pt",map_location="cpu",weights_only=True))
    before=evaluate(model,tf,tt); print("before",before,flush=True)
    X=torch.from_numpy(fronts).permute(0,3,1,2); Y=torch.from_numpy(targets)
    epochs=40; opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for ep in range(epochs):
        model.train(); perm=torch.randperm(len(X)); tot=0
        for i in range(0,len(X),16):
            idx=perm[i:i+16]; x,y=X[idx],Y[idx]
            if torch.rand(())<0.5:
                x=torch.flip(x,[3]); y=torch.flip(y,[3])
                swap=[0,7,6,5,4,3,2,1]; chans=[]
                for s in swap: chans+=list(range(s*6,s*6+6))
                y=y[:,chans]
                for v in range(8): y[:,v*6+3]=1-y[:,v*6+3]
            pred=model(x); fg=(y<0.98).any(1,keepdim=True).float(); w=1+6*fg
            loss=(w*(F.l1_loss(pred,y,reduction="none")+0.5*F.mse_loss(pred,y,reduction="none"))).mean()
            loss=loss+2.0*F.l1_loss(pred.mean((2,3)),y.mean((2,3)))
            opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)*len(idx)
        sched.step()
        if ep%5==0 or ep==epochs-1: print(f"epoch {ep} loss {tot/len(X):.4f} {time.time()-t0:.0f}s",flush=True)
    torch.save(model.state_dict(),"slushview-human/slushview-human.pt")
    after=evaluate(model,tf,tt)
    # sheet: 4 held-out, front/pred90/true90/pred180/true180/pred270/true270
    rows=[]
    model.eval()
    with torch.no_grad():
        for i in range(min(4,len(tf))):
            p=model(torch.from_numpy(tf[i]).permute(2,0,1)[None])[0].numpy(); cells=[tf[i]]
            for az in (90,180,270):
                j=AZ.index(az); cells.append(p[j*6:j*6+3].transpose(1,2,0)); cells.append(tt[i,j*6:j*6+3].transpose(1,2,0))
            rows.append(np.concatenate(cells,1))
    sheet=np.concatenate(rows,0)
    Image.fromarray((sheet*255).astype(np.uint8)).resize((sheet.shape[1]*3,sheet.shape[0]*3),Image.NEAREST).save("slushview-human/sheet.png")
    report={"model":"SlushView CNN base24 fine-tuned on own our-human.blend renders (Cycles CPU, nipples toggle hidden)",
            "n_train":int(len(fronts)),"n_test_held_out":int(len(tf)),"epochs":epochs,
            "params_m":round(count_params(model)/1e6,2),"before_finetune":before,"after_finetune":after,
            "train_seconds":round(time.time()-t0),"commercial_ok":True,
            "note":"Held-out = unseen pose/proportion/light/hair variants of same human model, not unseen characters."}
    json.dump(report,open("slushview-human/report.json","w"),indent=1)
    print(json.dumps(report,indent=1))
if __name__=="__main__": main()
