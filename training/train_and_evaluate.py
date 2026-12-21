# ===== FRED niveau A FINAL : 25 epoques (variante V1 retenue sur la VALIDATION), 3 graines, U-Net ET DeepLab =====
# Meme decoupage (blocs de temps) que la cellule precedente ; on repete l'entrainement avec 3 graines.
import os, importlib, json, time, random, csv
try:
    importlib.import_module("torch._utils"); import torch._dynamo
except Exception as e:
    print("avertissement dynamo :", e)
import numpy as np, torch
try:
    import segmentation_models_pytorch as smp
except ImportError:
    os.system("pip -q install --no-deps segmentation-models-pytorch")
    import segmentation_models_pytorch as smp
import albumentations as A
from PIL import Image
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_curve, roc_auc_score

H,W=384,640; dev="cuda"; EPOCHS=25; LR=1e-4; BS=8; SEEDS=[0,1,2]
OUT="/kaggle/working"; os.makedirs(OUT,exist_ok=True)
DATA="/tmp/FRED_sub"   # hors /kaggle/working : ne gonfle pas l'Output (5 Go)
REPO="CMalone-Jupiter/FRED"
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---------- 1) Donnees ----------
if not os.path.exists(f"{DATA}/flooded"):
    from huggingface_hub import login, snapshot_download
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("UNO_FRED_SYS_INTELLIGENT_PROJECT"))
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA,
        allow_patterns=["flooded/KITTI-style/*/front-imgs/*","flooded/KITTI-style/*/front-labels/*"])
root=Path(DATA)/"flooded/KITTI-style"
items={"train":[],"val":[],"test":[]}
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    site=seq.name.split("_")[0]
    names=sorted(p.name for p in (seq/"front-labels").glob("*.png") if (seq/"front-imgs"/p.name).exists())
    if site.startswith("Mount"): names=names[::4]
    n=len(names)
    if n<20: print("sequence ignoree:",seq.name,n); continue
    a=int(.70*n); g=max(2,int(.03*n)); b=int(.12*n)
    parts={"train":names[:a],"val":names[a+g:a+g+b],"test":names[a+2*g+b:]}
    for k,v in parts.items():
        items[k]+=[(str(seq/"front-imgs"/x),str(seq/"front-labels"/x),site,seq.name) for x in v]
print({k:len(v) for k,v in items.items()})
def load_pair(ip,lp):
    im=Image.open(ip).convert("RGB").resize((W,H),Image.BILINEAR)
    lb=np.array(Image.open(lp).resize((W,H),Image.NEAREST))
    return np.array(im,np.uint8),(lb==2).astype(np.uint8)
def build(its):
    X=np.zeros((len(its),H,W,3),np.uint8); Y=np.zeros((len(its),H,W),np.uint8)
    for i,(a,b,_,_) in enumerate(its): X[i],Y[i]=load_pair(a,b)
    return X,Y,np.array([s for _,_,s,_ in its])
t0=time.time(); data={k:build(v) for k,v in items.items()}; print("chargement",round(time.time()-t0),"s")
print("part d'eau (%) :",{k:round(float(v[1].mean())*100,2) for k,v in data.items()})
Xv,Yv,_=data["val"]; Xt,Yt,St=data["test"]

# ---------- 2) Outils ----------
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)
aug=A.Compose([A.HorizontalFlip(p=0.5),A.RandomBrightnessContrast(brightness_limit=0.3,contrast_limit=0.3,p=0.7),
               A.GaussianBlur(p=0.2),A.RandomShadow(p=0.3)])
def norm(x):
    x=(x.astype(np.float32)/255-MEAN)/STD
    return x.transpose(0,3,1,2) if x.ndim==4 else x.transpose(2,0,1)
class DS(torch.utils.data.Dataset):
    def __init__(s,X,Y,train): s.X,s.Y,s.train=X,Y,train
    def __len__(s): return len(s.X)
    def __getitem__(s,i):
        x,y=s.X[i],s.Y[i]
        if s.train:
            r=aug(image=x,mask=y); x,y=r["image"],r["mask"]
        return torch.from_numpy(norm(x)),torch.from_numpy(y.astype(np.float32))[None]
@torch.no_grad()
def predict_probs(model,X,bs=8):
    model.eval(); out=[]
    for i in range(0,len(X),bs):
        xb=torch.from_numpy(norm(X[i:i+bs])).to(dev)
        with torch.autocast("cuda"): p=torch.sigmoid(model(xb))
        out.append(p[:,0].float().cpu().numpy())
    return np.concatenate(out)
def conf(P,Y,t):
    pr=P>t; gt=Y>0
    return int((pr&gt).sum()),int((pr&~gt).sum()),int((~pr&gt).sum()),int((~pr&~gt).sum())
def metrics(P,Y,t=0.5):
    tp,fp,fn,tn=conf(P,Y,t)
    return dict(iou=tp/(tp+fp+fn+1e-9),dice=2*tp/(2*tp+fp+fn+1e-9),precision=tp/(tp+fp+1e-9),recall=tp/(tp+fn+1e-9))
def best_thr(P,Y,ts): return float(ts[int(np.argmax([metrics(P,Y,t)["iou"] for t in ts]))])
def make(name):
    if name=="unet": return smp.Unet("resnet34",encoder_weights="imagenet",classes=1)
    return smp.DeepLabV3Plus("resnet34",encoder_weights="imagenet",classes=1)
dice=smp.losses.DiceLoss("binary"); bce=smp.losses.SoftBCEWithLogitsLoss()
def lossf(o,y): return dice(o,y)+bce(o,y)
vl=torch.utils.data.DataLoader(DS(Xv,Yv,False),batch_size=BS,shuffle=False)
@torch.no_grad()
def val_loss(model):
    model.eval(); tot=0
    for x,y in vl:
        x,y=x.to(dev),y.to(dev)
        with torch.autocast("cuda"): o=model(x)
        tot+=lossf(o.float(),y).item()
    return tot/len(vl)
def train(name,seed):
    set_seed(seed); model=make(name).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS); scaler=torch.amp.GradScaler("cuda")
    tl=torch.utils.data.DataLoader(DS(data["train"][0],data["train"][1],True),batch_size=BS,shuffle=True,num_workers=2,drop_last=True)
    hist=[]; best=-1; ck=f"{OUT}/{name}_A25_s{seed}.pt"
    for ep in range(EPOCHS):
        model.train(); tot=0; t1=time.time()
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); opt.zero_grad()
            with torch.autocast("cuda"): o=model(x)
            l=lossf(o.float(),y); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tot+=l.item()
        sched.step()
        m=metrics(predict_probs(model,Xv),Yv)
        h=dict(epoch=ep+1,train_loss=tot/len(tl),val_loss=val_loss(model),val_iou=m["iou"])
        hist.append(h); print(name,"graine",seed,{k:round(v,4) for k,v in h.items()},round(time.time()-t1),"s")
        if m["iou"]>best: best=m["iou"]; torch.save(model.state_dict(),ck)
    model.load_state_dict(torch.load(ck)); return model,hist

# ---------- 3) Entrainement + evaluation, 3 graines x 2 modeles ----------
ts=np.arange(0.1,0.91,0.05)
rng=np.random.default_rng(0); idx=rng.choice(Yt.size,size=min(1_500_000,Yt.size),replace=False); ytrue=(Yt.ravel()[idx]>0)
runs={}; hists={}; keep={}
for seed in SEEDS:
    for n in ["unet","deeplab"]:
        m,h=train(n,seed); hists[(n,seed)]=h
        Pv=predict_probs(m,Xv); Pt=predict_probs(m,Xt); tb=best_thr(Pv,Yv,ts)
        met=metrics(Pt,Yt,tb); met["AP"]=float(average_precision_score(ytrue,Pt.ravel()[idx])); met["thr"]=tb
        met["par_site"]={s:metrics(Pt[St==s],Yt[St==s],tb)["iou"] for s in sorted(set(St))}
        runs[(n,seed)]=met
        print(f"== {n} graine {seed}: IoU {met['iou']:.3f} Dice {met['dice']:.3f} AP {met['AP']:.3f} seuil {tb:.2f}")
        if seed==SEEDS[0]: keep[n]=(Pt,tb)
        del m,Pv; torch.cuda.empty_cache()
# baseline sans apprentissage
prior=data["train"][1].mean(0).astype(np.float32)
Pvb=np.broadcast_to(prior,Yv.shape); Ptb=np.broadcast_to(prior,Yt.shape)
tbb=best_thr(Pvb,Yv,np.array([0.02,0.05,0.1,0.2,0.3,0.5])); base=metrics(Ptb,Yt,tbb)
base["AP"]=float(average_precision_score(ytrue,prior.ravel()[idx%(H*W)]))

# ---------- 4) Resume moyenne +- ecart-type ----------
def ms(n,k):
    v=np.array([runs[(n,s)][k] for s in SEEDS]); return float(v.mean()),float(v.std(ddof=1)) if len(v)>1 else 0.0
summary={}
print("\n===== RESUME (test niveau A, moyenne +- ecart-type sur",len(SEEDS),"graines) =====")
for n in ["unet","deeplab"]:
    summary[n]={k:ms(n,k) for k in ["iou","dice","precision","recall","AP"]}
    print(n,{k:f"{a:.3f} +- {b:.3f}" for k,(a,b) in summary[n].items()})
    sites=sorted(runs[(n,SEEDS[0])]["par_site"])
    print("   IoU par site :",{s:f"{np.mean([runs[(n,sd)]['par_site'][s] for sd in SEEDS]):.3f}" for s in sites})
print("baseline (carte moyenne) :",{k:round(v,3) for k,v in base.items()})
du=summary["deeplab"]["iou"][0]-summary["unet"]["iou"][0]
print(f"ecart moyen IoU DeepLab - U-Net = {du:+.3f} (ecarts-types : U-Net {summary['unet']['iou'][1]:.3f}, DeepLab {summary['deeplab']['iou'][1]:.3f})")
print("=> si |ecart| < ~2 ecarts-types, la difference n'est pas fiable avec 3 graines.")
json.dump({"summary":summary,"baseline":base,"seeds":SEEDS,
           "runs":{f"{n}_s{s}":v for (n,s),v in runs.items()}},open(f"{OUT}/resultats_25ep.json","w"),indent=1)
with open(f"{OUT}/resultats_25ep.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["modele","graine","seuil","iou","dice","precision","recall","AP"])
    for (n,s),v in runs.items(): w.writerow([n,s,v["thr"],v["iou"],v["dice"],v["precision"],v["recall"],v["AP"]])

# ---------- 5) Figures : courbes, matrice de confusion, ROC (graine 0) ----------
fig,ax=plt.subplots(1,2,figsize=(11,3.5))
for (n,s),h in hists.items():
    e=[r["epoch"] for r in h]; c="C0" if n=="unet" else "C1"
    ax[0].plot(e,[r["val_loss"] for r in h],c,alpha=.6,label=n if s==SEEDS[0] else None)
    ax[1].plot(e,[r["val_iou"] for r in h],c,alpha=.6,label=n if s==SEEDS[0] else None)
ax[0].set_title("Loss validation (3 graines)"); ax[1].set_title("IoU validation (3 graines)"); ax[0].legend(); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/courbes_25ep.png",dpi=150); plt.close()
fig,ax=plt.subplots(1,2,figsize=(9,4))
for a_,n in zip(ax,["unet","deeplab"]):
    Pt,tb=keep[n]; tp,fp,fn,tn=conf(Pt,Yt,tb)
    M=np.array([[tn,fp],[fn,tp]],float); R=M/M.sum(1,keepdims=True)
    a_.imshow(R,cmap="Blues",vmin=0,vmax=1)
    for i in range(2):
        for j in range(2): a_.text(j,i,f"{R[i,j]*100:.1f}%\n({int(M[i,j]):,})",ha="center",va="center",fontsize=8,color="black")
    a_.set_xticks([0,1]); a_.set_xticklabels(["pred. autre","pred. eau"]); a_.set_yticks([0,1]); a_.set_yticklabels(["vrai autre","vrai eau"])
    a_.set_title(f"{n} (seuil {tb:.2f}, graine {SEEDS[0]})",fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/matrice_confusion_25ep.png",dpi=150); plt.close()
plt.figure(figsize=(5,4))
for n in ["unet","deeplab"]:
    Pt,_=keep[n]; sc=Pt.ravel()[idx]; fpr,tpr,_=roc_curve(ytrue,sc); plt.plot(fpr,tpr,label=f"{n} AUC={roc_auc_score(ytrue,sc):.3f}")
sc=prior.ravel()[idx%(H*W)]; fpr,tpr,_=roc_curve(ytrue,sc); plt.plot(fpr,tpr,"--",color="gray",label=f"baseline AUC={roc_auc_score(ytrue,sc):.3f}")
plt.plot([0,1],[0,1],":",color="k",lw=.7); plt.xlabel("taux de faux positifs"); plt.ylabel("taux de vrais positifs"); plt.title("ROC pixels (test, 25 epoques)"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/courbes_ROC_25ep.png",dpi=150); plt.close()
json.dump(dict(H=H,W=W,mean=MEAN.tolist(),std=STD.tolist(),seeds=SEEDS,epochs=EPOCHS,lr=LR,
    thresholds={f"{n}_s{s}":v["thr"] for (n,s),v in runs.items()}),open(f"{OUT}/config_25ep.json","w"),indent=1)
print("\nFichiers :",sorted(os.listdir(OUT)))
