# ===== Fine-tuning de DeepLabV3+ (poids FRED) sur MES photos marocaines, evalue en validation croisee par blocs =====
# Inputs Kaggle (Add Input) : (1) dataset des poids (deeplab_A25_s0/1/2.pt) ; (2) dataset maroc_eval (images/ masks/ manifest.csv). Pas de secret. GPU T4 conseille.
# Principe : 4 blocs de photos prises a la suite (les photos voisines sont presque identiques, donc un bloc reste entier).
# Pour chaque bloc : on affine sur les 3 autres, on mesure sur le bloc mis de cote. On compare AVANT / APRES l'affinage sur les memes predictions hors-bloc.
import os, glob, json, csv, importlib, functools, random
try:
    importlib.import_module("torch._utils"); import torch._dynamo
except Exception as e: print("avertissement dynamo :", e)
import numpy as np, torch, torch.nn.functional as F
try: import segmentation_models_pytorch as smp
except ImportError:
    os.system("pip -q install --no-deps segmentation-models-pytorch"); import segmentation_models_pytorch as smp
from PIL import Image
from sklearn.metrics import average_precision_score
print=functools.partial(print,flush=True)
dev="cuda" if torch.cuda.is_available() else "cpu"; OUT="/kaggle/working"
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32); W=640
EPOCHS=15; LR=5e-5; SEEDS=[0,1,2]
def find_all(p): return sorted(glob.glob(f"/kaggle/input/**/{p}",recursive=True))
MSK=[d for d in glob.glob("/kaggle/input/**/masks",recursive=True) if os.path.isdir(d)][0]; ROOT=os.path.dirname(MSK)
imgs=sorted(glob.glob(ROOT+"/images/*.jpg")); ids=[os.path.splitext(os.path.basename(p))[0] for p in imgs]
def sz(w,h): return W, max(32,int(round(h*W/w/32))*32)
def li(p):
    im=Image.open(p).convert("RGB"); w,h=im.size; return np.array(im.resize(sz(w,h),Image.BILINEAR),np.uint8)
def lm(i):
    m=Image.open(f"{MSK}/{i}.png"); w,h=m.size; return (np.array(m.resize(sz(w,h),Image.NEAREST))>0).astype(np.uint8)
X=[li(p) for p in imgs]; Y=[lm(i) for i in ids]; N=len(X)
num=[int(i.split("_")[1]) for i in ids]
fold=[0 if n<=2 else 1 if n<=11 else 2 if n<=19 else 3 for n in num]      # blocs contigus d'identifiants (= photos prises a la suite)
for f in range(4):
    k=[j for j in range(N) if fold[j]==f]; print(f"bloc {f} : {len(k)} images, dont {sum(Y[j].any() for j in k)} avec eau")
def t_(x): return torch.from_numpy(((x.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1))[None]
def aug(x,y):
    if random.random()<.5: x=x[:,::-1].copy(); y=y[:,::-1].copy()
    a=random.uniform(.75,1.25); b=random.uniform(-20,20); x=np.clip(x.astype(np.float32)*a+b,0,255).astype(np.uint8)
    return x,y
def mk(): return smp.DeepLabV3Plus("resnet34",encoder_weights=None,classes=1)
def lossf(lo,y):
    p=torch.sigmoid(lo); i=(p*y).sum(); d=1-(2*i+1)/(p.sum()+y.sum()+1)
    return d+F.binary_cross_entropy_with_logits(lo,y)
@torch.no_grad()
def pred(m,x):
    m.eval()
    with torch.autocast(dev,enabled=(dev=="cuda")): p=torch.sigmoid(m(t_(x).to(dev)))
    return p[0,0].float().cpu().numpy()
def finetune(m,idx,seed):
    random.seed(seed); torch.manual_seed(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=1e-4); sc=torch.cuda.amp.GradScaler(enabled=(dev=="cuda"))
    for ep in range(EPOCHS):
        m.train()
        for mod in m.modules():
            if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm): mod.eval()   # batch de 1 image : on garde les statistiques BatchNorm de FRED
        order=idx[:]; random.shuffle(order)
        for j in order:
            x,y=aug(X[j],Y[j]); xt=t_(x).to(dev); yt=torch.from_numpy(y.astype(np.float32))[None,None].to(dev)
            with torch.autocast(dev,enabled=(dev=="cuda")): l=lossf(m(xt).float(),yt)
            opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update()
    return m
res={"avant":{},"apres":{}}                                           # (graine) -> liste de predictions hors-bloc
for s in SEEDS:
    w=find_all(f"deeplab_A25_s{s}.pt"); assert w, "poids deeplab_A25_s%d.pt introuvable"%s
    sd=torch.load(w[0],map_location=dev)
    PA=[None]*N; PB=[None]*N
    for f in range(4):
        tr=[j for j in range(N) if fold[j]!=f]; te=[j for j in range(N) if fold[j]==f]
        m=mk().to(dev); m.load_state_dict(sd)
        for j in te: PA[j]=pred(m,X[j])                               # AVANT affinage
        m=finetune(m,tr,s)
        for j in te: PB[j]=pred(m,X[j])                               # APRES affinage (ce bloc n'a jamais ete vu)
        del m; torch.cuda.empty_cache() if dev=="cuda" else None
        print(f"graine {s} bloc {f} termine")
    res["avant"][s]=PA; res["apres"][s]=PB
pos=[k for k in range(N) if Y[k].any()]; neg=[k for k in range(N) if not Y[k].any()]
def pix(P,t=0.5):
    tp=fp=fn=tn=0
    for p,y in zip(P,Y):
        pr=p>t; g=y>0; tp+=int((pr&g).sum()); fp+=int((pr&~g).sum()); fn+=int((~pr&g).sum()); tn+=int((~pr&~g).sum())
    return dict(IoU=tp/max(tp+fp+fn,1),Dice=2*tp/max(2*tp+fp+fn,1),Precision=tp/max(tp+fp,1),Recall=tp/max(tp+fn,1),FPR=fp/max(fp+tn,1))
def iou_img(p,y,t=0.5):
    pr=p>t; g=y>0; u=(pr|g).sum(); return 1.0 if u==0 else float((pr&g).sum()/u)
yt=np.concatenate([y.ravel() for y in Y]); idx=np.random.default_rng(0).choice(yt.size,size=min(2_000_000,yt.size),replace=False)
rows=[]; print("\n===== RESULTATS hors-bloc (moyenne +- ecart-type sur 3 graines, seuil 0.5) =====")
print(f"{N} images ({len(pos)} avec eau, {len(neg)} sans) ; AP d'un modele sans information = {yt.mean():.3f}")
for ph in ["avant","apres"]:
    R=[]
    for s in SEEDS:
        P=res[ph][s]; g=pix(P)
        g["IoU_img_eau"]=float(np.mean([iou_img(P[k],Y[k]) for k in pos])); g["IoU_img_sans_eau"]=float(np.mean([iou_img(P[k],Y[k]) for k in neg]))
        g["Fausses_alertes"]=sum(((P[k]>.5).mean()>.01) for k in neg)
        g["AP"]=average_precision_score(yt[idx],np.concatenate([p.ravel() for p in P])[idx]); R.append(g)
    print(f"\n{ph.upper()} affinage :")
    for k in R[0]:
        v=np.array([r[k] for r in R],float); print(f"  {k:18s} {v.mean():.3f} +- {v.std(ddof=1):.3f}"); rows.append([ph,k,round(v.mean(),4),round(v.std(ddof=1),4)])
with open(f"{OUT}/maroc_finetune_resultats.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["phase","metrique","moyenne","ecart_type"]); w.writerows(rows)
# ---- modele final (facultatif) : affine sur TOUTES les photos, graine 0. NON evalue (plus de photo de test) : ne PAS citer de score. ----
sd=torch.load(find_all("deeplab_A25_s0.pt")[0],map_location=dev); m=mk().to(dev); m.load_state_dict(sd)
m=finetune(m,list(range(N)),0); torch.save(m.state_dict(),f"{OUT}/deeplab_maroc_ft_s0.pt"); print("\nmodele final enregistre : deeplab_maroc_ft_s0.pt (non evalue)")
print("TERMINE. Copie-colle ce journal.")
