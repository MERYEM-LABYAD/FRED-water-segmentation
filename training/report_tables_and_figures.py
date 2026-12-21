# ===== FRED niveau A : TABLEAUX + FIGURES demandes par le prof (25 epoques, 3 graines) =====
# A coller dans UN notebook Kaggle (GPU, secret HF attache). Aucune valeur inventee : tout est calcule ici.
# Il recharge les poids *_A25_s{0,1,2}.pt s'ils sont trouves (dataset Kaggle ou /kaggle/working),
# sinon il re-entraine le modele manquant (et le dit clairement).
import os, importlib, json, time, random, csv, glob, zipfile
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
from sklearn.metrics import average_precision_score, precision_recall_curve

H,W=384,640; dev="cuda"; EPOCHS=25; LR=1e-4; BS=8; SEEDS=[0,1,2]
CURVES=True   # True : re-entraine la graine 0 (2 modeles) juste pour tracer loss TRAIN + VAL (environ 1/3 du temps de la grande cellule)
OUT="/kaggle/working"; os.makedirs(OUT,exist_ok=True)
DATA="/tmp/FRED_sub"; REPO="CMalone-Jupiter/FRED"
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---------- 1) Donnees + DOCUMENTATION DU DECOUPAGE ----------
import sys, functools; print=functools.partial(print,flush=True)
print("1) demarrage",time.strftime("%H:%M:%S"))
os.system("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader")
print("poids vus dans /kaggle/input :",len(glob.glob("/kaggle/input/**/*_A25_s*.pt",recursive=True)))
if not os.path.exists(f"{DATA}/flooded"):
    print("2) telechargement FRED (peut etre long la 1ere fois)...",time.strftime("%H:%M:%S"))
    from huggingface_hub import login, snapshot_download
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("UNO_FRED_SYS_INTELLIGENT_PROJECT"))
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA,
        allow_patterns=["flooded/KITTI-style/*/front-imgs/*","flooded/KITTI-style/*/front-labels/*"])
print("2) donnees pretes",time.strftime("%H:%M:%S"))
root=Path(DATA)/"flooded/KITTI-style"
items={"train":[],"val":[],"test":[]}; split_doc=[]
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    site=seq.name.split("_")[0]
    allnames=sorted(p.name for p in (seq/"front-labels").glob("*.png") if (seq/"front-imgs"/p.name).exists())
    raw=len(allnames)
    names=allnames[::4] if site.startswith("Mount") else allnames
    n=len(names)
    if n<20: print("sequence ignoree:",seq.name,n); continue
    a=int(.70*n); g=max(2,int(.03*n)); b=int(.12*n)
    parts={"train":names[:a],"val":names[a+g:a+g+b],"test":names[a+2*g+b:]}
    for k,v in parts.items():
        items[k]+=[(str(seq/"front-imgs"/x),str(seq/"front-labels"/x),site,seq.name) for x in v]
    split_doc.append(dict(site=site,sequence=seq.name,paires_brutes=raw,utilisees=n,
        non_gardees_sous_echantillonnage=raw-n,train=len(parts["train"]),ecart_1=g,val=len(parts["val"]),
        ecart_2=g,test=len(parts["test"]),exclues_dans_les_ecarts=2*g))
tot={k:sum(d[k] for d in split_doc) for k in split_doc[0] if k not in ("site","sequence")}
print("\n===== DECOUPAGE PAR SEQUENCE (ordre du temps) =====")
for d in split_doc: print({k:d[k] for k in d})
print("TOTAL :",tot)
u=tot["utilisees"]
print(f"Parts sur les images utilisees ({u}) : train {tot['train']/u*100:.1f} % | ecarts {tot['exclues_dans_les_ecarts']/u*100:.1f} % | val {tot['val']/u*100:.1f} % | test {tot['test']/u*100:.1f} %")
print("Images brutes (image+masque) :",tot["paires_brutes"],"| non gardees (Mount Cotton : 1 image sur 4 gardee) :",tot["non_gardees_sous_echantillonnage"])
with open(f"{OUT}/decoupage_par_sequence.csv","w",newline="") as f:
    w_=csv.DictWriter(f,fieldnames=list(split_doc[0])); w_.writeheader(); w_.writerows(split_doc)

def load_pair(ip,lp):
    im=Image.open(ip).convert("RGB").resize((W,H),Image.BILINEAR)
    lb=np.array(Image.open(lp).resize((W,H),Image.NEAREST))
    return np.array(im,np.uint8),(lb==2).astype(np.uint8)
def build(its):
    X=np.zeros((len(its),H,W,3),np.uint8); Y=np.zeros((len(its),H,W),np.uint8)
    for i,(a,b,_,_) in enumerate(its): X[i],Y[i]=load_pair(a,b)
    return X,Y,np.array([s for _,_,s,_ in its])
print("3) chargement des images en memoire...",time.strftime("%H:%M:%S"))
t0=time.time(); data={k:build(v) for k,v in items.items()}; print("chargement",round(time.time()-t0),"s")
Xv,Yv,_=data["val"]; Xt,Yt,St=data["test"]; Nt=[Path(a).name for a,_,_,_ in items["test"]]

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
    return dict(iou=tp/(tp+fp+fn+1e-9))
def best_thr(P,Y,ts): return float(ts[int(np.argmax([metrics(P,Y,t)["iou"] for t in ts]))])
def make(name,pre=True):
    w="imagenet" if pre else None
    if name=="unet": return smp.Unet("resnet34",encoder_weights=w,classes=1)
    return smp.DeepLabV3Plus("resnet34",encoder_weights=w,classes=1)
dice=smp.losses.DiceLoss("binary"); bce=smp.losses.SoftBCEWithLogitsLoss()
def lossf(o,y): return dice(o,y)+bce(o,y)
vl=torch.utils.data.DataLoader(DS(Xv,Yv,False),batch_size=BS,shuffle=False)
@torch.no_grad()
def val_loss(model):
    model.eval(); tot_=0
    for x,y in vl:
        x,y=x.to(dev),y.to(dev)
        with torch.autocast("cuda"): o=model(x)
        tot_+=lossf(o.float(),y).item()
    return tot_/len(vl)
def train(name,seed,ck):
    set_seed(seed); model=make(name).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS); scaler=torch.amp.GradScaler("cuda")
    tl=torch.utils.data.DataLoader(DS(data["train"][0],data["train"][1],True),batch_size=BS,shuffle=True,num_workers=2,drop_last=True)
    hist=[]; best=-1
    for ep in range(EPOCHS):
        model.train(); tot_=0; t1=time.time()
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); opt.zero_grad()
            with torch.autocast("cuda"): o=model(x)
            l=lossf(o.float(),y); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tot_+=l.item()
        sched.step()
        m=metrics(predict_probs(model,Xv),Yv)
        h=dict(epoch=ep+1,train_loss=tot_/len(tl),val_loss=val_loss(model),val_iou=m["iou"]); hist.append(h)
        print(name,"graine",seed,{k:round(v,4) for k,v in h.items()},round(time.time()-t1),"s")
        if m["iou"]>best: best=m["iou"]; torch.save(model.state_dict(),ck)
    model.load_state_dict(torch.load(ck)); return model,hist
def find_w(n,s):
    c=glob.glob(f"{OUT}/{n}_A25_s{s}.pt")+glob.glob(f"/kaggle/input/**/{n}_A25_s{s}.pt",recursive=True)
    return c[0] if c else None
retrained=[]
def load_or_train(n,s):
    p=find_w(n,s)
    if p:
        print("poids charges :",p); m=make(n,pre=False).to(dev); m.load_state_dict(torch.load(p,map_location=dev)); return m
    print("!! poids introuvables pour",n,"graine",s,"-> re-entrainement (chiffres possiblement un peu differents des anciens)")
    retrained.append((n,s)); m,_=train(n,s,f"{OUT}/{n}_A25_s{s}.pt"); return m

# metriques pixel (globales et par site) + IoU par image (convention de l'article : IoU=1 si ni verite ni prediction)
def pix(tp,fp,fn,tn):
    tp,fp,fn,tn=float(tp),float(fp),float(fn),float(tn)
    return dict(iou=tp/(tp+fp+fn+1e-9),dice=2*tp/(2*tp+fp+fn+1e-9),precision=tp/(tp+fp+1e-9),recall=tp/(tp+fn+1e-9),fpr=fp/(fp+tn+1e-9))
def per_image(P,Y,t):
    pr=P>t; gt=Y>0
    tp=(pr&gt).sum((1,2)); fp=(pr&~gt).sum((1,2)); fn=(~pr&gt).sum((1,2))
    den=tp+fp+fn; iou=np.where(den==0,1.0,tp/np.maximum(den,1)); return tp,fp,fn,iou
def full(P,Y,S,t):
    tp,fp,fn,iou=per_image(P,Y,t); tn=Y[0].size-tp-fp-fn
    g=pix(tp.sum(),fp.sum(),fn.sum(),tn.sum()); g["iou_img"]=float(iou.mean()); ps={}
    for s in sorted(set(S)):
        m=S==s; d=pix(tp[m].sum(),fp[m].sum(),fn[m].sum(),tn[m].sum())
        d["iou_img"]=float(iou[m].mean()); d["n"]=int(m.sum()); d["eau_vraie"]=float(Y[m].mean()*100); ps[s]=d
    return g,ps,(tp,fp,fn,iou)

# ---------- 3) Evaluation des 6 modeles + baseline ----------
ts=np.arange(0.1,0.91,0.05)
rng=np.random.default_rng(0); idx=rng.choice(Yt.size,size=min(1_500_000,Yt.size),replace=False); ytrue=(Yt.ravel()[idx]>0)
runs={}; keep={}
for n in ["unet","deeplab"]:
    for seed in SEEDS:
        model=load_or_train(n,seed)
        Pv=predict_probs(model,Xv); Pt=predict_probs(model,Xt); tb=best_thr(Pv,Yv,ts)
        g,ps,arr=full(Pt,Yt,St,tb); g["AP"]=float(average_precision_score(ytrue,Pt.ravel()[idx])); g["thr"]=tb
        runs[(n,seed)]=dict(g=g,ps=ps)
        print(f"== {n} graine {seed}: seuil {tb:.2f} | IoU {g['iou']:.3f} Dice {g['dice']:.3f} P {g['precision']:.3f} R {g['recall']:.3f} FPR {g['fpr']*100:.2f}% | IoU/image {g['iou_img']:.3f}")
        if seed==SEEDS[0]: keep[n]=(Pt,tb,arr)
        del model,Pv; torch.cuda.empty_cache()
prior=data["train"][1].mean(0).astype(np.float32)
Ptb=np.broadcast_to(prior,Yt.shape); Pvb=np.broadcast_to(prior,Yv.shape)
tbb=best_thr(Pvb,Yv,np.array([0.02,0.05,0.1,0.2,0.3,0.5])); bg,bps,_=full(Ptb,Yt,St,tbb)
bg["AP"]=float(average_precision_score(ytrue,prior.ravel()[idx%(H*W)]))
if retrained: print("\n!! ATTENTION : modeles re-entraines faute de poids :",retrained)

# ---------- 4) Tableaux ----------
KEYS=["iou","dice","precision","recall","fpr","iou_img","AP"]
def mstd(n,k):
    v=np.array([runs[(n,s)]["g"][k] for s in SEEDS]); return float(v.mean()),float(v.std(ddof=1))
print("\n===== TABLEAU GLOBAL (test, moyenne +- ecart-type sur 3 graines ; FPR = taux de faux positifs pixel) =====")
rows=[]
for n in ["unet","deeplab"]:
    r={k:mstd(n,k) for k in KEYS}; rows.append((n,r))
    print(n,{k:(f"{a*100:.2f} % +- {b*100:.2f}" if k=="fpr" else f"{a:.3f} +- {b:.3f}") for k,(a,b) in r.items()})
print("baseline",{k:round(bg[k],3) for k in KEYS})
with open(f"{OUT}/tableau_global.csv","w",newline="") as f:
    w_=csv.writer(f); w_.writerow(["modele"]+[x for k in KEYS for x in (k+"_moy",k+"_std")])
    for n,r in rows: w_.writerow([n]+[round(x,4) for k in KEYS for x in r[k]])
    w_.writerow(["baseline"]+[round(x,4) for k in KEYS for x in (bg[k],0)])
print("\n===== TABLEAU PAR SITE (test, moyenne sur 3 graines) =====")
sites=sorted(bps); site_rows=[]
for n in ["unet","deeplab"]:
    for s in sites:
        r={k:float(np.mean([runs[(n,sd)]["ps"][s][k] for sd in SEEDS])) for k in ["iou","dice","precision","recall","fpr","iou_img"]}
        r["iou_std"]=float(np.std([runs[(n,sd)]["ps"][s]["iou"] for sd in SEEDS],ddof=1))
        r["n"]=runs[(n,0)]["ps"][s]["n"]; r["eau_vraie"]=runs[(n,0)]["ps"][s]["eau_vraie"]; site_rows.append((n,s,r))
        print(f"{n:8s} {s:12s} n={r['n']:3d} eau_vraie={r['eau_vraie']:5.1f}% IoU {r['iou']:.3f}+-{r['iou_std']:.3f} Dice {r['dice']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} FPR {r['fpr']*100:.2f}%")
with open(f"{OUT}/tableau_par_site.csv","w",newline="") as f:
    w_=csv.writer(f); w_.writerow(["modele","site","n_images_test","eau_vraie_pct","iou","iou_std","dice","precision","recall","fpr","iou_par_image"])
    for n,s,r in site_rows: w_.writerow([n,s,r["n"],round(r["eau_vraie"],2),round(r["iou"],4),round(r["iou_std"],4),round(r["dice"],4),round(r["precision"],4),round(r["recall"],4),round(r["fpr"],5),round(r["iou_img"],4)])
print("(IoU par image : convention de l'article, IoU=1 si ni eau vraie ni eau predite.)")

# images SANS eau dans le test : fausses alarmes au niveau image (seed 0)
for n in ["unet","deeplab"]:
    Pt,tb,(tp,fp,fn,iou)=keep[n]; empty=np.where(Yt.reshape(len(Yt),-1).sum(1)==0)[0]
    pw=(Pt>tb).reshape(len(Pt),-1).mean(1)*100
    print(f"{n}: images test sans eau vraie = {len(empty)} ; avec >0.5 % predit comme eau = {int((pw[empty]>0.5).sum())}")

# ---------- 5) Figures ----------
# 5a) PR + 5b) IoU par site + 5c) decoupage + 5d) donnees
plt.figure(figsize=(5,4))
for n in ["unet","deeplab"]:
    sc=keep[n][0].ravel()[idx]; p,r,_=precision_recall_curve(ytrue,sc); plt.plot(r,p,label=f"{n} AP={average_precision_score(ytrue,sc):.3f}")
sc=prior.ravel()[idx%(H*W)]; p,r,_=precision_recall_curve(ytrue,sc); plt.plot(r,p,"--",color="gray",label=f"baseline AP={average_precision_score(ytrue,sc):.3f}")
plt.xlabel("rappel"); plt.ylabel("precision"); plt.title("Precision-rappel (pixels, test, graine 0)"); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/fig_PR_25ep.png",dpi=150); plt.close()
fig,ax=plt.subplots(figsize=(8,3.8)); x=np.arange(len(sites)); wd=0.38
for i,(n,c) in enumerate([("unet","C0"),("deeplab","C1")]):
    m=[[r for (nn,s,r) in site_rows if nn==n and s==st][0] for st in sites]
    ax.bar(x+(i-.5)*wd,[r["iou"] for r in m],wd,yerr=[r["iou_std"] for r in m],capsize=3,color=c,label=n)
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(n={runs[('unet',0)]['ps'][s]['n']})" for s in sites]); ax.set_ylabel("IoU eau (test)"); ax.set_ylim(0,1)
ax.set_title("IoU par site (moyenne et ecart-type sur 3 graines)"); ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig_IoU_par_site.png",dpi=150); plt.close()
fig,ax=plt.subplots(figsize=(9,0.45*len(split_doc)+1.2))
cols=[("train","C0"),("ecart_1","lightgray"),("val","C2"),("ecart_2","lightgray"),("test","C3")]
for i,d in enumerate(split_doc):
    left=0
    for k,c in cols: ax.barh(i,d[k],left=left,color=c,label=k if (i==0 and k!="ecart_2") else None); left+=d[k]
ax.set_yticks(range(len(split_doc))); ax.set_yticklabels([d["sequence"] for d in split_doc],fontsize=7); ax.invert_yaxis()
ax.set_xlabel("images (ordre du temps ->)"); ax.set_title("Decoupage par sequence : train / ecart / val / ecart / test"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/fig_decoupage.png",dpi=150); plt.close()
allY=np.concatenate([data[k][1].mean((1,2)) for k in data])*100; allS=np.concatenate([data[k][2] for k in data])
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
ax[0].bar(sites,[allY[allS==s].mean() for s in sites],color="C1"); ax[0].set_ylabel("% d'eau (moyenne par image)"); ax[0].set_title("Part d'eau par site (images utilisees)"); ax[0].tick_params(axis="x",labelsize=7)
ax[1].hist(allY,bins=30,color="C0"); ax[1].set_xlabel("% d'eau dans l'image"); ax[1].set_ylabel("nb d'images"); ax[1].set_title("Repartition de la part d'eau par image")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_donnees.png",dpi=150); plt.close()

# 5e) Cartes d'erreurs : pires cas (DeepLab, graine 0). vert = bien detecte, rouge = fausse alarme, orange = eau manquee
Pt,tb,(tp,fp,fn,iou)=keep["deeplab"]; tw=Yt.reshape(len(Yt),-1).mean(1)*100; pw=(Pt>tb).reshape(len(Pt),-1).mean(1)*100
def errmap(i):
    pr=Pt[i]>tb; gt=Yt[i]>0; img=(Xt[i]*0.45).astype(np.uint8)
    for m,c in [(pr&gt,(46,204,113)),(pr&~gt,(231,76,60)),(~pr&gt,(255,159,28))]: img[m]=(0.6*np.array(c)+0.4*img[m]).astype(np.uint8)
    return img
big=np.where(tw>=2)[0]
cats=[("pires_IoU (images avec >=2 % d'eau)",big[np.argsort(iou[big])[:4]]),
      ("plus_grosses_fausses_alarmes",np.argsort(-fp)[:4]),
      ("plus_grosse_eau_manquee",np.argsort(-fn)[:4])]
print("\n===== PIRES CAS (DeepLab, graine 0, seuil %.2f) =====" % tb)
for cname,ids in cats:
    fig,ax=plt.subplots(2,4,figsize=(14,5.2))
    for j,i in enumerate(ids):
        ax[0,j].imshow(Xt[i]); ax[1,j].imshow(errmap(i))
        ax[0,j].set_title(f"{St[i]} {Nt[i][:-4]}\nIoU {iou[i]:.2f} | vrai {tw[i]:.1f} % | pred {pw[i]:.1f} %",fontsize=8)
        for r in (0,1): ax[r,j].axis("off")
        yy=np.where((Pt[i]<=tb)&(Yt[i]>0))[0]
        print(f"[{cname}] {St[i]:12s} {Nt[i]:28s} IoU {iou[i]:.2f} vrai {tw[i]:5.1f}% pred {pw[i]:5.1f}% FP {int(fp[i]):7d} FN {int(fn[i]):7d}",
              f"| hauteur moy. de l'eau manquee (0=haut,1=bas) {yy.mean()/H:.2f}" if len(yy) else "")
    fig.suptitle(f"{cname} - ligne 1 : photo ; ligne 2 : vert=bien detecte, rouge=fausse alarme, orange=eau manquee",fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_erreurs_{cname.split(' ')[0]}.png",dpi=130); plt.close()

# 5f) Loss TRAIN + VAL (re-entrainement graine 0, meme configuration)
if CURVES:
    fig,ax=plt.subplots(1,2,figsize=(11,3.6))
    for n,c in [("unet","C0"),("deeplab","C1")]:
        _,h=train(n,0,f"{OUT}/{n}_curves_s0.pt"); os.remove(f"{OUT}/{n}_curves_s0.pt")
        e=[r["epoch"] for r in h]
        ax[0].plot(e,[r["train_loss"] for r in h],c,ls="--",label=f"{n} train"); ax[0].plot(e,[r["val_loss"] for r in h],c,label=f"{n} validation")
        ax[1].plot(e,[r["val_iou"] for r in h],c,label=n)
    ax[0].set_title("Loss (Dice+BCE) : train vs validation"); ax[1].set_title("IoU validation"); ax[0].set_xlabel("epoque"); ax[1].set_xlabel("epoque"); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    fig.suptitle("Re-entrainement graine 0 (meme configuration que les resultats)",fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_loss_train_val_25ep.png",dpi=150); plt.close()

# ---------- 6) Archive des resultats (sans les poids) ----------
json.dump({"global":{n:{k:mstd(n,k) for k in KEYS} for n in ["unet","deeplab"]},"baseline":bg,"decoupage_total":tot,"retrained":retrained},open(f"{OUT}/resume_prof.json","w"),indent=1)
with zipfile.ZipFile(f"{OUT}/resultats_prof.zip","w",zipfile.ZIP_DEFLATED) as z:
    for fn_ in sorted(os.listdir(OUT)):
        if fn_.endswith((".png",".csv",".json")) and fn_!="resultats_prof.zip": z.write(f"{OUT}/{fn_}",fn_)
print("\nFichiers dans resultats_prof.zip :",sorted(os.listdir(OUT)))
