# ===== FRED "niveau B" : protocole de l'article = ENTRAINEMENT SUR MOUNT COTTON SEUL, TEST SUR LES 4 AUTRES LIEUX =====
# A coller dans UN nouveau notebook Kaggle (GPU T4, secret HF attache). Entraine 2 modeles x 3 graines (~1 h 30 a 2 h).
# Rien n'est invente : tout est calcule ici. Les modeles du niveau A (5 lieux) ne sont PAS utilises ni modifies.
# Les poids sont sauvegardes dans /kaggle/working (*_B_MC_s{graine}.pt) : si la session redemarre, relancer la cellule
# saute les modeles deja entraines trouves dans /kaggle/working ou /kaggle/input.
import os, importlib, json, time, random, csv, glob, zipfile, functools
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
from sklearn.metrics import average_precision_score
print=functools.partial(print,flush=True)

H,W=384,640; dev="cuda"; EPOCHS=25; LR=1e-4; BS=8; SEEDS=[0,1,2]
TRAIN_SITE="Mount-Cotton"
OUT="/kaggle/working"; os.makedirs(OUT,exist_ok=True)
DATA="/tmp/FRED_sub"; REPO="CMalone-Jupiter/FRED"
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
print("1) demarrage",time.strftime("%H:%M:%S"))
os.system("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader")

# ---------- 1) Donnees ----------
if not os.path.exists(f"{DATA}/flooded"):
    print("2) telechargement FRED...",time.strftime("%H:%M:%S"))
    from huggingface_hub import login, snapshot_download
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("UNO_FRED_SYS_INTELLIGENT_PROJECT"))
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA,
        allow_patterns=["flooded/KITTI-style/*/front-imgs/*","flooded/KITTI-style/*/front-labels/*"])
print("2) donnees pretes",time.strftime("%H:%M:%S"))
root=Path(DATA)/"flooded/KITTI-style"

# Mount Cotton : TOUTES les images (pas de sous-echantillonnage), decoupe dans l'ordre du temps :
# 70 % train | ecart | 12 % val | ecart | reste = "fin de Mount Cotton" (test sur le lieu d'entrainement, pour reference)
# Les 4 autres lieux : 100 % TEST (jamais vus, ni pour apprendre ni pour choisir le seuil).
train_items,val_items,mc_end_items=[],[],[]; test_items={}; doc=[]
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    site=seq.name.split("_")[0]
    names=sorted(p.name for p in (seq/"front-labels").glob("*.png") if (seq/"front-imgs"/p.name).exists())
    mk=lambda lst:[(str(seq/"front-imgs"/x),str(seq/"front-labels"/x),site,seq.name) for x in lst]
    if site==TRAIN_SITE:
        n=len(names); a=int(.70*n); g=max(2,int(.03*n)); b=int(.12*n)
        tr,va,te=names[:a],names[a+g:a+g+b],names[a+2*g+b:]
        train_items+=mk(tr); val_items+=mk(va); mc_end_items+=mk(te)
        doc.append(dict(site=site,sequence=seq.name,role="train / val / fin (reference)",paires=n,train=len(tr),ecart=g,val=len(va),test=len(te)))
    else:
        test_items[site]=mk(names)
        doc.append(dict(site=site,sequence=seq.name,role="TEST entier (lieu jamais vu)",paires=len(names),train=0,ecart=0,val=0,test=len(names)))
print("\n===== PROTOCOLE B : repartition =====")
for d in doc: print(d)
print(f"train {len(train_items)} | val {len(val_items)} | fin de Mount Cotton {len(mc_end_items)} | test 4 autres lieux {sum(len(v) for v in test_items.values())}")
with open(f"{OUT}/B_decoupage.csv","w",newline="") as f:
    w_=csv.DictWriter(f,fieldnames=list(doc[0])); w_.writeheader(); w_.writerows(doc)

def load_pair(ip,lp):
    im=Image.open(ip).convert("RGB").resize((W,H),Image.BILINEAR)
    lb=np.array(Image.open(lp).resize((W,H),Image.NEAREST))
    return np.array(im,np.uint8),(lb==2).astype(np.uint8)
def build(its):
    X=np.zeros((len(its),H,W,3),np.uint8); Y=np.zeros((len(its),H,W),np.uint8)
    for i,(a,b,_,_) in enumerate(its): X[i],Y[i]=load_pair(a,b)
    return X,Y
print("3) chargement des images en memoire...",time.strftime("%H:%M:%S")); t0=time.time()
Xtr,Ytr=build(train_items); Xv,Yv=build(val_items)
SITES_TEST=sorted(test_items)
sets={s:build(test_items[s]) for s in SITES_TEST}; sets["MountCotton_fin"]=build(mc_end_items)
names_of={s:[Path(a).name for a,_,_,_ in test_items[s]] for s in SITES_TEST}; names_of["MountCotton_fin"]=[Path(a).name for a,_,_,_ in mc_end_items]
print("chargement",round(time.time()-t0),"s ; part d'eau train",round(Ytr.mean()*100,2),"% | val",round(Yv.mean()*100,2),"% |",
      {s:round(sets[s][1].mean()*100,2) for s in sets})
EVAL_SITES=SITES_TEST+["MountCotton_fin"]

# ---------- 2) Outils (identiques au niveau A) ----------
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
def iou_pix(P,Y,t):
    pr=P>t; gt=Y>0; tp=(pr&gt).sum(); fp=(pr&~gt).sum(); fn=(~pr&gt).sum(); return tp/(tp+fp+fn+1e-9)
def best_thr(P,Y,ts): return float(ts[int(np.argmax([iou_pix(P,Y,t) for t in ts]))])
def make(name,pre=True):
    w="imagenet" if pre else None
    if name=="unet": return smp.Unet("resnet34",encoder_weights=w,classes=1)
    return smp.DeepLabV3Plus("resnet34",encoder_weights=w,classes=1)
dice=smp.losses.DiceLoss("binary"); bce=smp.losses.SoftBCEWithLogitsLoss()
def lossf(o,y): return dice(o,y)+bce(o,y)
def train(name,seed,ck):
    set_seed(seed); model=make(name).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS); scaler=torch.amp.GradScaler("cuda")
    tl=torch.utils.data.DataLoader(DS(Xtr,Ytr,True),batch_size=BS,shuffle=True,num_workers=2,drop_last=True)
    best=-1
    for ep in range(EPOCHS):
        model.train(); tot_=0; t1=time.time()
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); opt.zero_grad()
            with torch.autocast("cuda"): o=model(x)
            l=lossf(o.float(),y); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tot_+=l.item()
        sched.step()
        m=iou_pix(predict_probs(model,Xv),Yv,0.5)
        print(name,"graine",seed,"epoque",ep+1,"train_loss",round(tot_/len(tl),4),"val_iou(0.5)",round(float(m),4),round(time.time()-t1),"s")
        if m>best: best=m; torch.save(model.state_dict(),ck)
    model.load_state_dict(torch.load(ck)); return model
def find_w(n,s):
    c=glob.glob(f"{OUT}/{n}_B_MC_s{s}.pt")+glob.glob(f"/kaggle/input/**/{n}_B_MC_s{s}.pt",recursive=True)
    return c[0] if c else None
def get_model(n,s):
    p=find_w(n,s)
    if p:
        print("poids B deja la :",p); m=make(n,pre=False).to(dev); m.load_state_dict(torch.load(p,map_location=dev)); return m
    return train(n,s,f"{OUT}/{n}_B_MC_s{s}.pt")

# ---------- 3) Evaluation en flux (sans garder toutes les probabilites) ----------
rng=np.random.default_rng(0); SIDX=rng.choice(H*W,size=1500,replace=False)
ts=np.arange(0.1,0.91,0.05)
def pix(tp,fp,fn,tn):
    tp,fp,fn,tn=float(tp),float(fp),float(fn),float(tn)
    return dict(iou=tp/(tp+fp+fn+1e-9),dice=2*tp/(2*tp+fp+fn+1e-9),precision=tp/(tp+fp+1e-9),recall=tp/(tp+fn+1e-9),fpr=fp/(fp+tn+1e-9))
def eval_model(predict_fn,thr_val):
    """retourne res[mode][site] (mode : 'val' = seuil choisi sur la validation de Mount Cotton ; 'half' = seuil 0.5)
       + echantillon de probabilites pour l'AP + IoU par image (mode val)"""
    thrs={"val":thr_val,"half":0.5}; res={m:{} for m in thrs}; samp_p=[]; samp_y=[]; per_img={}
    for s in EVAL_SITES:
        X,Y=sets[s]; acc={m:dict(tp=0,fp=0,fn=0,tn=0,iou_list=[]) for m in thrs}
        for i in range(0,len(X),16):
            P=predict_fn(X[i:i+16]); gt=Y[i:i+16]>0
            samp_p.append(P.reshape(len(P),-1)[:,SIDX].astype(np.float16).ravel()) if s!="MountCotton_fin" else None
            samp_y.append(gt.reshape(len(gt),-1)[:,SIDX].ravel()) if s!="MountCotton_fin" else None
            for m,t in thrs.items():
                pr=P>t
                tp=(pr&gt).sum((1,2)); fp=(pr&~gt).sum((1,2)); fn=(~pr&gt).sum((1,2)); den=tp+fp+fn
                iou=np.where(den==0,1.0,tp/np.maximum(den,1))
                a=acc[m]; a["tp"]+=int(tp.sum()); a["fp"]+=int(fp.sum()); a["fn"]+=int(fn.sum()); a["tn"]+=int(gt.size-tp.sum()-fp.sum()-fn.sum())
                a["iou_list"]+=list(iou)
                if m=="val": per_img.setdefault(s,[]).extend(zip(iou.tolist(),tp.tolist(),fp.tolist(),fn.tolist()))
        for m in thrs:
            a=acc[m]; d=pix(a["tp"],a["fp"],a["fn"],a["tn"]); d["iou_img"]=float(np.mean(a["iou_list"])); d["n"]=len(X); d["eau_vraie"]=float(Y.mean()*100)
            res[m][s]=d
    ap=float(average_precision_score(np.concatenate(samp_y),np.concatenate(samp_p).astype(np.float32)))
    return res,ap,per_img

runs={}; per_img_keep={}
for n in ["unet","deeplab"]:
    for seed in SEEDS:
        model=get_model(n,seed)
        thr=best_thr(predict_probs(model,Xv),Yv,ts)
        res,ap,per_img=eval_model(lambda X: predict_probs(model,X),thr)
        runs[(n,seed)]=dict(thr=thr,res=res,ap=ap)
        if seed==SEEDS[0]: per_img_keep[n]=per_img
        r=res["val"]; m4=np.mean([r[s]["iou_img"] for s in SITES_TEST])
        print(f"== {n} graine {seed}: seuil(val MC) {thr:.2f} | IoU/image par lieu :",{s:round(r[s]["iou_img"],3) for s in EVAL_SITES},"| moyenne des 4 lieux inconnus",round(m4,3),"| AP",round(ap,3))
        del model; torch.cuda.empty_cache()

# baseline : carte moyenne des masques de Mount Cotton (train)
prior=Ytr.mean(0).astype(np.float32)
tb=best_thr(np.broadcast_to(prior,Yv.shape),Yv,np.array([0.02,0.05,0.1,0.2,0.3,0.5]))
bres,bap,_=eval_model(lambda X: np.broadcast_to(prior,(len(X),H,W)).copy(),tb)

# ---------- 4) Tableaux ----------
def stat(n,mode,s,k):
    v=np.array([runs[(n,sd)]["res"][mode][s][k] for sd in SEEDS]); return float(v.mean()),float(v.std(ddof=1))
rows=[]
for mode,label in [("val","seuil choisi sur la validation de Mount Cotton"),("half","seuil fixe 0,5")]:
    print(f"\n===== PROTOCOLE B ({label}) : IoU par image, moyenne +- ecart-type sur 3 graines =====")
    for n in ["unet","deeplab"]:
        line=[]
        for s in EVAL_SITES:
            m,sd=stat(n,mode,s,"iou_img"); line.append(f"{s} {m:.3f}+-{sd:.3f}")
            r={k:stat(n,mode,s,k) for k in ["iou","dice","precision","recall","fpr","iou_img"]}
            rows.append([n,mode,s,runs[(n,0)]["res"][mode][s]["n"],round(runs[(n,0)]["res"][mode][s]["eau_vraie"],2)]+[round(x,4) for k in ["iou","dice","precision","recall","fpr","iou_img"] for x in r[k]])
        m4=[np.mean([runs[(n,sd)]["res"][mode][s]["iou_img"] for s in SITES_TEST]) for sd in SEEDS]
        print(n," | ".join(line)," || moyenne des 4 lieux inconnus",f"{np.mean(m4):.3f}+-{np.std(m4,ddof=1):.3f}")
    r=bres[mode]; print("baseline"," | ".join(f"{s} {r[s]['iou_img']:.3f}" for s in EVAL_SITES))
    for s in EVAL_SITES: rows.append(["baseline",mode,s,bres[mode][s]["n"],round(bres[mode][s]["eau_vraie"],2)]+sum([[round(bres[mode][s][k],4),0] for k in ["iou","dice","precision","recall","fpr","iou_img"]],[]))
print("\n===== PROTOCOLE B : detail pixel (seuil validation), 4 lieux inconnus =====")
for n in ["unet","deeplab"]:
    for s in EVAL_SITES:
        r={k:stat(n,"val",s,k) for k in ["iou","dice","precision","recall","fpr"]}
        print(f"{n:8s} {s:16s} n={runs[(n,0)]['res']['val'][s]['n']:4d} eau_vraie={runs[(n,0)]['res']['val'][s]['eau_vraie']:5.1f}% IoU {r['iou'][0]:.3f}+-{r['iou'][1]:.3f} Dice {r['dice'][0]:.3f} P {r['precision'][0]:.3f} R {r['recall'][0]:.3f} FPR {r['fpr'][0]*100:.2f}%")
print("seuils choisis (validation Mount Cotton) :",{k:round(v["thr"],2) for k,v in runs.items()},"| baseline",tb)
print("AP (4 lieux inconnus, pixels echantillonnes) :",{n:[round(runs[(n,sd)]["ap"],3) for sd in SEEDS] for n in ["unet","deeplab"]},"baseline",round(bap,3))
hdr=["modele","seuil_mode","lieu","n_images","eau_vraie_pct"]+[x for k in ["iou","dice","precision","recall","fpr","iou_par_image"] for x in (k+"_moy",k+"_std")]
with open(f"{OUT}/B_tableau_par_lieu.csv","w",newline="") as f:
    w_=csv.writer(f); w_.writerow(hdr); w_.writerows(rows)

# ---------- 5) Figures ----------
NAVY="#0B2545"; AQUA="#0096C7"; VIO="#7B61FF"; GRAY="#8DA2B5"; COR="#FF6B6B"
# 5a) IoU par image, 4 lieux inconnus + fin de Mount Cotton
fig,ax=plt.subplots(figsize=(9,3.8)); x=np.arange(len(EVAL_SITES)); wd=0.26
for i,(lab,c,vals,errs) in enumerate([
    ("Référence (carte moyenne)",GRAY,[bres["val"][s]["iou_img"] for s in EVAL_SITES],[0]*len(EVAL_SITES)),
    ("U-Net",VIO,[stat("unet","val",s,"iou_img")[0] for s in EVAL_SITES],[stat("unet","val",s,"iou_img")[1] for s in EVAL_SITES]),
    ("DeepLabV3+",AQUA,[stat("deeplab","val",s,"iou_img")[0] for s in EVAL_SITES],[stat("deeplab","val",s,"iou_img")[1] for s in EVAL_SITES])]):
    ax.bar(x+(i-1)*wd,vals,wd,yerr=errs,capsize=3,color=c,label=lab)
    for xx,v,e in zip(x+(i-1)*wd,vals,errs): ax.text(xx,v+e+.012,f"{v:.2f}",ha="center",fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(n={sets[s][0].shape[0]})" if s!="MountCotton_fin" else f"Mount Cotton\n(fin, lieu d'entraînement,\nn={sets[s][0].shape[0]})" for s in EVAL_SITES],fontsize=8)
ax.set_ylabel("IoU par image (vide = 1)"); ax.set_ylim(0,1.12); ax.legend(frameon=False,ncol=3,fontsize=8,loc="upper center"); ax.set_axisbelow(True); ax.yaxis.grid(True,color="#E5E7EB")
ax.set_title("Protocole de l'article : entraînement sur Mount Cotton seul",fontsize=10); plt.tight_layout(); plt.savefig(f"{OUT}/fig_B_iou_par_lieu.png",dpi=200); plt.close()
# 5b) niveau A (5 lieux a l'entrainement) contre protocole B (lieu jamais vu) : IoU en pixels
A_u={"Cambogan":.695,"DairyCreek":.765,"Holmview":.451,"Pullenvale":.652}   # valeurs mesurees du niveau A (tableau_par_site.csv)
A_d={"Cambogan":.587,"DairyCreek":.809,"Holmview":.667,"Pullenvale":.638}
fig,ax=plt.subplots(figsize=(9,3.8)); x=np.arange(len(SITES_TEST)); wd=0.2
for i,(lab,c,vals) in enumerate([("U-Net, niveau A (lieu connu)",VIO,[A_u[s] for s in SITES_TEST]),
    ("U-Net, protocole B (lieu inconnu)",VIO,[stat("unet","val",s,"iou")[0] for s in SITES_TEST]),
    ("DeepLabV3+, niveau A (lieu connu)",AQUA,[A_d[s] for s in SITES_TEST]),
    ("DeepLabV3+, protocole B (lieu inconnu)",AQUA,[stat("deeplab","val",s,"iou")[0] for s in SITES_TEST])]):
    ax.bar(x+(i-1.5)*wd,vals,wd,color=c,alpha=1.0 if "B" in lab.split(",")[1] else 0.45,hatch="" if "B" in lab.split(",")[1] else "//",edgecolor="white",label=lab)
    for xx,v in zip(x+(i-1.5)*wd,vals): ax.text(xx,v+.012,f"{v:.2f}",ha="center",fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(SITES_TEST); ax.set_ylim(0,1.1); ax.set_ylabel("IoU (pixels)"); ax.legend(frameon=False,fontsize=7,ncol=2,loc="upper center"); ax.set_axisbelow(True); ax.yaxis.grid(True,color="#E5E7EB")
ax.set_title("Lieu connu (niveau A) contre lieu jamais vu (protocole B)",fontsize=10); plt.tight_layout(); plt.savefig(f"{OUT}/fig_B_A_contre_B.png",dpi=200); plt.close()
# 5c) exemples : pour DeepLab graine 0, par lieu inconnu : meilleure et pire image (parmi celles avec >=2 % d'eau)
mdl=get_model("deeplab",SEEDS[0]); thr0=runs[("deeplab",SEEDS[0])]["thr"]
fig,ax=plt.subplots(2,8,figsize=(20,5.6)); col=0
for s in SITES_TEST:
    X,Y=sets[s]; st=np.array(per_img_keep["deeplab"][s]); tw=Y.reshape(len(Y),-1).mean(1)*100; ok=np.where(tw>=2)[0]
    if len(ok)==0: ok=np.arange(len(Y))
    order=ok[np.argsort(st[ok,0])]; pick=[("pire",order[0]),("meilleure",order[-1])]
    for lab,i in pick:
        P=predict_probs(mdl,X[i:i+1])[0]; pr=P>thr0; gt=Y[i]>0; img=(X[i]*0.45).astype(np.uint8)
        for m,c in [(pr&gt,(46,204,113)),(pr&~gt,(231,76,60)),(~pr&gt,(255,159,28))]: img[m]=(0.6*np.array(c)+0.4*img[m]).astype(np.uint8)
        ax[0,col].imshow(X[i]); ax[1,col].imshow(img)
        ax[0,col].set_title(f"{s} ({lab})\n{names_of[s][i][:-4]}\nIoU {st[i,0]:.2f} | vrai {tw[i]:.1f} % | pred {pr.mean()*100:.1f} %",fontsize=8)
        ax[0,col].axis("off"); ax[1,col].axis("off"); col+=1
fig.suptitle("Protocole B, DeepLabV3+ (graine 0) : pire et meilleure image de chaque lieu inconnu (images avec >=2 % d'eau). Ligne 2 : vert=bien détecté, rouge=fausse alarme, orange=eau manquée",fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_B_exemples.png",dpi=120); plt.close()

# ---------- 6) Archive ----------
json.dump({"seuils":{f"{k[0]}_s{k[1]}":v["thr"] for k,v in runs.items()},"baseline_thr":tb,"AP":{n:[runs[(n,sd)]["ap"] for sd in SEEDS] for n in ["unet","deeplab"]},"baseline_AP":bap},open(f"{OUT}/B_resume.json","w"),indent=1)
with zipfile.ZipFile(f"{OUT}/resultats_protocole_B.zip","w",zipfile.ZIP_DEFLATED) as z:
    for fn_ in sorted(os.listdir(OUT)):
        if fn_.startswith(("B_","fig_B")) : z.write(f"{OUT}/{fn_}",fn_)
print("\nFichiers dans resultats_protocole_B.zip :",[f for f in sorted(os.listdir(OUT)) if f.startswith(("B_","fig_B"))])
print("Poids B (a garder si tu veux les reutiliser) :",[f for f in sorted(os.listdir(OUT)) if f.endswith(".pt")])
