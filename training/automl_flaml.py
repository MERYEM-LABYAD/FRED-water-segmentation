# ===== FRED : AutoML (FLAML) = recherche AUTOMATIQUE des hyperparametres de DeepLabV3+, suivie avec MLflow =====
# A coller dans UN notebook Kaggle (GPU T4, secret HF attache). Lancer en mode "Save & Run All (Commit)".
# Duree attendue : ~10 min (donnees) + 60 min (recherche) + 35-50 min (re-entrainement 3 graines) = ~1 h 50 a 2 h 10.
# Regles d'honnetete : les essais sont notes sur la VALIDATION seulement ; le TEST n'est utilise qu'une fois, a la fin,
# pour la meilleure configuration re-entrainee sur 3 graines. Le resultat peut ne PAS battre le reglage manuel : c'est ecrit tel quel.
import os, importlib, json, time, random, csv, shutil, zipfile, functools
try:
    importlib.import_module("torch._utils"); import torch._dynamo
except Exception as e:
    print("avertissement dynamo :", e)
import numpy as np, torch
os.environ["MLFLOW_ALLOW_FILE_STORE"]="true"     # MLflow recent refuse le stockage en dossier par defaut
os.system("pip -q install flaml mlflow")
try:
    import segmentation_models_pytorch as smp
except ImportError:
    os.system("pip -q install --no-deps segmentation-models-pytorch"); import segmentation_models_pytorch as smp
import albumentations as A
from PIL import Image
from pathlib import Path
from flaml import tune
from sklearn.metrics import average_precision_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import mlflow; USE_MLFLOW=True
except Exception as e:
    USE_MLFLOW=False; print("MLflow indisponible :", e)
print=functools.partial(print,flush=True)

H,W=384,640; dev="cuda"; BS=8; SEEDS=[0,1,2]
TRIAL_EPOCHS=10          # epoques par essai de recherche (court)
FINAL_EPOCHS=25          # epoques du re-entrainement final (comme le niveau A)
BUDGET_S=3600            # budget de la recherche FLAML (secondes)
OUT="/kaggle/working"; os.makedirs(OUT,exist_ok=True)
DATA="/tmp/FRED_sub"; REPO="CMalone-Jupiter/FRED"
MLRUNS=f"{OUT}/mlruns"
if USE_MLFLOW:
    try:
        mlflow.set_tracking_uri("file:"+MLRUNS); mlflow.set_experiment("FRED_DeepLabV3plus_AutoML_FLAML")
    except Exception as e:
        USE_MLFLOW=False; print("MLflow desactive (le reste de la cellule continue sans lui) :",repr(e)[:300])
def now(): return time.strftime("%H:%M:%S")
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
print("1) debut",now()); os.system("nvidia-smi --query-gpu=name --format=csv,noheader")

# ---------- 1) Donnees (meme decoupage temporel que le niveau A) ----------
if not os.path.exists(f"{DATA}/flooded"):
    from huggingface_hub import login, snapshot_download
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("UNO_FRED_SYS_INTELLIGENT_PROJECT"))
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA,
        allow_patterns=["flooded/KITTI-style/*/front-imgs/*","flooded/KITTI-style/*/front-labels/*"])
print("2) donnees telechargees",now())
root=Path(DATA)/"flooded/KITTI-style"
items={"train":[],"val":[],"test":[]}
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    site=seq.name.split("_")[0]
    names=sorted(p.name for p in (seq/"front-labels").glob("*.png") if (seq/"front-imgs"/p.name).exists())
    if site.startswith("Mount"): names=names[::4]
    n=len(names)
    if n<20: continue
    a=int(.70*n); g=max(2,int(.03*n)); b=int(.12*n)
    parts={"train":names[:a],"val":names[a+g:a+g+b],"test":names[a+2*g+b:]}
    for k,v in parts.items():
        items[k]+=[(str(seq/"front-imgs"/x),str(seq/"front-labels"/x),site) for x in v]
print("decoupage :",{k:len(v) for k,v in items.items()},"(attendu : train 1114, val 188, test 203)")
def load_pair(ip,lp):
    im=Image.open(ip).convert("RGB").resize((W,H),Image.BILINEAR)
    lb=np.array(Image.open(lp).resize((W,H),Image.NEAREST))
    return np.array(im,np.uint8),(lb==2).astype(np.uint8)
def build(its):
    X=np.zeros((len(its),H,W,3),np.uint8); Y=np.zeros((len(its),H,W),np.uint8)
    for i,(a,b,_) in enumerate(its): X[i],Y[i]=load_pair(a,b)
    return X,Y,np.array([s for _,_,s in its])
data={k:build(v) for k,v in items.items()}
Xtr,Ytr,_=data["train"]; Xv,Yv,_=data["val"]; Xt,Yt,St=data["test"]
print("3) images en memoire",now())

# ---------- 2) Outils ----------
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)
def norm(x):
    x=(x.astype(np.float32)/255-MEAN)/STD
    return x.transpose(0,3,1,2) if x.ndim==4 else x.transpose(2,0,1)
def make_aug(c):
    return A.Compose([A.HorizontalFlip(p=0.5),A.RandomBrightnessContrast(brightness_limit=0.3,contrast_limit=0.3,p=float(c["p_bc"])),
                      A.GaussianBlur(p=float(c["p_blur"])),A.RandomShadow(p=float(c["p_shadow"]))])
class DS(torch.utils.data.Dataset):
    def __init__(s,X,Y,aug): s.X,s.Y,s.aug=X,Y,aug
    def __len__(s): return len(s.X)
    def __getitem__(s,i):
        x,y=s.X[i],s.Y[i]
        if s.aug is not None:
            r=s.aug(image=x,mask=y); x,y=r["image"],r["mask"]
        return torch.from_numpy(norm(x)),torch.from_numpy(y.astype(np.float32))[None]
@torch.no_grad()
def predict_probs(model,X,bs=8):
    model.eval(); out=[]
    for i in range(0,len(X),bs):
        xb=torch.from_numpy(norm(X[i:i+bs])).to(dev)
        with torch.autocast("cuda"): p=torch.sigmoid(model(xb))
        out.append(p[:,0].float().cpu().numpy())
    return np.concatenate(out)
def metrics(P,Y,t=0.5):
    pr=P>t; gt=Y>0; tp=int((pr&gt).sum()); fp=int((pr&~gt).sum()); fn=int((~pr&gt).sum()); tn=int((~pr&~gt).sum())
    return dict(iou=tp/(tp+fp+fn+1e-9),dice=2*tp/(2*tp+fp+fn+1e-9),precision=tp/(tp+fp+1e-9),recall=tp/(tp+fn+1e-9),fpr=fp/(fp+tn+1e-9))
def iou_image(P,Y,t):
    pr=(P>t).reshape(len(P),-1); gt=(Y>0).reshape(len(Y),-1)
    inter=(pr&gt).sum(1); uni=(pr|gt).sum(1)
    return float(np.where(uni==0,1.0,inter/np.maximum(uni,1)).mean())     # image sans eau et sans prediction = 1
def best_thr(P,Y,ts): return float(ts[int(np.argmax([metrics(P,Y,t)["iou"] for t in ts]))])
dice=smp.losses.DiceLoss("binary"); bce=smp.losses.SoftBCEWithLogitsLoss()
# reglage MANUEL actuel (niveau A) : c'est le point de depart et la reference de comparaison
MANUAL=dict(lr=1e-4,wd=1e-4,dice_w=0.5,p_bc=0.7,p_blur=0.2,p_shadow=0.3,enc="resnet34")
def train_cfg(c,epochs,seed,ckpt=None,log_prefix=""):
    set_seed(seed)
    model=smp.DeepLabV3Plus(str(c["enc"]),encoder_weights="imagenet",classes=1).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=float(c["lr"]),weight_decay=float(c["wd"]))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs); scaler=torch.amp.GradScaler("cuda")
    w=float(c["dice_w"])
    tl=torch.utils.data.DataLoader(DS(Xtr,Ytr,make_aug(c)),batch_size=BS,shuffle=True,num_workers=2,drop_last=True)
    best=-1; hist=[]
    for ep in range(epochs):
        model.train(); tot=0; t1=time.time()
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); opt.zero_grad()
            with torch.autocast("cuda"): o=model(x)
            o=o.float(); l=2*(w*dice(o,y)+(1-w)*bce(o,y))      # w=0.5 -> exactement Dice+BCE du niveau A
            scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tot+=l.item()
        sched.step()
        viou=metrics(predict_probs(model,Xv),Yv)["iou"]; hist.append(viou)
        if USE_MLFLOW: mlflow.log_metrics({"train_loss":tot/len(tl),"val_iou":viou},step=ep+1)
        if viou>best:
            best=viou
            if ckpt: torch.save(model.state_dict(),ckpt)
    return model,best,hist

# ---------- 3) Recherche AutoML avec FLAML ----------
TRIALS=[]
def evaluation_function(config):
    c={k:(float(v) if k!="enc" else str(v)) for k,v in config.items()}
    t0=time.time(); print(f"[essai {len(TRIALS)+1}] {c} {now()}")
    run=mlflow.start_run(run_name=f"essai_{len(TRIALS)+1}") if USE_MLFLOW else None
    try:
        if USE_MLFLOW: mlflow.log_params({**c,"epochs":TRIAL_EPOCHS,"seed":0,"phase":"recherche"})
        model,best,hist=train_cfg(c,TRIAL_EPOCHS,0)
        if USE_MLFLOW: mlflow.log_metric("best_val_iou",best)
    except Exception as e:
        print("essai echoue :",repr(e)); best=0.0; hist=[]
    finally:
        if USE_MLFLOW: mlflow.end_run()
    try: del model
    except Exception: pass
    torch.cuda.empty_cache()
    TRIALS.append(dict(essai=len(TRIALS)+1,**c,val_iou=best,duree_s=round(time.time()-t0)))
    print(f"   -> val IoU (meilleure epoque) = {best:.4f} en {round(time.time()-t0)} s")
    return {"val_iou":best}
space=dict(lr=tune.loguniform(3e-5,5e-4),wd=tune.loguniform(1e-5,1e-3),dice_w=tune.uniform(0.3,0.7),
           p_bc=tune.uniform(0.3,0.9),p_blur=tune.uniform(0.0,0.4),p_shadow=tune.uniform(0.0,0.6),
           enc=tune.choice(["resnet34","resnet50"]))
print("4) recherche FLAML, budget",BUDGET_S,"s",now())
tune.run(evaluation_function,config=space,metric="val_iou",mode="max",time_budget_s=BUDGET_S,num_samples=-1,verbose=0,
         points_to_evaluate=[MANUAL],low_cost_partial_config={"enc":"resnet34"})
valid=[t for t in TRIALS if t["val_iou"]>0]
best_t=max(valid,key=lambda t:t["val_iou"]); manual_t=TRIALS[0]
print("\n===== RECHERCHE TERMINEE :",len(TRIALS),"essais =====")
for t in sorted(TRIALS,key=lambda t:-t["val_iou"]): print({k:(round(v,5) if isinstance(v,float) else v) for k,v in t.items()})
print(f"essai 1 = reglage manuel actuel : val IoU {manual_t['val_iou']:.4f} | meilleur essai {best_t['essai']} : {best_t['val_iou']:.4f} (une seule graine : ecart peu fiable)")
with open(f"{OUT}/automl_essais.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(TRIALS[0].keys())); w.writeheader(); w.writerows(TRIALS)
fig,ax=plt.subplots(figsize=(8,3.6)); xs=[t["essai"] for t in TRIALS]; ys=[t["val_iou"] for t in TRIALS]
ax.bar(xs,ys,color=["#9AA7B5" if t["essai"]==1 else "#0096C7" for t in TRIALS]); ax.bar([best_t["essai"]],[best_t["val_iou"]],color="#F4A261")
ax.set_xlabel("essai (gris = reglage manuel, orange = meilleur)"); ax.set_ylabel("IoU validation (10 epoques, graine 0)")
ax.set_ylim(max(0,min(ys)-0.05),max(ys)+0.03); plt.tight_layout(); plt.savefig(f"{OUT}/fig_automl_essais.png",dpi=150); plt.close()

# ---------- 4) Re-entrainement final (25 epoques, 3 graines) de la meilleure configuration, TEST une seule fois ----------
BEST={k:best_t[k] for k in MANUAL}
print("\n5) re-entrainement de la meilleure configuration :",BEST,now())
ts=np.arange(0.1,0.91,0.05); rng=np.random.default_rng(0); idx=rng.choice(Yt.size,size=min(1_500_000,Yt.size),replace=False); ytrue=(Yt.ravel()[idx]>0)
res=[]
for seed in SEEDS:
    ck=f"{OUT}/deeplab_AUTO_s{seed}.pt"
    run=mlflow.start_run(run_name=f"final_s{seed}") if USE_MLFLOW else None
    if USE_MLFLOW: mlflow.log_params({**BEST,"epochs":FINAL_EPOCHS,"seed":seed,"phase":"final"})
    model,best,_=train_cfg(BEST,FINAL_EPOCHS,seed,ckpt=ck); model.load_state_dict(torch.load(ck))
    Pv=predict_probs(model,Xv); Pt=predict_probs(model,Xt); tb=best_thr(Pv,Yv,ts)
    m=metrics(Pt,Yt,tb); m["AP"]=float(average_precision_score(ytrue,Pt.ravel()[idx])); m["iou_image"]=iou_image(Pt,Yt,tb); m["thr"]=tb; m["val_iou"]=best; m["seed"]=seed
    if USE_MLFLOW:
        mlflow.log_metrics({k:v for k,v in m.items() if k not in ("seed",)}); mlflow.log_artifact(ck) if os.path.getsize(ck)<2e8 else None; mlflow.end_run()
    res.append(m); print(f"== AUTO graine {seed}: IoU {m['iou']:.3f} Dice {m['dice']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} IoU/image {m['iou_image']:.3f} AP {m['AP']:.3f} seuil {tb:.2f}")
    del model; torch.cuda.empty_cache()
def ms(k): v=np.array([r[k] for r in res]); return float(v.mean()),float(v.std(ddof=1))
summ={k:ms(k) for k in ["iou","dice","precision","recall","fpr","iou_image","AP"]}
REF=dict(iou=(0.768,0.068),dice=(0.867,0.044),precision=(0.897,0.025),recall=(0.840,0.061),fpr=(0.0156,0.0031),iou_image=(0.704,0.049),AP=(0.928,0.029))  # niveau A, DeepLab, run precedent
print("\n===== RESUME TEST (203 images, 3 graines) : DeepLab AUTOML contre DeepLab reglage manuel (niveau A, run precedent) =====")
for k in summ: print(f"{k:10s} AUTOML {summ[k][0]:.3f} +- {summ[k][1]:.3f}   |   manuel {REF[k][0]:.3f} +- {REF[k][1]:.3f}")
d=summ["iou"][0]-REF["iou"][0]; sd=max(summ["iou"][1],REF["iou"][1])
print(f"ecart d'IoU AUTOML - manuel = {d:+.3f} (ecart-type le plus grand : {sd:.3f}) =>", "ecart du meme ordre que la variation entre graines : pas de preuve d'amelioration" if abs(d)<2*sd else "ecart superieur a 2 ecarts-types : a confirmer avec plus de graines")
json.dump(dict(manual=MANUAL,best=BEST,trials=TRIALS,final_runs=res,summary=summ,reference_niveau_A=REF,epochs_trial=TRIAL_EPOCHS,epochs_final=FINAL_EPOCHS,budget_s=BUDGET_S),open(f"{OUT}/automl_resume.json","w"),indent=1)
# ---------- 5) Archive ----------
with zipfile.ZipFile(f"{OUT}/resultats_automl.zip","w",zipfile.ZIP_DEFLATED) as z:
    for f in ["automl_essais.csv","automl_resume.json","fig_automl_essais.png"]: z.write(f"{OUT}/{f}",f)
    if os.path.isdir(MLRUNS):
        for dp,_,fs in os.walk(MLRUNS):
            for f in fs:
                p=os.path.join(dp,f)
                if os.path.getsize(p)<5e6: z.write(p,os.path.relpath(p,OUT))
print("\nFichiers :",sorted(f for f in os.listdir(OUT) if not f.startswith(".")))
print("Pour voir MLflow chez toi : decompresse resultats_automl.zip, ouvre cmd dans ce dossier, pip install mlflow, puis : mlflow ui  (http://127.0.0.1:5000)")
