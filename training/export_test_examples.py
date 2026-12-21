# ===== Export d'images de TEST FRED (+ vrais masques) pour la demo de l'interface =====
# Meme decoupage que la cellule 25 epoques (aucun entrainement ici). Pas de GPU necessaire.
import os, csv, shutil
from pathlib import Path
import numpy as np
from PIL import Image

OUT="/kaggle/working/tests_fred"; os.makedirs(OUT,exist_ok=True)
DATA="/tmp/FRED_sub"; REPO="CMalone-Jupiter/FRED"; PER_SITE=3

if not os.path.exists(f"{DATA}/flooded"):
    from huggingface_hub import login, snapshot_download
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("UNO_FRED_SYS_INTELLIGENT_PROJECT"))
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA,
        allow_patterns=["flooded/KITTI-style/*/front-imgs/*","flooded/KITTI-style/*/front-labels/*"])

root=Path(DATA)/"flooded/KITTI-style"
test=[]   # (chemin image, chemin masque, site, sequence)
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    site=seq.name.split("_")[0]
    names=sorted(p.name for p in (seq/"front-labels").glob("*.png") if (seq/"front-imgs"/p.name).exists())
    if site.startswith("Mount"): names=names[::4]
    n=len(names)
    if n<20: continue
    a=int(.70*n); g=max(2,int(.03*n)); b=int(.12*n)
    for x in names[a+2*g+b:]:
        test.append((seq/"front-imgs"/x, seq/"front-labels"/x, site, seq.name))
print("images de test (doit etre 203) :", len(test))

# images avec assez d'eau, reparties dans le temps, PER_SITE par site
rows=[]
for site in sorted(set(t[2] for t in test)):
    cand=[]
    for ip,lp,s,sq in test:
        if s!=site: continue
        m=np.array(Image.open(lp))==2
        cand.append((ip,lp,s,sq,float(m.mean())*100))
    cand=[c for c in cand if c[4]>=2.0] or cand
    pick=[cand[int(i)] for i in np.linspace(0,len(cand)-1,min(PER_SITE,len(cand)))]
    for ip,lp,s,sq,pct in pick:
        base=f"{s}_{ip.stem}"
        shutil.copy(ip,f"{OUT}/{base}{ip.suffix}")
        m=(np.array(Image.open(lp))==2).astype(np.uint8)*255
        Image.fromarray(m).save(f"{OUT}/{base}_VRAI_masque.png")
        rows.append([f"{base}{ip.suffix}",s,sq,round(pct,2)])
with open(f"{OUT}/liste.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["image","site","sequence","eau_vraie_pct"]); w.writerows(rows)
for r in rows: print(r)
shutil.make_archive("/kaggle/working/tests_fred","zip",OUT)
print("\nZip :", "/kaggle/working/tests_fred.zip", "(", len(rows), "images )")
