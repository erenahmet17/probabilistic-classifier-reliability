"""2011 ve Ocak 2016'nın girdi dağılımlarını karşılaştıran çapraz tahminler."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from modelleme import BILGI, LR, TOHUM, donusum
from kayma_verisi import GIRDI

SINIR = (.05, 20.)


def denetle(a, kal, yeni):
    for d in (a, kal, yeni):
        if list(d.columns) != GIRDI or d.empty or not d.index.is_unique:
            raise ValueError("Yalnızca 18 girdi ve tekil kredi kimlikleri kullanılabilir.")
    if not a.index.append([kal.index,yeni.index]).is_unique:
        raise ValueError("Kredi kimlikleri ayrık olmalı.")


def aralik_denetimi(a, yeni):
    """Eğitim örnekleminde gözlenen tek değişkenli aralıklar dışındaki kredileri say."""
    satirlar, maskeler = [], {}
    for c in GIRDI:
        x,z = a[c],yeni[c]
        kategori = c in BILGI["kategorik"]
        alt,ust = (np.nan,np.nan) if kategori else (x.min(),x.max())
        dis = ~z.isin(x.dropna()) if kategori else ((z<alt) | (z>ust))
        maskeler[c] = z.notna() & dis
        satirlar.append(dict(alan=c, egitim_alt=alt, egitim_ust=ust,
            egitim_eksik=x.isna().sum(), ocak_eksik=z.isna().sum(),
            aralik_disi=maskeler[c].sum(), ocak_n=len(z)))
    return pd.DataFrame(satirlar), pd.DataFrame(maskeler).any(axis=1)


def katlar(a, kal, yeni):
    """Dönem göstergesi dışında hedef yok. Kalibrasyon kredileri beş eğitimden de ayrıdır."""
    denetle(a,kal,yeni)
    birlesik = pd.concat([a,yeni])
    donem = np.r_[np.zeros(len(a),int),np.ones(len(yeni),int)]
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=TOHUM)
    for kat,(egitim,dis) in enumerate(cv.split(birlesik,donem),1):
        yield kat, birlesik.iloc[egitim], donem[egitim], birlesik.iloc[dis], donem[dis]


def agirliklari_bul(a, kal, yeni):
    """Yeni kredi ve karşılaştırıldığı tüm kalibrasyon kredileri için aynı kat modeli."""
    tahmin, w, kayit = [], [], []
    with threadpool_limits(limits=1, user_api="blas"), warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        for i,xtr,ytr,xval,yval in katlar(a,kal,yeni):
            # 2011'in orijinal kredi riski modeli bu adımda yeniden eğitilmez.
            m = make_pipeline(donusum("deney_2",LR),
                              LogisticRegression(C=1., max_iter=3000,random_state=TOHUM))
            m.fit(xtr,ytr)
            z = m.decision_function(xval)
            n0,n1 = np.bincount(ytr)
            duzeltme = np.log(n0/n1)
            tahmin.append(pd.DataFrame({"kat":i,"donem":yval,"logit":z},index=xval.index))
            for grup,x in (("kal",kal),("ocak",xval[yval==1])):
                lw = m.decision_function(x) + duzeltme
                assert np.isfinite(lw).all()
                w.append(pd.DataFrame({"kat":i,"bolum":grup,"log_w":lw},index=x.index))
            kayit.append(dict(kat=i,egitim_2011=n0,egitim_ocak=n1,ayrik_2011=(yval==0).sum(),
                              ayrik_ocak=yval.sum(),auc=roc_auc_score(yval,z)))
    oof = pd.concat(tahmin)
    w = pd.concat(w).rename_axis("id").reset_index()
    assert oof.index.is_unique and len(oof)==len(a)+len(yeni)
    assert not w.duplicated(["kat","id"]).any()
    assert w[w.bolum=="kal"].groupby("id").size().eq(5).all()
    assert w[w.bolum=="ocak"].id.nunique() == len(yeni)
    return w,pd.DataFrame(kayit),float(roc_auc_score(oof.donem,oof.logit))


def sinirla(log_w, sinir=SINIR):
    """Olasılıkları 1'e yuvarlamadan, log oranı üzerinden sınırla."""
    alt,ust = sinir
    if not (0 < alt <= 1 <= ust and np.isfinite(ust)):
        raise ValueError("Ağırlık sınırı geçersiz.")
    return np.exp(np.clip(log_w,np.log(alt),np.log(ust))).clip(alt,ust)


def agirlik_ozeti(w, sinir=SINIR):
    satirlar = []
    for (kat,bolum),t in w.groupby(["kat","bolum"]):
        lw = t.log_w.to_numpy()
        v = sinirla(lw,sinir)
        satirlar.append(dict(kat=kat,bolum=bolum,n=len(v),altina_dusen=(lw<np.log(sinir[0])).sum(),
            ustune_cikan=(lw>np.log(sinir[1])).sum(),ortalama=v.mean(),ortanca=np.median(v),
            p95=np.quantile(v,.95),en_buyuk=v.max(),etkin_n=v.sum()**2/(v@v)))
    return pd.DataFrame(satirlar)
