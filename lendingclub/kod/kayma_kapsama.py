"""Sabit ve ağırlıklı eşiklerle değerlendirme. Tahmin aşaması Ocak etiketlerini almaz."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from kayma_agirlik import SINIR, sinirla
from modelleme import KOK, LR, XGB

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"kod"))
from uyumlu import (agirlikli_esikler, esik, sinif_kosullu_esikler, uygunsuzluk_skoru)

SKOR = KOK / "veri/tahminler/ham_skorlar.parquet"
MODELLER = {LR:"p_lr", XGB:"p_xgb"}
YONTEM = ("Standart", "Sınıf koşullu", "Ağırlıklı")
HEDEFLER = (90,95,99)
SINIRLAR = {"Ana":SINIR, "Geniş":(.01,100.), "Sınırsız":None}


def ham_oku(kume, kolonlar):
    d = pd.read_parquet(SKOR,columns=["id"]+kolonlar,
            filters=[("deney","==","deney_2"),("kume","==",kume)]).set_index("id")
    assert d.index.is_unique
    return d.sort_index()


def skorlar():
    kal = ham_oku("kal",["y","p_lr","p_xgb"])
    ocak = ham_oku("zamansal",["p_lr","p_xgb"])
    assert len(kal)==2820 and len(ocak)==22308 and not kal.index.isin(ocak.index).any()
    return kal,ocak


def agirlik(log_w, sinir):
    if sinir is not None:
        return sinirla(log_w,sinir)
    w = np.exp(log_w)
    if not (np.isfinite(w).all() and (w>0).all()):
        raise ValueError("Sınır uygulanmamış ağırlık geçersiz.")
    return w


def kat_agirliklari(w, kal_id, yeni_id):
    """Skorların sırasını kredi kimliğine göre kur. Dönem kimlikleri karışamaz."""
    ayrim = []
    for kat,d in w.groupby("kat"):
        eski = d[d.bolum=="kal"].set_index("id")
        yeni = d[d.bolum=="ocak"].set_index("id")
        assert eski.index.is_unique and yeni.index.is_unique
        yeni = yeni[yeni.index.isin(yeni_id)]
        assert len(eski)==len(kal_id) and kal_id.isin(eski.index).all()
        ayrim.append((kat, yeni_id.get_indexer(yeni.index),
                      eski.loc[kal_id,"log_w"].to_numpy(),yeni.log_w.to_numpy()))
    tum = np.concatenate([d[1] for d in ayrim])
    np.testing.assert_array_equal(np.sort(tum), np.arange(len(yeni_id)))
    return ayrim


def esik_hesapla(s, ayrim, n, alfa, sinir):
    """Her yeni kredi kendi katındaki 2011 kalibrasyon ağırlıklarıyla eşlenir."""
    q = np.empty(n)
    for _,sira,lk,ly in ayrim:
        q[sira] = agirlikli_esikler(s,agirlik(lk,sinir),agirlik(ly,sinir),alfa)
    return q


def tahminler(kal, ocak, w):
    """Gerçek yeni etiketlere erişmeden tüm eşikleri ve tahmin kümelerini tamamla."""
    if set(ocak.columns)!=set(MODELLER.values()) or not ocak.index.is_unique:
        raise ValueError("Ocak için yalnızca iki ham skor gereklidir.")
    if not kal.index.is_unique or kal.index.isin(ocak.index).any():
        raise ValueError("Kalibrasyon ve değerlendirme kimlikleri ayrık olmalı.")
    sonuc = {}
    y = kal.y.to_numpy(int)
    ayrim = kat_agirliklari(w,kal.index,ocak.index)
    for model,kolon in MODELLER.items():
        p0,p = kal[kolon].to_numpy(float),ocak[kolon].to_numpy(float)
        s = uygunsuzluk_skoru(p0,y)
        for hedef in HEDEFLER:
            alfa = (100-hedef)/100
            q = esik(s,alfa)
            q0,q1 = sinif_kosullu_esikler(p0,y,alfa)
            aday = [("Standart","Ana",q,q),("Sınıf koşullu","Ana",q0,q1)]
            for ad,sinir in SINIRLAR.items():
                qw = esik_hesapla(s,ayrim,len(p),alfa,sinir)
                aday.append(("Ağırlıklı",ad,qw,qw))
            for yontem,ad,a,b in aday:
                sonuc[model,hedef,yontem,ad] = pd.DataFrame(
                    {"q0":a,"q1":b,"sifir":p<=a,"bir":1-p<=b}, index=ocak.index)
    return sonuc


def olc(t, y):
    y = y.loc[t.index].to_numpy(int)
    a,b = t.sifir.to_numpy(),t.bir.to_numpy()
    dogru = np.where(y==1,b,a)
    return dict(n=len(y), n1=y.sum(), kapsanan=dogru.sum(), kapsanan_1=b[y==1].sum(),
                kapsama=dogru.mean(), kapsama_0=a[y==0].mean(), kapsama_1=b[y==1].mean(),
                tek=(a^b).mean(), iki=(a&b).mean(), bos=(~(a|b)).mean(),
                ort_boyut=a.mean()+b.mean(), q0_min=t.q0.min(), q0_max=t.q0.max(),
                q1_min=t.q1.min(), q1_max=t.q1.max(), sonsuz=int(np.isinf(t.q1).sum()))


def degerlendir(tahmin, y):
    sonuc = []
    for (model,hedef,yontem,ad),t in tahmin.items():
        if not t.index.equals(y.index) or set(y.unique()) != {0,1}:
            raise ValueError("Değerlendirme etiketleri ve tahmin kimlikleri eşleşmiyor.")
        baz = tahmin[model,hedef,"Standart","Ana"]
        once = np.where(y==1,baz.bir,baz.sifir)
        sonra = np.where(y==1,t.bir,t.sifir)
        sonuc.append(dict(model=model,hedef=hedef,yontem=yontem,sinir=ad,**olc(t,y),
                           ek_kapsanan=(sonra&~once).sum(), kapsamadan_cikan=(once&~sonra).sum()))
    return pd.DataFrame(sonuc)


def esik_denetimi(kal, ocak, w, tahmin):
    """Ana ağırlık sınırında düşük hedefteki sıçramayı ve örnek kapsamını incele."""
    satirlar = []
    y = kal.y.to_numpy(int)
    for kat,ix,lk,ly in kat_agirliklari(w,kal.index,ocak.index):
        wk,wy = agirlik(lk,SINIR),agirlik(ly,SINIR)
        for model,kolon in MODELLER.items():
            s = uygunsuzluk_skoru(kal[kolon].to_numpy(float),y)
            p = ocak[kolon].to_numpy(float)[ix]
            for hedef in HEDEFLER:
                q = tahmin[model,hedef,"Ağırlıklı","Ana"].q1.to_numpy()[ix]
                satirlar.append(dict(kat=kat,model=model,hedef=hedef,n=len(ix),
                    kal_pozitif=y.mean(),agirlikli_pozitif=np.average(y,weights=wk),
                    en_az_yarim_alti=wk[s<=.5].sum()/(wk.sum()+wy.max()),
                    q_min=q.min(),q_max=q.max(),ham_max=p.max(),en_dusuk_bir_skoru=(1-p).min(),
                    bir_etiketini_iceren=((1-p)<=q).sum()))
    return pd.DataFrame(satirlar)
