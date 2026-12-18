"""Karar kurallarını skorlarla kurar, sonuçları ayrılmış test kayıtlarında ölçer."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from modelleme import TOHUM
from kalibrasyon import YONTEM
from kredi_tahsilat import SKOR

ORTAK = Path(__file__).resolve().parents[2] / "kod"
if str(ORTAK) not in sys.path:
    sys.path.insert(0, str(ORTAK))
from karar import bayes_esigi, karar_ver, en_iyi_esik, hata_sayilari, maliyet

ORANLAR = (1, 2, 5, 10, 20)
ANAHTAR = ["deney", "kume", "model"]


def oranlari_ogren(kal):
    """Kredi başına sonuç oranı. Her krediye eşit ağırlık verilir."""
    if (kal.empty or not kal.kume.eq("kal").all() or not kal.id.is_unique or
            set(kal.y) != {0, 1} or kal.donem.nunique() != 1 or
            kal.donem.iloc[0] not in (2011,2014) or not np.isfinite(kal.oran).all()):
        raise ValueError("Aynı geliştirme döneminin kalibrasyon kayıtları gerekli.")
    kazanc = kal.loc[kal.y == 0, "oran"]
    kayip = -kal.loc[kal.y == 1, "oran"]
    fp, fn = float(kazanc.mean()), float(kayip.mean())
    if min(fp, fn) <= 0:
        raise ValueError("Bu maliyet modeli iki pozitif ortalama gerektirir.")
    return {"yil": int(kal.donem.iloc[0]), "n0": len(kazanc), "n1": len(kayip),
            "c_fp": fp, "c_fn": fn, "r": fn/fp, "esik": bayes_esigi(fp,fn)}


def test_verisi(tutar):
    s = pd.read_parquet(SKOR / "kalibrasyon_test.parquet")
    assert set(s.kume) == {"test","zamansal"}
    assert not s.duplicated(["deney","model","id"]).any()
    assert not s.id.isin(tutar.loc[tutar.kume == "kal","id"]).any()
    k = ["id","tarih","kume","y"]
    test = tutar[tutar.kume != "kal"]
    d = s.merge(test[k + ["funded_amnt","nakit"]], on=k, how="left", validate="many_to_one")
    assert not d.isna().any().any() and d.id.nunique() == len(test)
    assert d[list(YONTEM.values())].apply(lambda a: a.between(0,1)).all().all()
    return d


def politika(p, fp, fn):
    """Kararda yalnızca skor ve daha önce belirlenmiş maliyetler kullanılır."""
    return karar_ver(p, bayes_esigi(fp, fn))


def karsilastir(p, y, fp, fn):
    """Tahmini beklenen maliyet ile etiketten gözlenen sabit maliyeti ayır."""
    t = bayes_esigi(fp, fn)
    ret = politika(p, fp, fn)
    sabit = karar_ver(p, .5)
    n_fp, n_fn = hata_sayilari(y, ret)
    gozlenen = maliyet(y, ret, fp, fn)
    baz = maliyet(y, sabit, fp, fn)
    beklenen = np.where(ret, (1-p)*fp, p*fn)
    diger = np.where(sabit, (1-p)*fp, p*fn)
    # Bu satırdaki eşik yalnızca geriye dönük kıyaslama içindir.
    tk, alt = en_iyi_esik(p, y, fp, fn)
    assert gozlenen >= alt-1e-12 and beklenen.sum() <= diger.sum()+1e-10
    return {"n": len(y), "c_fp": fp, "c_fn": fn, "r": fn/fp, "esik": t,
            "fp": n_fp, "fn": n_fn, "ret": int(ret.sum()), "onay": int((ret == 0).sum()),
            "beklenen_toplam": beklenen.sum(), "beklenen_toplam_05": diger.sum(),
            "beklenen_ort": beklenen.mean(), "gozlenen_toplam": n_fp*fp + n_fn*fn,
            "gozlenen_ort": gozlenen, "gozlenen_05": baz, "fark_05": gozlenen-baz,
            "hepsi_onay": y.mean()*fn, "hepsi_ret": (1-y.mean())*fp,
            "test_en_iyi_esik": tk, "test_alt_sinir": alt, "pismanlik": gozlenen-alt}


def nakit_karsilastir(p, d, fp, fn):
    """Geriye dönük nominal dolar toplamı. Reddedilenlere sıfır atanır."""
    sonuc = d.nakit.to_numpy(float)
    kabul = politika(p, fp, fn) == 0
    kabul05 = karar_ver(p, .5) == 0
    verilen = d.funded_amnt.to_numpy(float)[kabul].sum()
    a = np.where(kabul, sonuc, 0.)
    b = np.where(kabul05, sonuc, 0.)
    satir = {"n": len(p), "esik": bayes_esigi(fp, fn), "onay": kabul.sum(),
             "onay_05": kabul05.sum(), "fonlanan_usd": verilen, "hepsi_onay_usd": sonuc.sum(),
             "esik_usd": a.sum(), "sabit_05_usd": b.sum(),
             "fark_hepsi_usd": (a-sonuc).sum(), "fark_05_usd": (a-b).sum(),
             "reddedilen_pozitif_usd": sonuc[(~kabul) & (sonuc>0)].sum(),
             "reddedilen_kayip_usd": -sonuc[(~kabul) & (sonuc<0)].sum()}
    return satir, np.column_stack((a-sonuc, a-b))


def araliklar(fark, yil, tekrar=1000):
    """Kredi başına farkları aynı kredi kimliklerini birlikte örnekleyerek değerlendir."""
    rng = np.random.default_rng([TOHUM, 6, yil, tekrar])
    n, m = fark.shape
    tekrarlar = np.empty((tekrar, m))
    for i in range(tekrar):
        w = np.bincount(rng.integers(n,size=n), minlength=n)
        tekrarlar[i] = np.einsum("i,ij->j", w, fark)/n
    return np.quantile(tekrarlar, [.025,.975], axis=0)


def degerlendir(test, esikler):
    if set(test.kume) != {"test", "zamansal"} or set(esikler.yil) != {2011, 2014}:
        raise ValueError("İki yılın kuralları ile iç ve zamansal testler gerekli.")
    maliyetler = esikler.set_index("yil", verify_integrity=True)
    senaryo, sabit, nakit = [], [], []
    for (ad, kume, model), d in test.groupby(ANAHTAR, sort=False):
        d = d.sort_values("id")
        yil = 2011 if ad == "deney_2" else 2014
        assert d.tarih.dt.year.eq(2016 if kume == "zamansal" else yil).all()
        fp, fn = maliyetler.loc[yil, ["c_fp","c_fn"]]
        y = d.y.to_numpy(int)
        satirlar, farklar = [], []
        for yontem, kolon in YONTEM.items():
            p = d[kolon].to_numpy(float)
            etiket = dict(deney=ad, kume=kume, model=model, yontem=yontem, kal_yili=yil)
            for r in ORANLAR:
                senaryo.append({**etiket, **karsilastir(p,y,1.,r)})
            sabit.append({**etiket, **karsilastir(p,y,fp,fn)})
            satir, fark = nakit_karsilastir(p,d,fp,fn)
            satirlar.append({**etiket, **satir})
            farklar.append(fark)
        alt, ust = araliklar(np.column_stack(farklar), 201601 if kume == "zamansal" else yil)
        for i, satir in enumerate(satirlar):
            for j, baz in enumerate(("hepsi", "05")):
                satir[f"ortalama_fark_{baz}"] = satir[f"fark_{baz}_usd"]/len(d)
                satir[f"alt95_{baz}"], satir[f"ust95_{baz}"] = alt[2*i+j], ust[2*i+j]
            nakit.append(satir)
    return tuple(pd.DataFrame(t) for t in (senaryo, sabit, nakit))


def karar_degisimleri(test, esikler):
    """0,5 ile maliyet eşiği arasındaki karar değişimlerini sınıflara ayır."""
    satir = []
    for (ad, kume, model), d in test.groupby(ANAHTAR, sort=False):
        yil = 2011 if ad == "deney_2" else 2014
        k = esikler.set_index("yil").loc[yil]
        for yontem, kolon in YONTEM.items():
            p = d[kolon].to_numpy(float)
            # +1 yeni onay, -1 yeni ret. Eşitlik her iki eşikte de ret.
            fark = karar_ver(p, .5) - politika(p, k.c_fp, k.c_fn)
            for y in (0,1):
                sec = (fark != 0) & (d.y.to_numpy() == y)
                z = d.loc[sec, "nakit"] / d.loc[sec, "funded_amnt"]
                yon = fark[sec]
                satir.append(dict(deney=ad, kume=kume, model=model, yontem=yontem, y=y,
                    n=len(d), ek_ret=int((yon == -1).sum()), ek_onay=int((yon == 1).sum()),
                    kal_ortalama=k.c_fp if y==0 else -k.c_fn,
                    gercek_ortalama=z.mean(), anapara_usd=d.loc[sec,"funded_amnt"].sum(),
                    sabit_oran_katkisi=yon.sum()*(k.c_fp if y==0 else -k.c_fn)/len(d),
                    gozlenen_oran_katkisi=(yon*z).sum()/len(d),
                    nakit_katkisi_usd=(yon*d.loc[sec,"nakit"]).sum()))
    return pd.DataFrame(satir)
