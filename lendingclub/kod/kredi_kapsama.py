"""ClinVar ile ortak uyumlu tahmin işlevlerini LendingClub ham skorlarına uygular."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modelleme import DENEYLER, LR, XGB, KOK

ORTAK = Path(__file__).resolve().parents[2] / "kod"
if str(ORTAK) not in sys.path:
    sys.path.insert(0, str(ORTAK))
from analiz_07_aps import karsilastir, ozetle
from kapsama_ozeti import kapsama_ozeti
from uyumlu import (esik, sinif_kosullu_esikler, sinif_kosullu_kume, tahmin_kumesi,
                    uygunsuzluk_skoru)

MODELLER = {LR: "p_lr", XGB: "p_xgb"}


def oku_ham():
    s = pd.read_parquet(KOK / "veri/tahminler/ham_skorlar.parquet",
                        columns=["deney", "id", "tarih", "kume", "y", "p_lr", "p_xgb"])
    assert set(s.deney) == set(DENEYLER) and not s.duplicated(["deney", "id"]).any()
    assert s.groupby("id").kume.nunique().eq(1).all()
    assert set(s.kume) == {"kal", "test", "zamansal"}
    assert s.tarih.eq(pd.Timestamp("2016-01-01")).equals(s.kume.eq("zamansal").astype(bool))
    assert s[s.kume == "zamansal"].deney.eq("deney_2").all()
    assert not s.isna().any().any()
    return s


def ayir(s, ad):
    d = s[s.deney == ad].sort_values("id")
    kal, test = d[d.kume == "kal"], d[d.kume == "test"]
    yil = 2011 if ad == "deney_2" else 2014
    if (len(kal) != len(test) or kal.empty or not kal.tarih.dt.year.eq(yil).all()
            or not test.tarih.dt.year.eq(yil).all() or not d.id.is_unique):
        raise ValueError("Kalibrasyon ve iç test bölümlerini kontrol edin.")
    testler = {"test": test}
    if ad == "deney_2":
        testler["zamansal"] = d[d.kume == "zamansal"]
    return kal, testler


def sabit_bolme(s):
    """Ortak APS kodu her deneyi ayrı özetler. Farklı girdiler tek modelde birleşmez."""
    detay, ozet = [], []
    for ad in DENEYLER:
        kal, testler = ayir(s, ad)
        for model, kolon in MODELLER.items():
            def py(d):
                return d[kolon].to_numpy(float), d.y.to_numpy(int)
            t = karsilastir("LendingClub", model, py(kal),
                            {isim: py(d) for isim, d in testler.items()})
            detay.append(t.assign(deney=ad))
            ozet.append(ozetle(t).assign(deney=ad))
    return pd.concat(detay, ignore_index=True), pd.concat(ozet, ignore_index=True)


def tekrarli_bolme(s, tekrar=100, alfa=.05):
    """Aynı yıl ve sabit modellerde kal/test atamasına duyarlılık. Ocak 2016 katılmaz."""
    detay, ozet = [], []
    for ad in DENEYLER:
        kal, testler = ayir(s, ad)
        d = pd.concat([kal, testler["test"]]).sort_values("id")
        yil = 2011 if ad == "deney_2" else 2014
        assert d.tarih.dt.year.eq(yil).all()
        y = d.y.to_numpy(int)
        olasilik = {m: d[c].to_numpy(float) for m,c in MODELLER.items()}
        satirlar = []
        for tohum in range(tekrar):
            rng = np.random.default_rng([tohum, 2, yil])
            a, b = np.split(rng.permutation(len(d)), 2)
            ya, yb = y[a], y[b]
            for model, p in olasilik.items():
                pa, pb = p[a], p[b]
                q = esik(uygunsuzluk_skoru(pa, ya), alfa)
                q0, q1 = sinif_kosullu_esikler(pa, ya, alfa)
                for yontem, k in [("standart", tahmin_kumesi(pb, q)),
                                   ("sınıf koşullu", sinif_kosullu_kume(pb, q0, q1))]:
                    dogru = k[np.arange(len(yb)), yb]
                    for isim, maske in [("tümü", yb >= 0), ("ödenen", yb == 0),
                                        ("temerrüt", yb == 1)]:
                        satirlar.append({"model": model, "yöntem": yontem, "tohum": tohum,
                                         "alt grup": isim, "n": int(maske.sum()),
                                         "kapsanan": int(dogru[maske].sum())})
        kayit, tablo = kapsama_ozeti(satirlar, alfa)
        detay.append(kayit.assign(deney=ad))
        ozet.append(tablo.assign(deney=ad))
    return pd.concat(detay, ignore_index=True), pd.concat(ozet, ignore_index=True)
