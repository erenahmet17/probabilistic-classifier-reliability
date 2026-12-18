"""LendingClub modelleri için ortak veri, dönüşüm ve değerlendirme işlevleri."""

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

KOK = Path(__file__).resolve().parents[1]
HAZIR = KOK / "veri" / "hazir"
CIKTI = KOK / "ciktilar"
BILGI = json.loads((HAZIR / "ozellikler.json").read_text(encoding="utf-8"))
TOHUM = BILGI["tohum"]
DENEYLER = list(BILGI["ozellikler"])
LR = "Lojistik regresyon"
XGB = "XGBoost"
OLCUT = ["auc", "brier", "log_kayip", "ece10"]
AGACLAR = [100, 200, 400]
LR_AYAR = ([{"C": c, "ceza": "L2"} for c in (.001, .01, .1, 1., 10.)] +
           [{"C": c, "ceza": "L1"} for c in (.001, .003, .01, .03, .1)])
XGB_AYAR = [{"max_depth": d, "min_child_weight": w} for d, w in
            product([2, 3, 5], [5, 30])]


def oku(deney, egitim=True):
    """Özellikler beyaz listeden seçilir. Varsayılan olarak sadece eğitim satırları okunur."""
    kolonlar = BILGI["ozellikler"][deney]
    anahtarlar = BILGI["anahtarlar"]
    assert not set(kolonlar).intersection(anahtarlar)
    islem = "==" if egitim else "!="
    df = pd.read_parquet(HAZIR / BILGI["dosyalar"][deney], columns=anahtarlar + kolonlar,
                         filters=[("kume", islem, "egitim")]).reset_index(drop=True)
    assert len(df) and df["id"].is_unique and df["kume"].eq("egitim").eq(egitim).all()
    return df[anahtarlar].copy(), df[kolonlar], df["y"].to_numpy(dtype=int)


def kat_no(y):
    """Doğrulama katları 1'den 5'e numaralanır."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)
    numara = np.zeros(len(y), dtype=int)
    for i, (_, dog) in enumerate(cv.split(np.zeros(len(y)), y), 1):
        assert not numara[dog].any()
        numara[dog] = i
    assert numara.min() == 1 and numara.max() == 5
    return numara


def donusum(deney, model):
    """Dönüşüm, fit çağrısında verilen eğitim satırları üzerinde öğrenilir."""
    kategorik = BILGI["kategorik"]
    sayisal = [s for s in BILGI["ozellikler"][deney] if s not in kategorik]
    if model == LR:
        sayi = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler())
    elif model == XGB:
        sayi = "passthrough"
    else:
        raise ValueError(model)
    kategori = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("sayisal", sayi, sayisal), ("kategori", kategori, kategorik)],
                             remainder="drop", sparse_threshold=0)


def tahminci(model, ayar):
    if model == LR:
        l1 = ayar["ceza"] == "L1"
        return LogisticRegression(C=ayar["C"], l1_ratio=float(l1),
                                  solver="liblinear" if l1 else "lbfgs",
                                  max_iter=3000, random_state=TOHUM)
    if model == XGB:
        return XGBClassifier(**ayar, objective="binary:logistic", eval_metric="logloss",
                             learning_rate=.05, reg_lambda=5, subsample=.8, colsample_bytree=.8,
                             tree_method="hist", random_state=TOHUM, n_jobs=4)
    raise ValueError(model)


def olc(y, p):
    """Ham olasılıklarda ECE için 10 eşit genişlikli skor aralığı kullanılır."""
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Olasılık dizisi geçersiz.")
    kutu = np.minimum((10 * p).astype(int), 9)
    ece = np.abs(np.bincount(kutu, weights=y-p, minlength=10)).sum() / len(p)
    return {"auc": roc_auc_score(y, p), "brier": np.mean((p-y)**2),
            "log_kayip": log_loss(y, p), "ece10": ece}


def kat_sonuclari(deney, x, y, kat, model, katlar=range(1, 6)):
    """Her doğrulama gözlemi için, onu eğitimde görmemiş tahmincinin skorunu ölç."""
    for i in katlar:
        tr, dog = kat != i, kat == i
        on = donusum(deney, model)
        xtr = on.fit_transform(x.loc[tr])
        xdog = on.transform(x.loc[dog])
        ortak = {"deney": deney, "model": model, "kat": i,
                 "n_egitim": int(tr.sum()), "n_dogrulama": int(dog.sum())}
        if model == LR:
            for ayar in LR_AYAR:
                m = tahminci(model, ayar).fit(xtr, y[tr])
                if m.n_iter_.max() >= m.max_iter:
                    raise RuntimeError(f"Yakınsama sağlanamadı. {deney}, kat {i}, {ayar}")
                p = m.predict_proba(xdog)[:, 1]
                yield {**ortak, "ayar": json.dumps(ayar), **olc(y[dog], p)}
        else:
            # Erken durdurma yok. Sabit parametrelerde ilk n ağacı tek eğitimden al.
            for ayar in XGB_AYAR:
                m = tahminci(model, {**ayar, "n_estimators": max(AGACLAR)}).fit(xtr, y[tr])
                for n in AGACLAR:
                    aday = {**ayar, "n_estimators": n}
                    p = m.predict_proba(xdog, iteration_range=(0, n))[:, 1]
                    yield {**ortak, "ayar": json.dumps(aday), **olc(y[dog], p)}


def tek_kat(deney, x, y, kat, i):
    """Tek bir katta her adayı aynı satırlar üzerinde değerlendir."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        return [satir for model in (LR, XGB)
                for satir in kat_sonuclari(deney, x, y, kat, model, [i])]


def sec(detay):
    """Her girdi listesi ve algoritma için ortalama AUC en büyük, eşitlikte Brier en küçük."""
    grup = ["deney", "model", "ayar"]
    assert not detay.duplicated(grup + ["kat"]).any()
    assert detay.groupby(grup)["kat"].nunique().eq(5).all()
    assert np.isfinite(detay[OLCUT]).all().all()
    ozet = detay.groupby(grup, sort=False)[OLCUT].agg(["mean", "std"])
    ozet.columns = [f"{ad}_{'ort' if tip == 'mean' else 'ss'}" for ad, tip in ozet.columns]
    ozet = ozet.reset_index().sort_values(["deney", "model", "auc_ort", "brier_ort", "ayar"],
                                          ascending=[True, True, False, True, True], ignore_index=True)
    secilen = ozet.drop_duplicates(["deney", "model"]).copy()
    fark = secilen.pivot(index="deney", columns="model", values="auc_ort")
    secilen["xgb_eksi_lr_auc"] = secilen["deney"].map(fark[XGB] - fark[LR])
    secilen["oncelikli"] = secilen["model"].eq(np.where(secilen["xgb_eksi_lr_auc"] >= .005, XGB, LR))
    return ozet, secilen.reset_index(drop=True)
