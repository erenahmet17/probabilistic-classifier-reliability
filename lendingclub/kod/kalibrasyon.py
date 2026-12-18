"""Ham olasılıklardan global Platt ve izotonik dönüşümler, test ölçümleri."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from modelleme import LR, XGB, TOHUM, olc

KOLON = {LR: "p_lr", XGB: "p_xgb"}
YONTEM = {"Ham": "ham", "Platt": "platt", "İzotonik": "izotonik"}
EPS = 1e-6


def logit(p):
    """ClinVar ile aynı sayısal sınırlar. Sadece Platt girdisi için geçerli."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    return np.log(p / (1-p)).reshape(-1, 1)


def ogren(kal, model):
    """Yalnızca tek deneyin ayrılmış kalibrasyon kredilerini kabul eder."""
    if (kal.empty or not kal.kume.eq("kal").all() or not kal.id.is_unique
            or kal.deney.nunique() != 1 or set(kal.y) != {0, 1}):
        raise ValueError("Tek deneyin iki sınıfı da içeren kalibrasyon verisi gerekli.")
    ad = kal.deney.iloc[0]
    yil = {"deney_1_A": 2014, "deney_1_B": 2014, "deney_2": 2011}[ad]
    if not kal.tarih.dt.year.eq(yil).all():
        raise ValueError("Kalibrasyon yılı yanlış.")
    p, y = kal[KOLON[model]].to_numpy(float), kal.y.to_numpy(int)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Ham olasılıklar geçersiz.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        lr = LogisticRegression(C=1e10, max_iter=1000).fit(logit(p), y)
    ir = IsotonicRegression(y_min=0., y_max=1., out_of_bounds="clip").fit(p, y)
    return {"deney": ad, "model": model, "platt": lr, "izotonik": ir}


def uygula(donusum, test):
    """Skor üretirken etiket gerekmez. Kalibrasyon bölümüne tahmin yazılmaz."""
    if (test.empty or not test.deney.eq(donusum["deney"]).all()
            or not test.kume.isin(["test", "zamansal"]).all() or not test.id.is_unique):
        raise ValueError("Değerlendirme verisi ile dönüşüm eşleşmiyor.")
    p = test[KOLON[donusum["model"]]].to_numpy(float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Ham olasılıklar geçersiz.")
    out = test[["deney", "id", "tarih", "kume"]].copy()
    out["model"] = donusum["model"]
    out["ham"] = p
    out["platt"] = donusum["platt"].predict_proba(logit(p))[:, 1]
    out["izotonik"] = donusum["izotonik"].predict(p)
    return out


def kutular(y, p, m):
    """ECE'yi oluşturan eşit genişlikteki kutular, boş olanlar dahil."""
    k = np.minimum((m*p).astype(int), m-1)
    n = np.bincount(k, minlength=m)
    poz = np.bincount(k, weights=y, minlength=m)
    tahmin = np.bincount(k, weights=p, minlength=m)
    fark = np.abs(poz-tahmin) / len(y)
    payda = np.where(n == 0, np.nan, n)
    return pd.DataFrame({"alt": np.arange(m)/m, "ust": np.arange(1,m+1)/m, "n": n,
                         "pozitif": poz.astype(int), "ortalama": tahmin/payda,
                         "gozlenen": poz/payda, "ece_katkisi": fark})


def olcumler(d):
    """Tüm yöntemler aynı gözlemler üzerinde değerlendirilir."""
    y = d.y.to_numpy(int)
    for ad, kolon in YONTEM.items():
        p = d[kolon].to_numpy(float)
        olcum = olc(y, p)
        kutu = kutular(y, p, 10)
        np.testing.assert_allclose(kutu.ece_katkisi.sum(), olcum["ece10"], atol=1e-13)
        yanlis = ((p == 0) & (y == 1)) | ((p == 1) & (y == 0))
        yield ({"yontem": ad, "n": len(y), "pozitif": y.sum(), "oran": y.mean(),
                "ort_skor": p.mean(), "skor_eksi_oran": p.mean()-y.mean(), **olcum,
                "ece5": kutular(y, p, 5).ece_katkisi.sum(),
                "ece20": kutular(y, p, 20).ece_katkisi.sum(),
                "p_sifir": int((p == 0).sum()), "p_bir": int((p == 1).sum()),
                "yanlis_uc": int(yanlis.sum())}, kutu.assign(yontem=ad))


def brier_farklari(d, tohum, tekrar=1000):
    """Aynı test kredilerinde Brier(yöntem) − Brier(ham). Düşüş iyileşmedir."""
    y = d.y.to_numpy(int)
    fark = np.column_stack([(d[c].to_numpy(float)-y)**2 - (d.ham.to_numpy(float)-y)**2
                            for c in ("platt", "izotonik")])
    rng = np.random.default_rng([TOHUM, tohum, tekrar])
    tahmin = np.empty((tekrar, 2))
    for i in range(tekrar):
        w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        tahmin[i] = np.einsum("i,ij->j", w, fark) / len(y)
    alt, ust = np.quantile(tahmin, [.025, .975], axis=0)
    return pd.DataFrame({"yontem": ["Platt", "İzotonik"], "degisim": fark.mean(axis=0),
                         "alt_95": alt, "ust_95": ust, "tekrar": tekrar})


def risk_gruplari(d):
    """Ham skorun onda birlikleri. Sınırda eşit skorlar aynı grupta tutulur."""
    grup = pd.qcut(d.ham, 10, labels=False, duplicates="drop")
    ozet = d.groupby(grup.rename("grup")).agg(
        n=("y", "size"), pozitif=("y", "sum"), gozlenen=("y", "mean"),
        ham=("ham", "mean"), platt=("platt", "mean"), izotonik=("izotonik", "mean"),
        ham_alt=("ham", "min"), ham_ust=("ham", "max")).reset_index()
    ozet.grup += 1
    n, r, z = ozet.n, ozet.gozlenen, 1.959963984540054
    orta = (r+z*z/(2*n))/(1+z*z/n)
    pay = z*np.sqrt(r*(1-r)/n+z*z/(4*n*n))/(1+z*z/n)
    return ozet.assign(alt_95=orta-pay, ust_95=orta+pay)
