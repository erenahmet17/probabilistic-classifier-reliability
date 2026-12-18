"""Bölüm 5.5: ClinVar sürümleri arası zamansal doğrulama ve dağılım kayması.

Temmuz 2026 verisiyle eğitilen model, Ekim sürümünde etiketli çalışma kümesine
katılan 4.541 varyantta değerlendirilir. Bunların 4.364'ünün son değerlendirmesi
(LastEvaluated) 1 Temmuz 2026'dan öncedir.

Yıl dilimleri aynı Ekim kümesinin alt gruplarıdır. ACI geriye dönük bir simülasyondur.
Varyantlar son değerlendirme tarihine göre sıralanır ve her tahminden hemen sonra
gerçek etiketin öğrenildiği varsayılır. Kayıtların ClinVar'a giriş sırası bilinmiyor.

Karşılaştırılan yöntemler
    standart         : kal kümesinden sabit q̂
    sınıf koşullu    : kal kümesinden sınıf başına sabit q̂ (etiket oranı kaymasına dayanıklı)
    ACI              : α'yı gözlenen hatalara göre çevrimiçi güncelleyen uyarlanabilir uyumlu çıkarım
    ağırlıklı        : kal örnekleri, Ekim/kal yoğunluk oranıyla ağırlıklandırılır (Tibshirani ve ark., 2019)
Kalibrasyon ve Ekim kümelerinde aynı ham XGBoost olasılığı kullanılır. Ağırlıklar
ham skorun logiti ve karesi üzerinden kestirilir.

Çalıştır (cdtp klasöründen):
    python kod/analiz_05_zamansal.py
Çıktılar:
    ciktilar/tablo_5_6_zamansal_dilimler.csv
    ciktilar/tablo_5_7_kayma_yontemleri.csv
    ciktilar/sekil_5_6_zamansal.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import grafikler  # noqa: F401
import veri
from metrikler import brier, ece
from uyumlu import (
    aci, agirlikli_esikler, esik, kapsama, kume_turleri, ortalama_boyut, sinif_kosullu_esikler,
    sinif_kosullu_kume, tahmin_kumesi, uygunsuzluk_skoru,
)

CIKTI = Path(__file__).resolve().parents[1] / "ciktilar"
ALFA = 0.05
GAMMA = 0.005
PENCERE = 400


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def yogunluk_orani(p_kal, p_yeni):
    """w(p) = dP_yeni / dP_kal, logit(p) ve karesi üzerinde lojistik regresyonla (kal = 0, yeni = 1)."""
    z = np.concatenate([logit(p_kal), logit(p_yeni)])
    X = np.column_stack([z, z**2])
    etiket = np.r_[np.zeros(len(p_kal)), np.ones(len(p_yeni))]
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, etiket)

    def w(p):
        zz = logit(p)
        olas = lr.predict_proba(np.column_stack([zz, zz**2]))[:, 1]
        return np.clip(olas / (1 - olas) * len(p_kal) / len(p_yeni), 0.05, 20)

    return w


def ozet(kume, y):
    t = kume_turleri(kume)
    return {"kapsama": kapsama(kume, y), "kapsama P": kapsama(kume[y == 1], y[y == 1]),
            "kapsama B": kapsama(kume[y == 0], y[y == 0]), "ort. boyut": ortalama_boyut(kume),
            "{0,1}": t["{0,1}"], "boş": t["boş"]}


def main():
    CIKTI.mkdir(exist_ok=True)
    k = veri.kumeler()
    p_kal, y_kal = veri.diziler(k["kal"], veri.HAM)
    s_kal = uygunsuzluk_skoru(p_kal, y_kal)

    ekim = k["ekim"].copy()
    # Aynı gün değerlendirilen varyantlarda dosya sırası korunur. Bu sıra simülasyona özgüdür.
    ekim["tarih"] = pd.to_datetime(ekim["LastEvaluated"], errors="coerce")
    ekim = ekim.sort_values("tarih", kind="stable").reset_index(drop=True)
    p, y = veri.diziler(ekim, veri.HAM)

    # --- kümeler ---------------------------------------------------------------------------------------
    q = esik(s_kal, ALFA)
    q0, q1 = sinif_kosullu_esikler(p_kal, y_kal, ALFA)
    w = yogunluk_orani(p_kal, p)
    qw = agirlikli_esikler(s_kal, w(p_kal), w(p), ALFA)
    kumeler = {
        "standart": tahmin_kumesi(p, q),
        "sınıf koşullu": sinif_kosullu_kume(p, q0, q1),
        "ACI": aci(s_kal, p, y, ALFA, GAMMA)[0],
        "ağırlıklı": np.column_stack([p <= qw, 1 - p <= qw]),
    }
    _, alfa_izi = aci(s_kal, p, y, ALFA, GAMMA)
    print(f"Ağırlıklar: kal ort. {w(p_kal).mean():.3f}, Ekim ort. {w(p).mean():.3f}, "
          f"ağırlıklı q̂ aralığı [{qw.min():.3f}, {qw.max():.3f}] (standart q̂ = {q:.3f})\n")

    # --- Ekim kümesinde son değerlendirme yılına göre alt gruplar ---------------------------------------
    yil = ekim["tarih"].dt.year
    dilim = np.where(yil <= 2023, "≤2023", yil.astype(str))
    s1 = []
    for d in ["≤2023", "2024", "2025", "2026"]:
        m = dilim == d
        satir = {"dilim": d, "n": int(m.sum()), "patojenik oranı": y[m].mean(), "ort. tahmin": p[m].mean(),
                 "ROC-AUC": roc_auc_score(y[m], p[m]), "Brier": brier(p[m], y[m]), "ECE": ece(p[m], y[m])}
        for ad, kume in kumeler.items():
            satir[f"kapsama {ad}"] = kapsama(kume[m], y[m])
        s1.append(satir)
    m = np.ones(len(y), dtype=bool)
    s1.append({"dilim": "tümü", "n": len(y), "patojenik oranı": y.mean(), "ort. tahmin": p.mean(),
               "ROC-AUC": roc_auc_score(y, p), "Brier": brier(p, y), "ECE": ece(p, y),
               **{f"kapsama {ad}": kapsama(kume, y) for ad, kume in kumeler.items()}})
    t1 = pd.DataFrame(s1)
    t1.to_csv(CIKTI / "tablo_5_6_zamansal_dilimler.csv", index=False, float_format="%.4f")

    t2 = pd.DataFrame([{"yöntem": ad, **ozet(kume, y)} for ad, kume in kumeler.items()])
    t2.to_csv(CIKTI / "tablo_5_7_kayma_yontemleri.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 170, "display.float_format", "{:.4f}".format):
        print("== Zaman dilimleri (α = 0,05) ==")
        print(t1.to_string(index=False), "\n")
        print("== Yöntemler, tüm Ekim akışı ==")
        print(t2.to_string(index=False))

    # --- şekil: kayan pencerede kapsama ve ACI'nın α izi -------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(y))
    stiller = {"standart": ("#4d4d4d", "-"), "sınıf koşullu": ("#2166ac", "-"), "ACI": ("#b2182b", "-"),
               "ağırlıklı": ("#1b7837", "--")}
    for ad, kume in kumeler.items():
        dogru = kume[x, y].astype(float)
        kayan = pd.Series(dogru).rolling(PENCERE).mean()
        ax1.plot(x, kayan, color=stiller[ad][0], ls=stiller[ad][1], lw=1.2, label=ad)
    ax1.axhline(1 - ALFA, color="0.3", ls=":", lw=1, label="hedef 0,95")
    ax1.set(ylabel=f"Kapsama ({PENCERE} varyantlık pencere)", ylim=(0.88, 1.0))
    ax1.legend(fontsize=8, frameon=False, ncol=3, loc="lower left")
    ax2.plot(x, alfa_izi, color="#b2182b", lw=1)
    ax2.axhline(ALFA, color="0.3", ls=":", lw=1)
    ax2.set(ylabel="ACI'da α_t", xlabel="Ekim kümesindeki varyantlar (değerlendirme tarihine göre sıralı)")
    for d in ["2024", "2025", "2026"]:
        i = np.flatnonzero(dilim == d)
        if len(i):
            for ax in (ax1, ax2):
                ax.axvline(i[0], color="0.75", lw=0.8)
            ax1.text(i[0] + 20, 0.993, d, fontsize=8, color="0.4", va="top")
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil_5_6_zamansal.png", dpi=200)
    plt.close(fig)
    print(f"\nŞekil: {CIKTI / 'sekil_5_6_zamansal.png'}")


if __name__ == "__main__":
    main()
