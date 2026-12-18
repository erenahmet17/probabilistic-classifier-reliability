"""Bölüm 5.1: Temel modelin (research-v3 XGBoost) kalibrasyon analizi.

Çalıştır (cdtp klasöründen):
    python kod/analiz_01_kalibrasyon.py

Çıktılar:
    ciktilar/tablo_5_1_kalibrasyon.csv
    ciktilar/sekil_5_1_guvenilirlik.png
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score  # AUC kalibrasyon ölçütü değil; hazır fonksiyon serbest

import veri
from grafikler import guvenilirlik_karsilastirma
from metrikler import brier, ece

CIKTI = Path(__file__).resolve().parents[1] / "ciktilar"
M = 10


def satir(kume, skor_adi, df, skor):
    p, y = veri.diziler(df, skor)
    return {
        "küme": kume,
        "skor": skor_adi,
        "n": len(y),
        "patojenik oranı": y.mean(),
        "ROC-AUC": roc_auc_score(y, p),
        "Brier": brier(p, y),
        f"ECE (M={M})": ece(p, y, M),
    }


def main():
    CIKTI.mkdir(exist_ok=True)
    k = veri.kumeler()
    satirlar = []
    for ad in ["kal", "test", "gen_test", "ekim"]:
        satirlar.append(satir(ad, "ham", k[ad], veri.HAM))
        satirlar.append(satir(ad, "repo sigmoid", k[ad], veri.REPO_KALIBRE))
        if ad == "ekim":  # Dış değerlendirme yalnızca kümenin tümü için yapılır.
            continue
        # Burada af_available yalnızca sonuçları gruplar. Ham olasılıklar değişmez.
        # “AF yok” frekans bilgisinin eksik olduğunu ifade eder. AF = 0 anlamına gelmez.
        for af, grup in k[ad].groupby("af_available"):
            etiket = "AF gözlenen" if af else "AF yok"
            if grup["label"].nunique() == 2:
                satirlar.append(satir(f"{ad} / {etiket}", "ham", grup, veri.HAM))

    tablo = pd.DataFrame(satirlar)
    tablo.to_csv(CIKTI / "tablo_5_1_kalibrasyon.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        print(tablo.to_string(index=False))

    test = k["test"]
    guvenilirlik_karsilastirma(
        [
            ("Ham XGBoost skoru (test)", *veri.diziler(test, veri.HAM)),
            ("Repo sigmoid kalibrasyonu (test)", *veri.diziler(test, veri.REPO_KALIBRE)),
        ],
        CIKTI / "sekil_5_1_guvenilirlik.png",
        M,
    )
    print(f"\nŞekil: {CIKTI / 'sekil_5_1_guvenilirlik.png'}")


if __name__ == "__main__":
    main()
