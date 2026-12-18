"""Bölüm 5.3: ClinVar'da bölünmüş uyumlu tahmin.

Kural: q̂ YALNIZCA kal kümesinden hesaplanır; test / gen_test / ekim kümelerinde ölçülür.

Ana karşılaştırmada standart yöntem tek eşik, sınıf koşullu yöntem her aday
etiket için ayrı eşik kullanır. AF alt gruplarındaki kapsama ayrıca ölçülür.

Ek incelemede AF grup koşullu yöntem eşiği af_available ile seçer. Bu seçim
döngüsellik riski taşır. Üç yöntemde de uygunsuzluk skoru ham olasılıktan
hesaplanır. Burada grup bazlı Platt veya izotonik dönüşüm uygulanmaz.

Çalıştır (cdtp klasöründen):
    python kod/analiz_03_uyumlu_tahmin.py

Çıktılar:
    ciktilar/tablo_5_3_uyumlu_tahmin.csv
    ciktilar/tablo_5_3_esikler.csv            (kal kümesinden q̂ değerleri)
    ciktilar/tablo_5_4_tekrarli_kapsama.csv   (100 rastgele kal/test bölmesi, α = 0,05)
    ciktilar/tablo_5_4_bolme_detay.csv        (her tohum için gözlem ve kapsama sayıları)
    ciktilar/sekil_5_4_kapsama.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import grafikler  # noqa: F401  (yazı tipi ayarları için)
import veri
from kapsama_ozeti import kapsama_ozeti
from uyumlu import (
    esik,
    grup_kosullu_kume,
    kapsama,
    kume_turleri,
    ortalama_boyut,
    sinif_kosullu_esikler,
    sinif_kosullu_kume,
    tahmin_kumesi,
    uygunsuzluk_skoru,
)

CIKTI = Path(__file__).resolve().parents[1] / "ciktilar"
ALFALAR = [0.01, 0.05, 0.10]


def alt_gruplar(y, grup):
    yield "tümü", np.ones(len(y), dtype=bool)
    yield "patojenik (y=1)", y == 1
    yield "benign (y=0)", y == 0
    if grup is not None:
        yield "AF yok", ~grup
        yield "AF gözlenen", grup


def satirlar(kume_adi, yontem, alfa, kume, y, grup):
    out = []
    for ad, m in alt_gruplar(y, grup):
        out.append({
            "küme": kume_adi, "yöntem": yontem, "α": alfa, "alt grup": ad, "n": int(m.sum()),
            "kapsama": kapsama(kume[m], y[m]),
            "ort. boyut": ortalama_boyut(kume[m]),
            **kume_turleri(kume[m]),
        })
    return out


def ekim_satirlari(ekim, alfa, q, q0, q1):
    """İç testle aynı ham skor ölçeğinde, aynı kalibrasyon eşikleriyle ölç."""
    p, y = veri.diziler(ekim, veri.HAM)
    tum = satirlar("ekim", "standart", alfa, tahmin_kumesi(p, q), y, None)
    tum += satirlar("ekim", "sınıf koşullu", alfa, sinif_kosullu_kume(p, q0, q1), y, None)
    return tum


def tekrarli_kapsama(alfa=0.05, tekrar=100, detay_yolu=None):
    """Aynı varyant havuzunda bölme seçimine duyarlılığı ölçer.

    Hedefe ulaşan bölme sayısı gözlenen sıklıktır. Marjinal kapsama garantisi,
    her bölmenin ampirik kapsamasının hedefe ulaşmasını gerektirmez.
    """
    kayit = []
    for tohum in range(tekrar):
        k = veri.kumeler(tohum)
        p_kal, y_kal = veri.diziler(k["kal"], veri.HAM)
        g_kal = k["kal"]["af_available"].to_numpy(bool)
        p, y = veri.diziler(k["test"], veri.HAM)
        grup = k["test"]["af_available"].to_numpy(bool)
        q = esik(uygunsuzluk_skoru(p_kal, y_kal), alfa)
        q0, q1 = sinif_kosullu_esikler(p_kal, y_kal, alfa)
        kumeler = {
            "standart": tahmin_kumesi(p, q),
            "sınıf koşullu": sinif_kosullu_kume(p, q0, q1),
            "AF grup koşullu": grup_kosullu_kume(p, grup, p_kal, y_kal, g_kal, alfa)[0],
        }
        for yontem, kume in kumeler.items():
            kapsandi = kume[np.arange(len(y)), y]
            for ad, m in alt_gruplar(y, grup):
                kayit.append({"tohum": tohum, "yöntem": yontem, "alt grup": ad,
                              "n": int(m.sum()), "kapsanan": int(kapsandi[m].sum())})
    detay, ozet = kapsama_ozeti(kayit, alfa)
    if detay_yolu is not None:
        detay.to_csv(detay_yolu, index=False)
    return ozet


def main():
    CIKTI.mkdir(exist_ok=True)
    k = veri.kumeler()
    tum, esik_satirlari = [], []

    for alfa in ALFALAR:
        # --- q̂'lar kal kümesinden -------------------------------------------------------------
        p_kal, y_kal = veri.diziler(k["kal"], veri.HAM)
        g_kal = k["kal"]["af_available"].to_numpy(bool)
        q = esik(uygunsuzluk_skoru(p_kal, y_kal), alfa)
        q0, q1 = sinif_kosullu_esikler(p_kal, y_kal, alfa)
        _, q_grup = grup_kosullu_kume(p_kal[:1], g_kal[:1], p_kal, y_kal, g_kal, alfa)
        esik_satirlari.append({"α": alfa, "q̂": q, "q̂₀ (benign)": q0, "q̂₁ (patojenik)": q1,
                               "q̂ AF yok": q_grup[False], "q̂ AF gözlenen": q_grup[True]})

        # --- test ve gen_test: ham skor -------------------------------------------------------
        for ad in ["test", "gen_test"]:
            p, y = veri.diziler(k[ad], veri.HAM)
            grup = k[ad]["af_available"].to_numpy(bool)
            tum += satirlar(ad, "standart", alfa, tahmin_kumesi(p, q), y, grup)
            tum += satirlar(ad, "sınıf koşullu", alfa, sinif_kosullu_kume(p, q0, q1), y, grup)
            kume_g, _ = grup_kosullu_kume(p, grup, p_kal, y_kal, g_kal, alfa)
            tum += satirlar(ad, "AF grup koşullu", alfa, kume_g, y, grup)

        tum += ekim_satirlari(k["ekim"], alfa, q, q0, q1)

    tablo = pd.DataFrame(tum)
    tablo.to_csv(CIKTI / "tablo_5_3_uyumlu_tahmin.csv", index=False, float_format="%.4f")

    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format, "display.max_rows", 200):
        print("== Eşikler (kal kümesi, ham skor) ==")
        esikler = pd.DataFrame(esik_satirlari)
        esikler.to_csv(CIKTI / "tablo_5_3_esikler.csv", index=False, float_format="%.4f")
        esikler["belirsizlik bandı [1−q̂, q̂]"] = [f"[{1 - x:.3f}, {x:.3f}]" for x in esikler["q̂"]]
        print(esikler.to_string(index=False), "\n")
        for olcut in ["kapsama", "ort. boyut", "{0,1}"]:
            ozet = tablo.pivot_table(index=["küme", "yöntem", "α"], columns="alt grup", values=olcut, sort=False)
            ozet = ozet[[c for c in ["tümü", "patojenik (y=1)", "benign (y=0)", "AF yok", "AF gözlenen"]
                         if c in ozet.columns]]
            print(f"== {olcut} ==")
            print(ozet.to_string(), "\n")

    # --- Aynı varyant havuzunda 100 rastgele bölmenin dağılımı ---------------------------------
    alfa = 0.05
    tekrar = tekrarli_kapsama(alfa=alfa, tekrar=100, detay_yolu=CIKTI / "tablo_5_4_bolme_detay.csv")
    tekrar.to_csv(CIKTI / "tablo_5_4_tekrarli_kapsama.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print("== 100 rastgele kal/test bölmesinde test kapsaması (α = 0,05) ==")
        print(tekrar.to_string(index=False), "\n")

    # --- şekil: alt gruplara göre ortalama kapsama ve %5–%95 aralığı ---------------------------
    gruplar = ["tümü", "patojenik (y=1)", "benign (y=0)", "AF yok", "AF gözlenen"]
    yontemler = [("standart", "#4d4d4d", "o"), ("sınıf koşullu", "#2166ac", "s"), ("AF grup koşullu", "#b2182b", "^")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(gruplar))
    for j, (yontem, renk, isaret) in enumerate(yontemler):
        v = tekrar[tekrar["yöntem"] == yontem].set_index("alt grup").loc[gruplar]
        hata = [v["ortalama"] - v["alt_5"], v["ust_95"] - v["ortalama"]]
        ax.errorbar(x + (j - 1) * 0.2, v["ortalama"], yerr=hata, fmt=isaret, color=renk, ms=6, capsize=3,
                    label=yontem)
    ax.axhline(1 - alfa, color="0.3", ls="--", lw=1, label=f"Hedef 1 − α = {1 - alfa:.2f}")
    ax.set_xticks(x, gruplar)
    ax.set(ylabel="Test kapsaması (100 bölme)", ylim=(0.91, 0.98))
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil_5_4_kapsama.png", dpi=200)
    plt.close(fig)
    print(f"Şekil: {CIKTI / 'sekil_5_4_kapsama.png'}")


if __name__ == "__main__":
    main()
