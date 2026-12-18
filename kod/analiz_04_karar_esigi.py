"""Bölüm 5.4: Maliyete dayalı karar eşiği (Eşitlik 2.9) ve kalibrasyonun karar kalitesine etkisi.

Soru: t* = c_FP / (c_FP + c_FN) eşiği, kâhin eşiğe (test etiketlerini bilerek seçilen en iyi eşik)
ne kadar yakın? Bu fark ("pişmanlık") olasılıkların kalibre olup olmamasına nasıl bağlı?

c_FP = 1 sabit, c_FN/c_FP oranı r ∈ {1, 2, 5, 10, 20}. Ana karşılaştırma ham skor
ve global Platt arasındadır. Kalibrasyon fonksiyonları yalnızca kal kümesinde öğrenilir.
Testte grup bazlı Platt, AF bilgisinin kararlara etkisini inceleyen ek analizdir.
Bu yöntemde af_available olasılığı etkiler ve döngüsellik riski taşır. Ham ve
global Platt sonuçlarında AF kırılımı yalnızca maliyetleri ayrı raporlamak içindir.

Çalıştır (cdtp klasöründen):
    python kod/analiz_04_karar_esigi.py

Çıktılar:
    ciktilar/tablo_5_5_karar_esigi.csv
    ciktilar/sekil_5_5_pismanlik.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import grafikler  # noqa: F401  (yazı tipi ayarları)
import veri
from analiz_02_kalibrasyon_yontemleri import grup_bazli_ogren, platt_ogren
from karar import bayes_esigi, en_iyi_esik, hata_sayilari, karar_ver, maliyet

CIKTI = Path(__file__).resolve().parents[1] / "ciktilar"
ORANLAR = [1, 2, 5, 10, 20]
GRUP_ADI = {False: "AF yok", True: "AF gözlenen"}


def satirlar(kume, skor_adi, p, y, grup):
    out = []
    alt_gruplar = [("tümü", np.ones(len(y), dtype=bool))]
    if grup is not None:
        alt_gruplar += [(GRUP_ADI[d], grup == d) for d in [False, True]]
    for r in ORANLAR:
        t = bayes_esigi(1, r)
        for ad, m in alt_gruplar:
            k = karar_ver(p[m], t)
            fp, fn = hata_sayilari(y[m], k)
            t_kahin, m_kahin = en_iyi_esik(p[m], y[m], 1, r)
            m_t = maliyet(y[m], k, 1, r)
            out.append({
                "küme": kume, "skor": skor_adi, "c_FN/c_FP": r, "alt grup": ad, "n": int(m.sum()),
                "t*": t, "maliyet t*": m_t, "maliyet 0,5": maliyet(y[m], karar_ver(p[m], 0.5), 1, r),
                "kâhin eşik": t_kahin, "maliyet kâhin": m_kahin, "pişmanlık": m_t - m_kahin,
                "FP": fp, "FN": fn,
            })
    return out


def ekim_satirlari(ekim, platt):
    """Ekim'in ham olasılıkları ve kal kümesinde öğrenilmiş global Platt dönüşümü."""
    p, y = veri.diziler(ekim, veri.HAM)
    tum = satirlar("ekim", "ham", p, y, None)
    tum += satirlar("ekim", "Platt (global)", platt(p), y, None)
    return tum


def main():
    CIKTI.mkdir(exist_ok=True)
    k = veri.kumeler()
    p_kal, y_kal = veri.diziler(k["kal"], veri.HAM)
    g_kal = k["kal"]["af_available"].to_numpy(bool)
    platt = platt_ogren(p_kal, y_kal)
    platt_grup = grup_bazli_ogren(platt_ogren, p_kal, y_kal, g_kal)

    tum = []
    p, y = veri.diziler(k["test"], veri.HAM)
    grup = k["test"]["af_available"].to_numpy(bool)
    for ad, ps in [("ham", p), ("Platt (global)", platt(p)), ("Platt (grup bazlı)", platt_grup(p, grup))]:
        tum += satirlar("test", ad, ps, y, grup)

    tum += ekim_satirlari(k["ekim"], platt)

    tablo = pd.DataFrame(tum)
    tablo.to_csv(CIKTI / "tablo_5_5_karar_esigi.csv", index=False, float_format="%.4f")

    with pd.option_context("display.width", 170, "display.float_format", "{:.4f}".format, "display.max_rows", 200):
        for olcut in ["maliyet t*", "maliyet 0,5", "maliyet kâhin", "pişmanlık", "FN", "FP"]:
            ozet = tablo.pivot_table(index=["küme", "skor", "alt grup"], columns="c_FN/c_FP", values=olcut, sort=False)
            print(f"== {olcut} ==")
            print(ozet.to_string(), "\n")
        kahin = tablo[tablo["küme"] == "test"].pivot_table(index=["skor", "alt grup"], columns="c_FN/c_FP",
                                                          values="kâhin eşik", sort=False)
        print("== kâhin eşik (t* ile karşılaştır: " +
              ", ".join(f"r={r}: {bayes_esigi(1, r):.3f}" for r in ORANLAR) + ") ==")
        print(kahin.to_string())

    # --- şekil: alt gruplara göre pişmanlık -----------------------------------------------------------
    d = tablo[tablo["küme"] == "test"]
    fig, eksen = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    stiller = [("ham", "#4d4d4d", "o", "-"), ("Platt (global)", "#2166ac", "s", "--"),
               ("Platt (grup bazlı)", "#b2182b", "^", "-")]
    for ax, alt in zip(eksen, ["tümü", "AF yok", "AF gözlenen"]):
        for skor, renk, isaret, cizgi in stiller:
            v = d[(d["skor"] == skor) & (d["alt grup"] == alt)].sort_values("c_FN/c_FP")
            ax.plot(v["c_FN/c_FP"], v["pişmanlık"] * 1000, cizgi, marker=isaret, color=renk, label=skor)
        ax.set(xscale="log", xticks=ORANLAR, xticklabels=[str(r) for r in ORANLAR], title=alt,
               xlabel="Maliyet oranı c_FN / c_FP")
        ax.grid(alpha=0.3)
    eksen[0].set_ylabel("Pişmanlık (1000 varyant başına maliyet)")
    eksen[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil_5_5_pismanlik.png", dpi=200)
    plt.close(fig)
    print(f"\nŞekil: {CIKTI / 'sekil_5_5_pismanlik.png'}")


if __name__ == "__main__":
    main()
