"""ClinVar'da Tavtigian vd. (2018) sınırlarıyla betimsel kalibrasyon incelemesi.

Proje kökünde python kod/analiz_08_tavtigian.py
Aralıklar sayısal referanstır. Varyantlara klinik sınıf atanmaz.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

import veri
from analiz_02_kalibrasyon_yontemleri import izotonik_ogren, platt_ogren

CIKTI = veri.KOK / "ciktilar"
KUMELER = ("test", "gen_test", "ekim")
ARALIKLAR = ("[0, 0.001)", "[0.001, 0.10)", "[0.10, 0.90)", "[0.90, 0.99]", "(0.99, 1]")
Z = NormalDist().inv_cdf(0.975)


def aralik_indeksi(p):
    """İlk eşleşen sınır kullanılır. 0,90 ve 0,99 dördüncü aralığa girer."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Skorlar [0, 1] içinde tek boyutlu bir dizi olmalıdır.")
    return np.select([p < .001, p < .10, p < .90, p <= .99], [0, 1, 2, 3], default=4)


def wilson95(k, n):
    """Gözlenen pozitif oranı için iki taraflı, süreklilik düzeltmesiz Wilson aralığı."""
    if not 0 <= k <= n:
        raise ValueError("Pozitif sayısı 0 ile n arasında olmalıdır.")
    if n == 0:
        return np.nan, np.nan
    oran = k / n
    payda = n + Z**2
    merkez = (k + Z**2 / 2) / payda
    yari = Z * np.sqrt(n * oran * (1 - oran) + Z**2 / 4) / payda
    return (0.0 if k == 0 else merkez - yari, 1.0 if k == n else merkez + yari)


def aralik_ozeti(p, y):
    """Fark = gözlenen pozitif oranı − ortalama skor. Her oran 0–1 ölçeğindedir."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    indeks = aralik_indeksi(p)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Her skorun 0 veya 1 değerinde bir etiketi olmalıdır.")
    sonuc = []
    for i, aralik in enumerate(ARALIKLAR):
        maske = indeks == i
        skor, etiket = p[maske], y[maske]
        n, k = len(skor), int(etiket.sum())
        ort = skor.mean() if n else np.nan
        oran = k / n if n else np.nan
        alt, ust = wilson95(k, n)
        sonuc.append({
            "aralık": aralik, "n": n, "pozitif": k, "negatif": n - k,
            "ortalama_skor": ort, "pozitif_oranı": oran,
            "fark": oran - ort, "mutlak_fark": abs(oran - ort),
            "wilson95_alt": alt, "wilson95_üst": ust,
            "skor_0": int((skor == 0).sum()), "skor_1": int((skor == 1).sum()),
            "skor_0_pozitif": int(((skor == 0) & (etiket == 1)).sum()),
            "skor_1_negatif": int(((skor == 1) & (etiket == 0)).sum()),
        })
    return sonuc


def analiz(kumeler):
    """Her iki dönüşümü yalnızca kal kümesinde bir kez öğren, testlerde sabit tut."""
    for ad in ("kal", *KUMELER):
        df = kumeler[ad]
        if not df["label"].isin([0, 1]).all() or not df[veri.HAM].between(0, 1).fillna(False).all():
            raise ValueError(f"{ad} içindeki etiket veya ham skor geçersiz.")
        if not df["hgvs_id"].is_unique or df["hgvs_id"].isna().any():
            raise ValueError(f"{ad} içinde eksik veya yinelenen varyant kimliği var.")
    kal = kumeler["kal"]
    p_kal, y_kal = veri.diziler(kal, veri.HAM)
    platt = platt_ogren(p_kal, y_kal)
    izotonik = izotonik_ogren(p_kal, y_kal)
    satirlar = []
    for ad in KUMELER:
        df = kumeler[ad]
        if df["hgvs_id"].isin(kal["hgvs_id"]).any():
            raise ValueError(f"{ad} içinde kalibrasyonda kullanılan varyant var.")
        p, y = veri.diziler(df, veri.HAM)
        for yontem, skor in [("ham", p), ("Platt (global)", platt(p)),
                             ("izotonik (global)", izotonik(p))]:
            for satir in aralik_ozeti(skor, y):
                satirlar.append({"küme": ad, "yöntem": yontem, **satir})
    return pd.DataFrame(satirlar)


def main():
    from tavtigian_grafik import fark_grafigi, ust_aralik_grafigi

    tablo = analiz(veri.kumeler())
    CIKTI.mkdir(exist_ok=True)
    tablo.to_csv(CIKTI / "tablo_5_11_tavtigian.csv", index=False)
    fark_grafigi(tablo, CIKTI / "sekil_5_10_tavtigian_fark.png")
    ust_aralik_grafigi(tablo, CIKTI / "sekil_5_11_tavtigian_ust.png")
    print(tablo.loc[tablo["küme"] == "test"].iloc[:, :12].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
