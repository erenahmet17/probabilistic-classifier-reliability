"""ClinVar'da sabit bölme üzerinde rastgeleleştirilmiş APS.

cdtp klasöründen çalıştırma: python kod/analiz_07_aps.py
Kayıtlı ham olasılıkları kullanır. Eğitim ve yeniden bölme yapmaz.
"""

import numpy as np
import pandas as pd

import veri
from uyumlu import (
    aps_skorlari, esik, kapsama, kume_turleri, ortalama_boyut,
    sinif_kosullu_esikler, sinif_kosullu_kume, tahmin_kumesi, uygunsuzluk_skoru,
)

CIKTI = veri.KOK / "ciktilar"
ALFALAR = (0.10, 0.05, 0.01)
TOHUMLAR = range(1000, 1100)
ALAN = {"ClinVar": 1, "LendingClub": 2}
BOLUM = {"kal": 0, "test": 1, "gen_test": 2, "ekim": 3, "zamansal": 4}
OLCUTLER = ["kapsama", "kapsama_0", "kapsama_1", "ort_boyut", "tek", "iki", "boş",
            "{0}", "{1}", "q0", "q1"]


def veriler():
    """Önceki analizlerin kalibrasyon ve değerlendirme sırasını aynen koru."""
    cv = veri.kumeler()
    yield ("ClinVar", "XGBoost", veri.diziler(cv["kal"]),
           {ad: veri.diziler(cv[ad]) for ad in ("test", "gen_test", "ekim")})


def olc(kume, y):
    tur = kume_turleri(kume)
    return {
        "kapsama": kapsama(kume, y),
        "kapsama_0": kume[y == 0, 0].mean(),
        "kapsama_1": kume[y == 1, 1].mean(),
        "ort_boyut": ortalama_boyut(kume),
        "tek": tur["{0}"] + tur["{1}"], "iki": tur["{0,1}"], "boş": tur["boş"],
        "{0}": tur["{0}"], "{1}": tur["{1}"],
    }


def karsilastir(alan, model, kal, testler, tohumlar=TOHUMLAR):
    """Sabit yöntemler birer kez, APS her tohumda yeni kalibrasyonla ölçülür."""
    p_kal, y_kal = kal
    if "kal" in testler:
        raise ValueError("Kalibrasyon kümesi değerlendirme için kullanılamaz.")
    bilgiler = {}
    for ad, (p, y) in {"kal": kal, **testler}.items():
        if (p.ndim != 1 or p.shape != y.shape or not np.all((0 <= p) & (p <= 1))
                or not np.array_equal(np.unique(y), [0, 1])):
            raise ValueError(f"{alan} {ad} için skorları ve ikili etiketleri kontrol edin.")
        bilgiler[ad] = {
            "veri": alan, "model": model, "küme": ad, "n_kal": len(y_kal),
            "n": len(y), "n0": int((y == 0).sum()), "n1": int((y == 1).sum()),
        }

    kayit = []
    standart = uygunsuzluk_skoru(p_kal, y_kal)
    for alfa in ALFALAR:
        q = esik(standart, alfa)
        q0, q1 = sinif_kosullu_esikler(p_kal, y_kal, alfa)
        for ad, (p, y) in testler.items():
            kayit.append({**bilgiler[ad], "α": alfa, "yöntem": "standart",
                          "q0": q, "q1": q, **olc(tahmin_kumesi(p, q), y)})
            kayit.append({**bilgiler[ad], "α": alfa, "yöntem": "sınıf koşullu",
                          "q0": q0, "q1": q1, **olc(sinif_kosullu_kume(p, q0, q1), y)})

    # Her bölüm için ayrı akış. Aynı gözlemin U'su tüm hedeflerde ortaktır.
    for tohum in tohumlar:
        rng = np.random.default_rng([tohum, ALAN[alan], BOLUM["kal"]])
        s = aps_skorlari(p_kal, rng)[np.arange(len(y_kal)), y_kal]
        esikler = {alfa: esik(s, alfa) for alfa in ALFALAR}
        for ad, (p, y) in testler.items():
            rng = np.random.default_rng([tohum, ALAN[alan], BOLUM[ad]])
            skorlar = aps_skorlari(p, rng)
            for alfa, q in esikler.items():
                kayit.append({**bilgiler[ad], "α": alfa, "yöntem": "APS", "tohum": tohum,
                              "q0": q, "q1": q, **olc(skorlar <= q, y)})
    return pd.DataFrame(kayit)


def ozetle(detay):
    """APS için tohumlar arası örneklem standart sapması. Tek ölçümde alan boş kalır."""
    anahtar = ["veri", "model", "küme", "α", "yöntem"]
    if detay.duplicated(anahtar + ["tohum"]).any():
        raise ValueError("Yinelenen yöntem veya APS tohumu.")
    grup = detay.groupby(anahtar, sort=False)
    ozet = pd.concat([
        grup[["n_kal", "n", "n0", "n1"]].first(),
        grup.size().rename("tekrar"),
        grup[OLCUTLER].mean(),
        grup[OLCUTLER].std(ddof=1).add_suffix("_ss"),
    ], axis=1).reset_index()
    # Önce iç test, sonra ek doğrulamalar. Her hedefte iki referansın ardından APS.
    sira = {"veri": ALAN, "model": {"XGBoost": 1, "Lojistik regresyon": 2},
            "küme": BOLUM, "α": {a: i for i, a in enumerate(ALFALAR)},
            "yöntem": {"standart": 1, "sınıf koşullu": 2, "APS": 3}}
    return ozet.sort_values(anahtar, key=lambda sutun: sutun.map(sira[sutun.name]),
                            ignore_index=True)


def main():
    from aps_grafik import karsilastirma_grafigi

    sonuclar = []
    for alan, model, kal, testler in veriler():
        print(f"{alan} / {model} — {len(TOHUMLAR)} APS tekrarı", flush=True)
        sonuclar.append(karsilastir(alan, model, kal, testler))
    detay = pd.concat(sonuclar, ignore_index=True)
    ozet = ozetle(detay)
    tekrarlar = detay[detay["yöntem"] == "APS"].copy()
    tekrarlar["tohum"] = tekrarlar["tohum"].astype(int)
    CIKTI.mkdir(exist_ok=True)
    tekrarlar.to_csv(CIKTI / "aps_tekrarlar.csv", index=False)
    ozet.to_csv(CIKTI / "aps_karsilastirma.csv", index=False)
    karsilastirma_grafigi(ozet, CIKTI / "sekil_aps_karsilastirma.png")
    secim = (ozet["küme"] == "test") & (ozet["α"] == 0.05)
    sutunlar = ["veri", "model", "yöntem", "kapsama", "kapsama_0", "kapsama_1",
                "ort_boyut", "tek", "iki", "boş"]
    print(ozet.loc[secim, sutunlar].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
