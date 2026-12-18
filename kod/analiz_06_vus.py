"""ClinVar VUS'ları için tahmin kümesi dağılımları ve 15 kayıtlık keşifsel inceleme.

ÇDTP klasöründe ../ClinVar/.venv/Scripts/python.exe kod/analiz_06_vus.py
Ham skorlar ve denetim kayıtları veri/clinvar, tablo ve grafikler ciktilar altına yazılır.
"""

import numpy as np
import pandas as pd

import veri
from analiz_03_uyumlu_tahmin import ALFALAR, CIKTI
from uyumlu import (esik, kume_turleri, ortalama_boyut, sinif_kosullu_esikler,
                    sinif_kosullu_kume, tahmin_kumesi, uygunsuzluk_skoru)
from vus_veri import VERI, hazirla


def esikleri_hesapla(kal):
    """Yalnızca kal kümesini kullan. Yuvarlanmış rapor eşiklerini tahminlere uygulama."""
    p, y = veri.diziler(kal, veri.HAM)
    s = uygunsuzluk_skoru(p, y)
    for alfa in sorted(ALFALAR, reverse=True):
        q = esik(s, alfa)
        yield "standart", alfa, q, q
        yield "sınıf koşullu", alfa, *sinif_kosullu_esikler(p, y, alfa)


def dagilim(C):
    """Etiket gerektirmez. Tek elemanlı küme oranının paydası tüm örneklerdir."""
    oran = kume_turleri(C)
    tek = int((C.sum(axis=1) == 1).sum())
    sonuc = {"n": len(C), "tek (n)": tek, "tek oran": tek / len(C), "ort. boyut": ortalama_boyut(C)}
    for tur, pay in oran.items():
        sonuc[f"{tur} (n)"] = round(pay * len(C))
        sonuc[f"{tur} oran"] = pay
    return sonuc


def etiketli_ozet(C, y):
    """Yalnızca Temmuz'da VUS olup Ekim'de ikili etiketi bulunan alt küme için."""
    dogru = C[np.arange(len(C)), y]
    tek = C.sum(axis=1) == 1
    return {
        **dagilim(C),
        "etiketi içeren": int(dogru.sum()),
        "kapsama": dogru.mean(),
        "doğru tek": int((tek & dogru).sum()),
        "yanlış tek": int((tek & ~dogru).sum()),
    }


def analiz(kal, vus, yeni):
    p = vus[veri.HAM].to_numpy(dtype=float)
    af = vus["af_available"].to_numpy(dtype=bool)
    p15, y15 = veri.diziler(yeni, veri.HAM)
    genel, alt, etiketli = [], [], []
    detay = yeni.copy()
    for yontem, alfa, q0, q1 in esikleri_hesapla(kal):
        hedef = round(100 * (1 - alfa))
        bilgi = {"yöntem": yontem, "α": alfa, "hedef (%)": hedef, "q0": q0, "q1": q1}
        # İki kohortta da aynı karar kuralı. AF sadece çıktıların ayrıştırılmasında kullanılır.
        def kur(skor):
            if yontem == "standart":
                return tahmin_kumesi(skor, q0)
            return sinif_kosullu_kume(skor, q0, q1)

        C = kur(p)
        genel.append({**bilgi, **dagilim(C)})
        for ad, maske in [("AF yok", ~af), ("AF gözlenen", af)]:
            alt.append({**bilgi, "alt grup": ad, **dagilim(C[maske])})

        C15 = kur(p15)
        for ad, maske in [("tümü", np.ones(len(y15), dtype=bool)), ("benign", y15 == 0),
                          ("patojenik", y15 == 1)]:
            etiketli.append({**bilgi, "alt grup": ad, **etiketli_ozet(C15[maske], y15[maske])})
        kod = C15[:, 0].astype(int) + 2 * C15[:, 1].astype(int)
        detay[f"{yontem} %{hedef}"] = np.array(["∅", "{0}", "{1}", "{0,1}"])[kod]
    return pd.DataFrame(genel), pd.DataFrame(alt), pd.DataFrame(etiketli), detay


def main():
    from vus_grafikleri import sekilleri_kaydet

    k = veri.kumeler()
    vus, dislanan, yeni = hazirla(k)
    genel, alt, etiketli, detay = analiz(k["kal"], vus, yeni)

    VERI.mkdir(parents=True, exist_ok=True)
    CIKTI.mkdir(parents=True, exist_ok=True)
    vus.to_parquet(VERI / "vus_ham_skor.parquet", index=False)
    dislanan.to_csv(VERI / "vus_dislanan.csv", index=False)
    detay.to_csv(VERI / "vus_yeniden_detay.csv", index=False)
    for ad, tablo in [("5_8_vus", genel), ("5_9_vus_af", alt), ("5_10_vus_yeniden", etiketli)]:
        tablo.to_csv(CIKTI / f"tablo_{ad}.csv", index=False)
    sekilleri_kaydet(genel, alt, detay, CIKTI)
    print(f"Ekim VUS sayısı {len(vus)}, dışlanan {len(dislanan)}, Temmuz VUS alt grubu {len(yeni)}")
    print(genel.round(5).to_string(index=False))
    print(alt[["yöntem", "hedef (%)", "alt grup", "n", "tek (n)", "tek oran"]].round(5).to_string(index=False))
    print(etiketli[etiketli["alt grup"] == "tümü"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
