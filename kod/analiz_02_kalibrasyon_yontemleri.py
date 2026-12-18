"""Bölüm 5.2: Platt ölçeklemesi ve izotonik regresyon.

Kural: düzeltme fonksiyonu YALNIZCA kal kümesinde öğrenilir, test / gen_test / ekim kümelerinde ölçülür.

Ana karşılaştırma ham skor, global Platt ve global izotonik regresyonu kapsar.
Bu üç yöntemde AF bilgisi tahmini etkilemez.

Ek incelemede test ve gen_test için af_available hangi kalibrasyon fonksiyonunun
uygulanacağını belirler. İki fonksiyon gruplar arası sıralamayı değiştirebilir.
AF bilgisi etiketleme süreciyle ilişkili olabileceğinden bu sonuçlar döngüsellik
riski taşır. Ekim kümesinde yalnızca ana karşılaştırma yapılır.

Çalıştır (cdtp klasöründen):
    python kod/analiz_02_kalibrasyon_yontemleri.py

Çıktılar:
    ciktilar/tablo_5_2_kalibrasyon_yontemleri.csv
    ciktilar/sekil_5_2_duzeltme_fonksiyonlari.png
    ciktilar/sekil_5_3_alt_grup_oncesi_sonrasi.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import veri
from grafikler import duzeltme_fonksiyonlari, guvenilirlik_karsilastirma
from metrikler import brier, ece

CIKTI = Path(__file__).resolve().parents[1] / "ciktilar"
M = 10
EPS = 1e-6
GRUP_ADI = {False: "AF yok", True: "AF gözlenen"}


# ---------------------------------------------------------------------------
# Kalibrasyon yöntemleri. Her "ogren" fonksiyonu kal kümesindeki (p, y) ile
# çağrılır ve yeni skorlara uygulanabilen bir g fonksiyonu döndürür.
# ---------------------------------------------------------------------------


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def platt_ogren(p, y):
    """Eşitlik (4.1): g(s) = 1 / (1 + exp(A·f + B)),  f = logit(s).

    A ve B, kal kümesinde log-kayıp en küçüklenerek (en büyük olabilirlik) bulunur;
    bu tam olarak tek değişkenli bir lojistik regresyondur. Girdi olarak skorun logitini
    kullandığımız için A = −1, B = 0 "hiçbir şeyi değiştirme" anlamına gelir.
    C çok büyük seçildi: düzenlileştirme (regularization) istemiyoruz.
    """
    lr = LogisticRegression(C=1e10, max_iter=1000).fit(logit(p).reshape(-1, 1), y)

    def g(s):
        return lr.predict_proba(logit(s).reshape(-1, 1))[:, 1]

    g.A, g.B = -lr.coef_[0, 0], -lr.intercept_[0]  # Platt'ın işaret kuralı
    return g


def izotonik_ogren(p, y):
    """Eşitlik (4.2): monoton artan, basamak biçimli g (PAV algoritması).
    Kal kümesindeki en küçük / en büyük skorun dışına düşen değerler uca kırpılır."""
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)

    def g(s):
        return ir.predict(s)

    g.basamak = len(np.unique(ir.y_thresholds_))
    return g


def grup_bazli_ogren(ogren, p, y, grup):
    """Her grup için ayrı bir g öğrenir. Tahmin sırasında da grup bilgisi gerekir."""
    gler = {d: ogren(p[grup == d], y[grup == d]) for d in np.unique(grup)}

    def g(s, h):
        sonuc = np.empty(len(s))
        for d, gd in gler.items():
            maske = h == d
            if maske.any():
                sonuc[maske] = gd(s[maske])
        return sonuc

    g.gler = gler
    return g


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------


def olcutler(p, y):
    return {
        "n": len(y),
        "ROC-AUC": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "Brier": brier(p, y),
        f"ECE (M={M})": ece(p, y, M),
    }


def satirlar(kume, yontemler, y, grup):
    """yontemler: {yöntem adı: düzeltilmiş p}. Her yöntem için tümü + alt gruplar."""
    out = []
    for ad, p in yontemler.items():
        out.append({"küme": kume, "yöntem": ad, "alt grup": "tümü", **olcutler(p, y)})
        if grup is None:
            continue
        for d in [False, True]:
            m = grup == d
            out.append({"küme": kume, "yöntem": ad, "alt grup": GRUP_ADI[d], **olcutler(p[m], y[m])})
    return out


def ece_gurultu_tabani(p, M=M, tekrar=500, tohum=0):
    """p kusursuz kalibre olsaydı (y ~ Bernoulli(p)) bu örneklem büyüklüğünde ECE ne çıkardı?
    Yalnızca rastlantıdan gelen ECE'nin ortalaması ve %95 üst sınırı. Bunun altındaki farklar gürültüdür."""
    rng = np.random.default_rng(tohum)
    e = [ece(p, (rng.uniform(size=p.size) < p).astype(int), M) for _ in range(tekrar)]
    return np.mean(e), np.quantile(e, 0.95)


def ekim_satirlari(ekim, platt, izo):
    """İç testteki global dönüşümleri Ekim'in ham olasılıklarına uygula."""
    p, y = veri.diziler(ekim, veri.HAM)
    return satirlar("ekim", {"ham": p, "Platt (global)": platt(p), "izotonik (global)": izo(p)}, y, None)


def main():
    CIKTI.mkdir(exist_ok=True)
    k = veri.kumeler()

    p_test, _ = veri.diziler(k["test"], veri.HAM)
    ort, ust = ece_gurultu_tabani(p_test)
    print(f"ECE gürültü tabanı (test, n = {len(p_test)}): ortalama {ort:.4f}, %95 üst sınır {ust:.4f}\n")

    # --- 1) kal kümesinde öğren -----------------------------------------------------------
    p_kal, y_kal = veri.diziler(k["kal"], veri.HAM)
    g_kal = k["kal"]["af_available"].to_numpy(bool)

    platt = platt_ogren(p_kal, y_kal)
    izo = izotonik_ogren(p_kal, y_kal)
    platt_grup = grup_bazli_ogren(platt_ogren, p_kal, y_kal, g_kal)
    izo_grup = grup_bazli_ogren(izotonik_ogren, p_kal, y_kal, g_kal)

    print("Öğrenilen parametreler (kal kümesi)")
    print(f"  Platt global        : A = {platt.A:+.3f}, B = {platt.B:+.3f}")
    for d, gd in platt_grup.gler.items():
        print(f"  Platt {GRUP_ADI[d]:<13} : A = {gd.A:+.3f}, B = {gd.B:+.3f}")
    print(f"  İzotonik global     : {izo.basamak} basamak")
    for d, gd in izo_grup.gler.items():
        print(f"  İzotonik {GRUP_ADI[d]:<10} : {gd.basamak} basamak")
    print("  (A = −1, B = 0 → düzeltme yok)\n")

    # --- 2) test ve gen_test kümelerinde ölç ----------------------------------------------
    tum = []
    duzeltilmis = {}
    for ad in ["test", "gen_test"]:
        p, y = veri.diziler(k[ad], veri.HAM)
        grup = k[ad]["af_available"].to_numpy(bool)
        yontemler = {
            "ham": p,
            "Platt (global)": platt(p),
            "izotonik (global)": izo(p),
            "Platt (grup bazlı)": platt_grup(p, grup),
            "izotonik (grup bazlı)": izo_grup(p, grup),
        }
        duzeltilmis[ad] = (yontemler, y, grup)
        tum += satirlar(ad, yontemler, y, grup)

    # --- 3) Ekim için de kal kümesinde öğrenilen aynı global dönüşümler --------------------
    tum += ekim_satirlari(k["ekim"], platt, izo)

    tablo = pd.DataFrame(tum)
    tablo.to_csv(CIKTI / "tablo_5_2_kalibrasyon_yontemleri.csv", index=False, float_format="%.4f")

    # Okunabilir özet: satır = yöntem, sütun = alt grup
    ece_s = f"ECE (M={M})"
    for olcut in [ece_s, "Brier", "ROC-AUC"]:
        ozet = tablo.pivot_table(index=["küme", "yöntem"], columns="alt grup", values=olcut, sort=False)
        ozet = ozet[[c for c in ["tümü", "AF yok", "AF gözlenen"] if c in ozet.columns]]
        print(f"== {olcut} ==")
        with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
            print(ozet.to_string(), "\n")

    # --- 4) şekiller -----------------------------------------------------------------------
    mavi, kirmizi = "#2166ac", "#b2182b"
    duzeltme_fonksiyonlari(
        [
            ("Global düzeltme (tek fonksiyon)", [
                ("Platt", platt, "black", "-"),
                ("İzotonik", izo, "0.45", "-"),
            ]),
            ("Grup bazlı düzeltme", [
                ("AF yok – Platt", platt_grup.gler[False], kirmizi, "-"),
                ("AF yok – izotonik", izo_grup.gler[False], kirmizi, ":"),
                ("AF gözlenen – Platt", platt_grup.gler[True], mavi, "-"),
                ("AF gözlenen – izotonik", izo_grup.gler[True], mavi, ":"),
            ]),
        ],
        CIKTI / "sekil_5_2_duzeltme_fonksiyonlari.png",
    )

    yontemler, y, grup = duzeltilmis["test"]
    paneller = []
    for d in [False, True]:
        m = grup == d
        paneller.append((f"{GRUP_ADI[d]}: ham skor", yontemler["ham"][m], y[m]))
        paneller.append((f"{GRUP_ADI[d]}: grup bazlı izotonik", yontemler["izotonik (grup bazlı)"][m], y[m]))
    guvenilirlik_karsilastirma(paneller, CIKTI / "sekil_5_3_alt_grup_oncesi_sonrasi.png", M, sutun=2)
    print(f"Şekiller: {CIKTI / 'sekil_5_2_duzeltme_fonksiyonlari.png'}")
    print(f"          {CIKTI / 'sekil_5_3_alt_grup_oncesi_sonrasi.png'}")


if __name__ == "__main__":
    main()
