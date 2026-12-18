"""Maliyete dayalı karar eşiği (Eşitlik 2.9). Yalnızca NumPy.

Girdi her zaman p (pozitif sınıf olasılığı) ve y (0/1). Maliyetler: c_fp (yanlış pozitif),
c_fn (yanlış negatif); doğru kararların maliyeti 0.
"""

import numpy as np


def bayes_esigi(c_fp, c_fn):
    """t* = c_FP / (c_FP + c_FN). p > t* ise 'pozitif' demek beklenen maliyeti en küçükler
    (yalnızca p kalibre ise)."""
    return c_fp / (c_fp + c_fn)


def karar_ver(p, t):
    """p ≥ t → 1 (pozitif), aksi hâlde 0."""
    return (p >= t).astype(int)


def maliyet(y, karar, c_fp, c_fn):
    """Örnek başına ortalama maliyet: (c_FP·FP + c_FN·FN) / n."""
    fp = np.sum((karar == 1) & (y == 0))
    fn = np.sum((karar == 0) & (y == 1))
    return (c_fp * fp + c_fn * fn) / len(y)


def hata_sayilari(y, karar):
    return int(np.sum((karar == 1) & (y == 0))), int(np.sum((karar == 0) & (y == 1)))


def en_iyi_esik(p, y, c_fp, c_fn):
    """Değerlendirme kümesinin GERÇEK etiketlerine bakarak maliyeti en küçükleyen eşik (kâhin).
    Uygulamada bilinemez; t*'ın ne kadar iyi olduğunu ölçmek için alt sınır olarak kullanılır.

    Eşik adayları: tüm farklı p değerleri ve 'hepsine pozitif de' / 'hepsine negatif de' uçları.
    Sıralama ile O(n log n): eşik bir sonraki p değerine kaydıkça tek tek örnekler negatife geçer."""
    sira = np.argsort(p)
    ps, ys = p[sira], y[sira]
    n = len(y)
    # i: en küçük i örnek negatif, kalanı pozitif (eşik = ps[i])
    fn_kum = np.concatenate([[0], np.cumsum(ys == 1)])  # ilk i örnekteki pozitifler → FN
    fp_kalan = np.sum(ys == 0) - np.concatenate([[0], np.cumsum(ys == 0)])  # kalan negatifler → FP
    toplam = c_fn * fn_kum + c_fp * fp_kalan
    # Eşit p değerleri ayrılamaz: yalnızca p'nin değiştiği sınırlar geçerli
    gecerli = np.ones(n + 1, dtype=bool)
    gecerli[1:n] = ps[1:] != ps[:-1]
    i = np.flatnonzero(gecerli)[np.argmin(toplam[gecerli])]
    t = ps[i] if i < n else np.inf
    return t, toplam[i] / n
