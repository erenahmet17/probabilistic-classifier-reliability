"""Kalibrasyon ölçütleri. Bu dosyadaki fonksiyonları SEN yazacaksın.

Kurallar:
    - Yalnızca NumPy. Hazır kütüphane fonksiyonu (sklearn.brier_score_loss vb.) yok.
    - Girdi her zaman iki dizi: p (tahmin edilen olasılıklar, 0–1) ve y (gerçek etiketler, 0/1).
      Fonksiyon veri setini bilmez; aynı kod ClinVar'da da LendingClub'da da çalışır.
    - Bitirdiğinde testleri çalıştır:  python -m pytest kod/testler -q
"""

import numpy as np


def brier(p: np.ndarray, y: np.ndarray) -> float:

    fark = p - y 
    kare = fark**2

   
    return np.mean(kare)

    


def kutu_istatistikleri(p: np.ndarray, y: np.ndarray, M: int = 10):
    """[0, 1] aralığını M eşit kutuya böler ve her kutu için üç dizi döndürür:

        n_m   : kutudaki örnek sayısı                         (uzunluk M, int)
        conf  : kutudaki tahminlerin ortalaması (güven)       (uzunluk M, boş kutuda np.nan)
        acc   : kutudaki gerçek pozitiflerin oranı (doğruluk) (uzunluk M, boş kutuda np.nan)

    Kutular: [0, 1/M), [1/M, 2/M), ..., [(M−1)/M, 1]   ← son kutu 1.0'ı da içerir.

    İpucu: her örneğin kutu numarası floor(p · M) ile bulunur. Sadece p = 1.0 için bu M çıkar,
    onu M−1'e çekmek gerekir (np.minimum). Sonra her kutu için bir maske ile ortalama alınabilir.
    """

    kutu = np.floor(p*M).astype(int)
    kutu = np.minimum(kutu , M-1)

    n_m  = np.zeros(M, dtype=int)
    conf = np.full(M, np.nan)
    acc  = np.full(M, np.nan)

    for m in range(M):
        maske = (kutu == m)
        n_m[m] = maske.sum()
        if n_m[m] > 0:
            conf[m] = np.mean(p[maske])
            acc[m]  = np.mean(y[maske])

    return n_m, conf, acc


def ece(p: np.ndarray, y: np.ndarray, M: int = 10) -> float:
    """Beklenen kalibrasyon hatası, Eşitlik (2.3):  ECE = Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|

    kutu_istatistikleri()'ni kullan. Boş kutular toplama katkı yapmaz (ağırlıkları 0).
    Elle çözdüğün örnekte M = 5 ile 0,10 çıkmalı.
    """
    n_m, conf, acc = kutu_istatistikleri(p, y, M)
    n = n_m.sum()

    dolu = n_m > 0                                  # boş kutuları atla
    agirlik = n_m[dolu] / n                         # |B_m| / n
    fark = np.abs(acc[dolu] - conf[dolu])           # |acc − conf|

    return np.sum(agirlik * fark)
