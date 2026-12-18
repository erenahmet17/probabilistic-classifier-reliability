"""Bölünmüş (split) uyumlu tahmin, ikili sınıflandırma. Yalnızca NumPy.

Girdi her zaman p (modelin patojenik/pozitif olasılığı, 0–1) ve y (0/1).
Rapor: Eşitlik (2.5) kapsama garantisi, (2.6) eşik, (2.7) tahmin kümesi.
"""

import numpy as np


def uygunsuzluk_skoru(p, y):
    """s = 1 − (modelin doğru sınıfa verdiği olasılık).
    y = 1 ise doğru sınıfın olasılığı p  → s = 1 − p
    y = 0 ise doğru sınıfın olasılığı 1−p → s = p
    """
    return np.where(y == 1, 1 - p, p)


def aps_skorlari(p, rng):
    """İki aday etiket için rastgeleleştirilmiş APS skorları, sütun sırası [0, 1].

    Romano, Sesia ve Candès (2020), Eş. 5 ve 7. Bir satırda iki etiket aynı U'yu
    paylaşır. Makaledeki 1-U yerine aynı dağılıma sahip U kullanılır.
    Eşit olasılıklarda önce gelecek etiket bağımsız bir kura ile seçilir.
    Kalibrasyonda gerçek etiketin sütunu alınır. Testte iki sütun da q ile karşılaştırılır.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("APS için 0 ile 1 arasında tek boyutlu olasılık dizisi gerekli.")
    u = rng.random(len(p))
    bir_once = p > 0.5
    esit = p == 0.5
    bir_once[esit] = rng.random(esit.sum()) < 0.5
    # Önce gelen sınıfların toplam olasılığı + U × adayın olasılığı.
    s0 = np.where(bir_once, p, 0.0) + u * (1 - p)
    s1 = np.where(bir_once, 0.0, 1 - p) + u * p
    return np.column_stack([s0, s1])


def esik(s, alfa):
    """Eşitlik (2.6): q̂ = sıralanmış s'lerin ⌈(n+1)(1−α)⌉'inci değeri.
    Bu sıra n'yi aşarsa (az veri, küçük α) q̂ = ∞: her küme {0, 1} olur."""
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alfa) - 1e-9))  # 1e-9: 10·0,9 = 9,0000000001 gibi kayan nokta artıklarına karşı
    if k > n:
        return np.inf
    if k < 1:  # α ≥ 1 (yalnızca ACI'da olabilir): hiçbir etiket kümeye girmez
        return -np.inf
    return np.sort(s)[k - 1]  # Python 0'dan saydığı için k'inci değer [k−1]'de


def tahmin_kumesi(p, q):
    """Eşitlik (2.7): s ≤ q̂ olan her etiket kümeye girer.
    Dönen dizi (n, 2) boyutunda True/False:
        kume[:, 0] → 0 (benign) kümede mi?      s = p     ≤ q̂ ?
        kume[:, 1] → 1 (patojenik) kümede mi?   s = 1 − p ≤ q̂ ?
    """
    return np.column_stack([p <= q, 1 - p <= q])


# --- Koşullu (Mondrian) sürümler ------------------------------------------------------------
# Standart yöntemin garantisi TÜM veri için ortalamadır; bir alt grupta kapsama düşük, başka
# birinde yüksek olabilir. Mondrian yöntemde her grup kendi kalibrasyon örnekleriyle kendi q̂'sunu
# alır, böylece garanti HER GRUP İÇİN ayrı ayrı sağlanır.


def sinif_kosullu_esikler(p, y, alfa):
    """Sınıf koşullu: benign örneklerden q̂₀, patojenik örneklerden q̂₁."""
    s = uygunsuzluk_skoru(p, y)
    return esik(s[y == 0], alfa), esik(s[y == 1], alfa)


def sinif_kosullu_kume(p, q0, q1):
    """Tahmin kümesi, her etiket kendi eşiğiyle: 0 için p ≤ q̂₀, 1 için 1 − p ≤ q̂₁."""
    return np.column_stack([p <= q0, 1 - p <= q1])


def grup_kosullu_kume(p, grup, p_kal, y_kal, grup_kal, alfa):
    """Grup koşullu: her grup (ör. AF yok / AF gözlenen) için kal kümesinin o gruptaki
    örneklerinden ayrı q̂; her yeni örneğe kendi grubunun q̂'su uygulanır."""
    kume = np.zeros((len(p), 2), dtype=bool)
    esikler = {}
    for g in np.unique(grup_kal):
        k = grup_kal == g
        q = esik(uygunsuzluk_skoru(p_kal[k], y_kal[k]), alfa)
        m = grup == g
        kume[m] = tahmin_kumesi(p[m], q)
        esikler[g] = q
    return kume, esikler


# --- Değerlendirme yardımcıları ------------------------------------------------------------


def kapsama(kume, y):
    """Gerçek etiketin kümede olduğu örneklerin oranı. Garanti: ≥ 1 − α."""
    return kume[np.arange(len(y)), y].mean()


def ortalama_boyut(kume):
    """Kümelerin ortalama eleman sayısı (0, 1 ya da 2). Küçük olan daha bilgilendirici."""
    return kume.sum(axis=1).mean()


def kume_turleri(kume):
    """Her küme türünün oranı: {0}, {1}, {0,1} ("emin değilim") ve ∅ (boş)."""
    sifir, bir = kume[:, 0], kume[:, 1]
    return {
        "{0}": np.mean(sifir & ~bir),
        "{1}": np.mean(~sifir & bir),
        "{0,1}": np.mean(sifir & bir),
        "boş": np.mean(~sifir & ~bir),
    }


# --- Dağılım kayması altında uyumlu tahmin --------------------------------------------------------


def agirlikli_esikler(s_kal, w_kal, w_yeni, alfa):
    """Ağırlıklı uyumlu tahmin (Tibshirani ve ark., 2019). Kalibrasyon örnekleri, yeni verideki
    yoğunluğun kalibrasyon verisindeki yoğunluğa oranıyla (w = dP_yeni / dP_kal) ağırlıklandırılır.

    Her yeni örnek için: p_i = w_i / (Σ w_kal + w_yeni), yeni örneğin kendi payı ∞ noktasına konur;
    q̂ = birikimli ağırlığı 1 − α'ya ulaştıran en küçük s_i. Ulaşılamazsa q̂ = ∞.
    Tüm ağırlıklar eşitse standart esik() ile aynı sonucu verir. Dönen: her yeni örnek için q̂ dizisi."""
    sira = np.argsort(s_kal)
    s_sirali, w_sirali = s_kal[sira], w_kal[sira]
    birikimli = np.cumsum(w_sirali)
    toplam = birikimli[-1]
    w_yeni = np.atleast_1d(w_yeni)
    hedef = (1 - alfa) * (toplam + w_yeni) - 1e-12
    idx = np.searchsorted(birikimli, hedef, side="left")
    q = np.full(len(w_yeni), np.inf)
    ulasti = idx < len(s_sirali)
    q[ulasti] = s_sirali[idx[ulasti]]
    return q


def aci(s_kal, p_akis, y_akis, alfa, gamma=0.005):
    """Uyarlanabilir uyumlu çıkarım (Gibbs ve Candès, 2021). Örnekler zaman sırasıyla gelir.
    t anında α_t ile q̂_t = esik(s_kal, α_t) hesaplanır ve küme kurulur; gerçek etiket görülünce
    hata err_t = 1{y_t ∉ C_t} ile α güncellenir:  α_{t+1} = α_t + γ (α − err_t).
    Hata çok olursa α_t küçülür (kümeler büyür), az olursa büyür (kümeler küçülür).
    Dönen: (kümeler (n, 2), α izi (n,))."""
    s_sirali = np.sort(s_kal)
    n = len(s_sirali)
    kumeler = np.zeros((len(p_akis), 2), dtype=bool)
    iz = np.empty(len(p_akis))
    a = alfa
    for t, (p, y) in enumerate(zip(p_akis, y_akis)):
        iz[t] = a
        k = int(np.ceil((n + 1) * (1 - a) - 1e-9))
        q = np.inf if k > n else (-np.inf if k < 1 else s_sirali[k - 1])
        kumeler[t] = (p <= q, 1 - p <= q)
        hata = 0.0 if kumeler[t, y] else 1.0
        a = a + gamma * (alfa - hata)
    return kumeler, iz
