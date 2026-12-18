"""Rapor şekilleri. DD-050: şekil başlığı rapordaki şeklin altına yazılır, bu yüzden
grafiklerde suptitle yok; yalnızca panel başlıkları var."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrikler import ece, kutu_istatistikleri

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})


def guvenilirlik_diyagrami(ax_ust, ax_alt, p, y, M=10, baslik="", xmax=1.0, M_ece=None):
    """Üstte güvenilirlik diyagramı, altta kutulardaki örnek sayısı (log ölçek).

    xmax < 1 → eksenler [0, xmax] aralığına yakınlaştırılır (olasılıkların çoğu küçükse; ör. LendingClub).
    M_ece    → başlıktaki ECE'nin kutu sayısı (verilmezse M). Şekilde ince kutular (M = 20) kullanılırken
               başlıkta tablolardaki ECE (M = 10) gösterilebilsin diye."""
    n_m, conf, acc = kutu_istatistikleri(p, y, M)
    merkez = (np.arange(M) + 0.5) / M
    dolu = n_m > 0

    ax_ust.plot([0, 1], [0, 1], "--", color="0.4", lw=1, label="Mükemmel kalibrasyon")
    ax_ust.bar(merkez[dolu], acc[dolu], width=1 / M, edgecolor="#1f3b5c", color="#8fb0d6", label="Gözlenen oran")
    ax_ust.plot(conf[dolu], acc[dolu], "o", color="#b2182b", ms=4, label="(güven, doğruluk)")
    ax_ust.set(xlim=(0, xmax), ylim=(0, xmax), ylabel="Gözlenen pozitif oranı (doğruluk)")
    m_ece = M_ece or M
    ece_metin = f"ECE (M = {m_ece})" if M_ece else "ECE"
    ax_ust.set_title(f"{baslik}\n{ece_metin} = {ece(p, y, m_ece):.4f}", fontsize=10)
    ax_ust.legend(loc="upper left", fontsize=8, frameon=False)

    ax_alt.bar(merkez, np.maximum(n_m, 0.5), width=1 / M, color="0.6", edgecolor="0.3")
    ax_alt.set(xlim=(0, xmax), yscale="log", xlabel="Tahmin edilen olasılık (güven)", ylabel="Örnek sayısı")


def guvenilirlik_karsilastirma(paneller, dosya, M=10, sutun=None, xmax=1.0, M_ece=None):
    """paneller: [(başlık, p, y), ...] → diyagramlar tek PNG'de.
    sutun verilirse paneller o kadar sütunluk satırlara bölünür (ör. 4 panel, sutun=2 → 2×2).
    xmax ve M_ece: guvenilirlik_diyagrami'na bakınız."""
    k = len(paneller)
    c = sutun or k
    r = int(np.ceil(k / c))
    fig, eksen = plt.subplots(
        2 * r, c, figsize=(4.2 * c, 5.6 * r), gridspec_kw={"height_ratios": [3, 1] * r}, squeeze=False
    )
    for j, (baslik, p, y) in enumerate(paneller):
        i, s = divmod(j, c)
        guvenilirlik_diyagrami(eksen[2 * i, s], eksen[2 * i + 1, s], p, y, M, baslik, xmax, M_ece)
    for j in range(k, r * c):  # boş kalan hücreler
        i, s = divmod(j, c)
        eksen[2 * i, s].axis("off")
        eksen[2 * i + 1, s].axis("off")
    fig.tight_layout()
    fig.savefig(dosya, dpi=200)
    plt.close(fig)


def duzeltme_fonksiyonlari(paneller, dosya):
    """Kalibrasyon fonksiyonlarını çizer: x = ham skor, y = düzeltilmiş olasılık.
    paneller: [(başlık, [(etiket, g, renk, çizgi), ...]), ...]; g bir NumPy dizisi alıp dizi döndüren fonksiyon."""
    s = np.linspace(0.001, 0.999, 999)
    fig, eksen = plt.subplots(1, len(paneller), figsize=(4.6 * len(paneller), 4.4), squeeze=False)
    for ax, (baslik, egriler) in zip(eksen[0], paneller):
        ax.plot([0, 1], [0, 1], "--", color="0.4", lw=1, label="Düzeltme yok (g(s) = s)")
        for etiket, g, renk, cizgi in egriler:
            ax.plot(s, g(s), cizgi, color=renk, lw=1.6, label=etiket)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Ham model skoru s", ylabel="Düzeltilmiş olasılık g(s)", title=baslik)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(dosya, dpi=200)
    plt.close(fig)
