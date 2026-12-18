"""VUS grafiklerinde yüzdeler küme türü dağılımını, küçük grupta kareler tekil kayıtları gösterir."""

import grafikler  # noqa: F401  (ortak yazı tipi ve Agg)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

MAVI, YESIL, SARI, GRI = "#225984", "#08786e", "#f1bd64", "#c6cfd9"
Y = np.array([0, 1, 2.6, 3.6, 5.2, 6.2])


def yuzde(oran):
    return f"%{100 * oran:.2f}".replace(".", ",")


def cerceve(genel, sag=0.85):
    fig, ax = plt.subplots(figsize=(8.1, 3.6))
    fig.subplots_adjust(left=0.227, right=sag, top=0.86, bottom=0.19)
    ax.set_yticks(Y, [f"%{hedef}   {ad.capitalize()}" for hedef, ad in
                      zip(genel["hedef (%)"], genel["yöntem"])])
    ax.set_ylim(Y[-1] + 0.6, -0.65)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    for y in [1.8, 4.4]:
        ax.axhline(y, color="#dde3e8", lw=0.8, zorder=0)
    return fig, ax


def kaydet(fig, dosya):
    fig.savefig(dosya, dpi=220, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def sekilleri_kaydet(genel, alt, detay, klasor):
    fig, ax = cerceve(genel)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"%{t}" for t in range(0, 101, 20)])
    sol = np.zeros(len(genel))
    for tur, renk, ad in [("{0}", MAVI, "{0} Benign"), ("{1}", YESIL, "{1} Patojenik"),
                          ("{0,1}", SARI, "{0, 1} İki etiket"), ("boş", GRI, "Boş küme")]:
        oran = 100 * genel[f"{tur} oran"].to_numpy()
        ax.barh(Y, oran, left=sol, height=0.75, color=renk, label=ad)
        for x, w, y in zip(sol, oran, Y):
            if w >= 4:
                ax.text(x + w/2, y, f"{w:.1f}".replace(".", ","), ha="center", va="center",
                        color="white" if renk in (MAVI, YESIL) else "#182938", fontsize=8 if w < 6 else 10)
        sol += oran
    ax.text(110, -0.94, "Tek etiket", ha="center", weight="bold")
    for y, oran in zip(Y, genel["tek oran"]):
        ax.text(110, y, yuzde(oran), va="center", ha="center", weight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.43, -0.13), frameon=False, columnspacing=1.4)
    kaydet(fig, klasor / "sekil_5_7_vus.png")

    fig, ax = cerceve(genel, sag=0.92)
    ax.set_xlim(0, 115)
    ax.set_xticks(range(0, 101, 20), [f"%{t}" for t in range(0, 101, 20)])
    ax.grid(axis="x", color="#e6e9ed", lw=0.8)
    for grup, fark, renk, ad in [("AF yok", -0.2, MAVI, "AF bilgisi eksik"),
                                  ("AF gözlenen", 0.2, YESIL, "AF bilgisi mevcut")]:
        d = alt.loc[alt["alt grup"] == grup]
        ax.barh(Y + fark, 100 * d["tek oran"], height=0.34, color=renk, label=ad)
        for y, oran in zip(Y + fark, d["tek oran"]):
            ax.text(100 * oran + 1.5, y, yuzde(oran), va="center", fontsize=9)
    ax.set_title("Tek etiketli tahmin kümelerinin oranı", fontsize=11, pad=10)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.42, -0.13), frameon=False)
    kaydet(fig, klasor / "sekil_5_8_vus_af.png")

    # Sütunlar altı satırda da aynı kayıtları temsil eder. Sıralamada skor kullanılmaz.
    d = detay.sort_values(["label", "VariationID"])
    y = d["label"].to_numpy()
    n0 = int((y == 0).sum())
    fig, ax = cerceve(genel)
    ax.set_xlim(-0.55, len(d) - 0.45)
    ax.set_xticks([])
    ax.axvline(n0 - 0.5, color="#445462", lw=1)
    for x, metin in [((n0 - 1)/2, f"Benign (n = {n0})"),
                     ((n0 + len(d) - 1)/2, f"Patojenik (n = {len(d) - n0})"),
                     (len(d) + 0.9, "Kapsanan")]:
        ax.text(x, -0.96, metin, ha="center", weight="bold")
    renkler = {"Uyumlu tek etiket": MAVI, "Uyumsuz tek etiket": "#b44039", "İki etiket": SARI, "Boş küme": GRI}
    for satir, ad, hedef in zip(Y, genel["yöntem"], genel["hedef (%)"]):
        kapsanan = 0
        for i, (gercek, tahmin) in enumerate(zip(y, d[f"{ad} %{hedef}"])):
            dogru = tahmin == f"{{{gercek}}}"
            tur = {"∅": "Boş küme", "{0,1}": "İki etiket"}.get(
                tahmin, "Uyumlu tek etiket" if dogru else "Uyumsuz tek etiket")
            ax.add_patch(Rectangle((i - 0.43, satir - 0.37), 0.86, 0.74, color=renkler[tur], lw=0))
            ax.text(i, satir, tahmin, ha="center", va="center", fontsize=9,
                    color="#182938" if tahmin in ("∅", "{0,1}") else "white")
            kapsanan += int(dogru or tahmin == "{0,1}")
        ax.text(len(d) + 0.9, satir, f"{kapsanan}/{len(d)}", ha="center", va="center", weight="bold")
    ax.legend(handles=[Patch(color=c, label=ad) for ad, c in renkler.items()],
              ncol=4, loc="upper center", bbox_to_anchor=(0.43, -0.02), frameon=False, columnspacing=1.4)
    kaydet(fig, klasor / "sekil_5_9_vus_yeniden.png")
