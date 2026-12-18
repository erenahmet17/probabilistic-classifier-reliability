"""Skor aralıklarına göre kalibrasyon farkları ve gözlenen oranların belirsizliği."""

import grafikler  # noqa: F401  (rapor yazı tipi ve arka uç)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np


KUMELER = {"test": "Varyant testi", "gen_test": "Görülmemiş genler", "ekim": "Ekim 2026"}
YONTEMLER = {"ham": "Ham", "Platt (global)": "Platt", "izotonik (global)": "İzotonik"}
ARALIK_ETIKET = ["0 ≤ p < 0,001", "0,001 ≤ p < 0,10", "0,10 ≤ p < 0,90",
                  "0,90 ≤ p ≤ 0,99", "0,99 < p ≤ 1"]
KOYU = "#182F40"
MAVI = "#155882"
TURUNCU = "#AC4724"


def fark_etiketi(fark):
    if 0 < abs(fark) < .005:
        return f"{fark:+.3f}".replace(".", ",").replace("-", "−")
    return (f"{fark:+.2f}" if fark else "0,00").replace(".", ",").replace("-", "−")


def fark_grafigi(tablo, yol):
    """Renk ve imzalı sayı gözlenen oran ile ortalama skor farkını gösterir."""
    renk = LinearSegmentedColormap.from_list("fark", [TURUNCU, "#F7F8F7", MAVI])
    norm = Normalize(-5.5, 5.5)
    fig, eksenler = plt.subplots(1, 3, figsize=(9.2, 4.45))
    fig.subplots_adjust(left=.168, right=.991, top=.815, bottom=.232, wspace=.095)
    veri = tablo.set_index(["küme", "yöntem", "aralık"])
    for a, (ax, (ad, baslik)) in enumerate(zip(eksenler, KUMELER.items())):
        ax.set_title(baslik, color=KOYU, weight="bold", fontsize=11, pad=11)
        ax.set_xticks(range(3), list(YONTEMLER.values()))
        ax.xaxis.tick_top()
        ax.set_yticks(range(5), ARALIK_ETIKET if a == 0 else [""] * 5)
        ax.tick_params(length=0, pad=5, colors=KOYU)
        ax.set_xlim(-.5, 2.5)
        ax.set_ylim(4.5, -.5)
        ax.spines[:].set_visible(False)
        for i, aralik in enumerate(tablo["aralık"].unique()):
            for j, yontem in enumerate(YONTEMLER):
                r = veri.loc[(ad, yontem, aralik)]
                fark = 100 * r["fark"]
                fon = renk(norm(fark)) if r.n else "#E4E8EB"
                ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, facecolor=fon,
                                           edgecolor="white", linewidth=1.6))
                metin = "white" if abs(fark) > 3.05 else KOYU
                ax.text(j, i-.13, fark_etiketi(fark) if r.n else "—", ha="center",
                        va="center", color=metin, weight="bold", fontsize=10.5)
                ax.text(j, i+.22, f"n={int(r.n):,}".replace(",", "."), ha="center",
                        va="center", color=metin, fontsize=8.5)
    cax = fig.add_axes([.29, .121, .58, .029])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=renk), cax=cax,
                       orientation="horizontal", ticks=[-5, -2.5, 0, 2.5, 5])
    bar.set_ticklabels(["−5", "−2,5", "0", "+2,5", "+5"])
    bar.ax.tick_params(length=0, pad=3, labelsize=9, colors=KOYU)
    bar.outline.set_visible(False)
    fig.text(.58, .025, "Gözlenen pozitif oranı − ortalama skor (yüzde puan)",
             ha="center", color=KOYU, fontsize=10)
    fig.savefig(yol, dpi=240, facecolor="white")
    plt.close(fig)


def ust_aralik_grafigi(tablo, yol):
    """Her iki yüksek skor aralığını aynı ölçekte, ayrı panellerde göster."""
    fig, eksenler = plt.subplots(1, 2, figsize=(8, 4.6), sharey=True)
    fig.subplots_adjust(left=.226, right=.97, top=.89, bottom=.205, wspace=.12)
    veri = tablo.set_index(["küme", "yöntem", "aralık"])
    for a, ax in enumerate(eksenler):
        aralik = tablo["aralık"].unique()[3+a]
        ax.set_title(ARALIK_ETIKET[3+a], color=KOYU, weight="bold", fontsize=11, pad=10)
        ax.set_ylim(12.1, -.35)
        ax.set_xlim(90, 100.45)
        ax.set_xticks(np.arange(90, 101, 2))
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, colors=KOYU)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#D6E0E6", lw=.65)
        for i, (ad, baslik) in enumerate(KUMELER.items()):
            y0 = 4.25*i
            if i:
                ax.axhline(y0-.67, color="#CBD7DE", lw=.8)
            if not a:
                ax.text(-.58, y0, baslik, transform=ax.get_yaxis_transform(), va="center",
                        color=KOYU, weight="bold", fontsize=10)
            for j, (yontem, ad_yontem) in enumerate(YONTEMLER.items(), 1):
                r = veri.loc[(ad, yontem, aralik)]
                y = y0 + j
                if not a:
                    ax.text(-.53, y, ad_yontem, transform=ax.get_yaxis_transform(),
                            va="center", color=KOYU)
                if not r.n:
                    continue
                ax.hlines(y+.10, 100*r.wilson95_alt, 100*r.wilson95_üst, color=MAVI, lw=1.5)
                ax.plot(100*r.pozitif_oranı, y+.10, "o", ms=5, color=MAVI)
                ax.plot(100*r.ortalama_skor, y-.14, "D", ms=4.5, color=TURUNCU,
                        markeredgecolor="white", markeredgewidth=.5)
    fig.legend(handles=[Line2D([], [], color=MAVI, marker="o", lw=1.5,
                               label="Pozitif etiket oranı ve %95 Wilson güven aralığı (%)"),
                        Line2D([], [], color=TURUNCU, marker="D", ls="none",
                               label="Ortalama skor (%)")],
               ncol=2, loc="lower center", bbox_to_anchor=(.5, .018), frameon=False)
    fig.savefig(yol, dpi=240, facecolor="white")
    plt.close(fig)
