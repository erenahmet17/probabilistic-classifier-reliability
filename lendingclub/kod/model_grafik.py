"""Ham model sonuçları için rapor şekilleri."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator


RENKLER = {"Lojistik regresyon": "#135A83", "XGBoost": "#AC4827"}
YAZI = "#1C3343"
CIZGI = "#D8E1E7"
STIL = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10, "text.color": YAZI, "xtick.color": YAZI, "ytick.color": YAZI}


def sayi(x, basamak=2):
    return f"{x:.{basamak}f}".replace(".", ",").replace("-", "−")


def temizle(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)


def kazanim_grafigi(fark, yol):
    with plt.rc_context(STIL):
        fig, eksenler = plt.subplots(1, 2, figsize=(8.4, 2.85))
        fig.subplots_adjust(left=.19, right=.98, top=.8, bottom=.30, wspace=.2)
        for a, (ax, olcut, ad) in enumerate(zip(eksenler, ["auc", "brier"],
                                              ["ROC-AUC artışı (B − A)", "Brier düşüşü (A − B)"])):
            temizle(ax)
            veri = fark[fark.olcut == olcut].set_index("model")
            ax.set_title(ad, fontsize=11.5, weight="bold", pad=12)
            ax.set_yticks([1, 0], list(RENKLER) if a == 0 else ["", ""])
            ax.set_ylim(-.44, 1.70)
            alt, ust = min(0, veri.alt_95.min()), max(0, veri.ust_95.max())
            pay = (ust - alt)*.12
            ax.set_xlim(alt-pay, ust+pay)
            ax.axvline(0, color="#62747C", lw=1, ls="--")
            ax.grid(axis="x", color=CIZGI, lw=.6)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            hane = 4 if olcut == "auc" else 5
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _, b=hane-1: sayi(x, b)))
            ax.tick_params(axis="x", labelsize=9)
            for i, (model, renk) in enumerate(RENKLER.items()):
                r = veri.loc[model]
                y = 1-i
                ax.hlines(y, r.alt_95, r.ust_95, color=renk, lw=1.8)
                ax.vlines([r.alt_95, r.ust_95], y-.07, y+.07, color=renk, lw=1.1)
                ax.plot(r.kazanim, y, "o", color=renk, ms=6)
                ax.text(r.kazanim, y+.20, sayi(r.kazanim, hane), ha="center", color=renk,
                        weight="bold", bbox=dict(facecolor="white", ec="none", pad=.5))
        fig.text(.5, .065, "2014 testi   ·   Pozitif değerler B lehine   ·   Çizgiler %95 eşli bootstrap aralıklarını gösterir",
                 ha="center", fontsize=9.5)
        fig.savefig(yol, dpi=230, facecolor="white")
        plt.close(fig)


def donem_grafigi(test, yol):
    with plt.rc_context(STIL):
        fig, ax = plt.subplots(figsize=(7.9, 3.65))
        fig.subplots_adjust(left=.115, right=.97, bottom=.29, top=.92)
        temizle(ax)
        ax.set_xticks([0, 1], ["2011 iç testi", "Ocak 2016"])
        ax.set_ylabel("Temerrüt oranı ve ortalama skor (%)", color=YAZI)
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: sayi(x, 0)))
        ax.grid(axis="y", lw=.7, color=CIZGI)
        renk = {"Gözlenen": "#38414D", **RENKLER}
        for i, bolum in enumerate(("test", "zamansal")):
            veri = test[test.kume == bolum].set_index("model")
            assert veri.oran.nunique() == 1
            for j, (ad, r) in enumerate(renk.items()):
                deger = 100 * (veri.oran.iloc[0] if j == 0 else veri.loc[ad, "ort_skor"])
                x = i + (j-1)*.22
                ax.bar(x, deger, width=.195, color=r, label=ad if i == 0 else None)
                ax.text(x, deger+.38, sayi(deger), ha="center", weight="bold", color=r,
                        bbox=dict(facecolor="white", ec="none", pad=.3))
        ax.set_ylim(0, 100*max(test.oran.max(), test.ort_skor.max()) + 2.3)
        ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, -.42), frameon=False)
        fig.savefig(yol, dpi=230, facecolor="white")
        plt.close(fig)
