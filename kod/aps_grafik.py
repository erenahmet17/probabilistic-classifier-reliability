"""İç testlerde %95 hedefinde pozitif sınıf kapsamaları ve küme dağılımı."""

import grafikler  # noqa: F401  (rapor yazı tipi ve arka uç)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def yuzde(x):
    return f"{100*x:.2f}".replace(".", ",")


def karsilastirma_grafigi(ozet, yol):
    tablo = ozet[(ozet["küme"] == "test") & (ozet["α"] == .05)]
    tablo = tablo.set_index(["veri", "model", "yöntem"])
    tek, iki, bos = "#18537A", "#BDDBE9", "#C25624"
    koyu, cizgi = "#182F40", "#D7E1E6"
    gruplar = list(tablo.index.droplevel("yöntem").unique())
    tek_grup = len(gruplar) == 1
    fig, (ad, sol, sag) = plt.subplots(1, 3, figsize=(8.3, 2.35 + 1.4*(len(gruplar)-1)),
        gridspec_kw={"width_ratios": [1.55, 2.3, 2.8]})
    fig.subplots_adjust(left=.02, right=.98, top=.82 if tek_grup else .91,
                        bottom=.32 if tek_grup else .155, wspace=.12)
    for ax in (ad, sol, sag):
        ax.set_ylim(3.5 + 4.3*(len(gruplar)-1), -.45)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", labelsize=9, colors=koyu, length=0, pad=4)
        for i in range(len(gruplar)-1):
            ax.axhline(3.67 + 4.3*i, color=cizgi, lw=.8)
    ad.set_axis_off()
    yakin = tablo["kapsama_1"].min() >= .90
    sol.set_xlim(89 if yakin else 59, 101)
    sol.set_xticks([90, 92, 94, 96, 98, 100] if yakin else [60, 70, 80, 90, 100])
    sol.grid(axis="x", color=cizgi, lw=.6)
    sol.axvline(95, color="#944020", linestyle="--", lw=1.2)
    sag.set_xlim(0, 100)
    sag.set_xticks([0, 25, 50, 75, 100])
    for ax, baslik in zip((ad, sol, sag), ("Veri ve yöntem", "Pozitif sınıf kapsaması (%)",
                                           "Tahmin kümelerinin dağılımı (%)")):
        ax.set_title(baslik, fontsize=11, color=koyu, fontweight="bold", pad=10, loc="left")

    for i, (veri, model) in enumerate(gruplar):
        y0 = i * 4.3
        ad.text(0, y0, f"{veri} · {model}", weight="bold", color=koyu,
                fontsize=10, va="center", clip_on=False)
        for j, yontem in enumerate(("standart", "sınıf koşullu", "APS"), start=1):
            satir = tablo.loc[(veri, model, yontem)]
            y = y0 + j
            ad.text(.04, y, yontem.capitalize() if yontem != "APS" else yontem,
                    va="center", color=koyu)
            x = 100 * satir["kapsama_1"]
            sol.plot(x, y, "o", color=tek, ms=6)
            sola = x > (92.5 if yakin else 80)
            bosluk = .55 if yakin else 1.75
            sol.text(x + (-bosluk if sola else bosluk), y, yuzde(satir["kapsama_1"]),
                     ha="right" if sola else "left", va="center", fontsize=9.5, color=koyu,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": .3})
            bas = 0
            for tur, renk in [("tek", tek), ("iki", iki), ("boş", bos)]:
                pay = 100 * satir[tur]
                sag.barh(y, pay, left=bas, color=renk, height=.72)
                if pay > 7:
                    sag.text(bas + pay / 2, y, f"{pay:.1f}".replace(".", ","),
                             color="white" if tur == "tek" else koyu, va="center", ha="center",
                             fontsize=9 if pay >= 12 else 8)
                bas += pay
    fig.legend(handles=[Line2D([0], [0], color="#944020", ls="--", label="%95 hedefi"),
                        Patch(color=tek, label="Tek etiket"), Patch(color=iki, label="İki etiket"),
                        Patch(color=bos, label="Boş küme")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .012))
    fig.savefig(yol, dpi=240, facecolor="white")
    plt.close(fig)
