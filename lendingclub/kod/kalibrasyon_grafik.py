"""Aynı kredi gruplarında olasılık tahminleri ve zamansal kalibrasyon hatası."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from model_grafik import STIL, CIZGI, YAZI, sayi, temizle
from modelleme import LR, XGB

RENK = {"Ham": "#185C8B", "Platt": "#BB4B14", "İzotonik": "#168075"}


def gruplar(g, yol):
    paneller = [
        ("deney_1_B", "test", XGB, "2014 · 60 değişken"),
        ("deney_2", "test", LR, "2011 · İç test"),
        ("deney_2", "zamansal", LR, "Ocak 2016 · Zamansal test")]
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(1, 3, figsize=(9.3, 3.85), sharey=True)
        fig.subplots_adjust(left=.082, right=.985, top=.79, bottom=.27, wspace=.13)
        for ax, (ad, kume, model, baslik) in zip(axs, paneller):
            temizle(ax)
            d = g[(g.deney == ad) & (g.kume == kume) & (g.model == model)].sort_values("grup")
            assert len(d) == 10
            x, y = d.grup, d.gozlenen*100
            ax.set_title(baslik, weight="bold", pad=25, fontsize=11)
            ax.text(.5, 1.045, model, ha="center", transform=ax.transAxes)
            ax.grid(axis="y", color=CIZGI, lw=.65)
            ax.set(ylim=(0, 33), xlim=(.65, 10.35))
            ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            ax.tick_params(labelsize=9)
            ax.yaxis.set_major_locator(MultipleLocator(5))
            ax.errorbar(x, y, yerr=[y-d.alt_95*100, d.ust_95*100-y], capsize=2.1,
                        elinewidth=1, fmt="o", color=YAZI, mec="white", mew=.65,
                        markersize=4.8, zorder=5, label="Gözlenen ve %95 Wilson aralığı")
            for ad, kolon, stil in [("Ham","ham","-"), ("Platt","platt","--"),
                                    ("İzotonik","izotonik",":")]:
                ax.plot(x, d[kolon]*100, color=RENK[ad], ls=stil, lw=1.8, label=ad)
        axs[0].set_ylabel("Temerrüt oranı ve tahmin (%)", color=YAZI)
        fig.text(.53,.145,"Ham tahminle belirlenen risk grubu (1 en düşük, 10 en yüksek)",
                 ha="center", fontsize=10)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, loc="lower center", ncol=4, fontsize=9.5,
                   bbox_to_anchor=(.53,.006))
        fig.savefig(yol, dpi=240, facecolor="white")
        plt.close(fig)


def ece_donem(sonuc, yol):
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
        fig.subplots_adjust(left=.10, right=.98, top=.85, bottom=.25, wspace=.10)
        for ax, model in zip(axs, (LR, XGB)):
            temizle(ax)
            ax.grid(axis="y", color=CIZGI, lw=.6)
            ax.set_title(model, fontsize=11.5, weight="bold", pad=12)
            d = sonuc[(sonuc.deney == "deney_2") & (sonuc.model == model)]
            p = d.pivot(index="kume", columns="yontem", values="ece10").loc[["test","zamansal"]]*100
            for i, (ad, renk) in enumerate(RENK.items()):
                x = np.arange(2) + (i-1)*.25
                ax.bar(x,p[ad],width=.23,color=renk,label=ad)
                for xx, yy in zip(x,p[ad]):
                    ax.text(xx,yy+.10,sayi(yy), ha="center", fontsize=9, color=renk,
                            weight="bold", bbox=dict(fc="white", ec="none", pad=.2))
            ax.set_xticks([0,1], ["2011 iç testi","Ocak 2016"])
            ax.set_ylim(0,4.45)
            ax.yaxis.set_major_locator(MultipleLocator(1))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: sayi(n, 0)))
        axs[0].set_ylabel("ECE (yüzde puan)", color=YAZI)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.53,.015))
        fig.savefig(yol, dpi=240, facecolor="white")
        plt.close(fig)
