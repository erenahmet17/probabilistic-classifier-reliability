"""Genel kapsama, temerrüt sınıfı ve tek etiketli kümeler."""

import matplotlib.pyplot as plt
import numpy as np

from model_grafik import STIL, CIZGI, YAZI, sayi, temizle
from modelleme import XGB, LR


def kapsama_sekli(sonuc, yol):
    secim = [(sonuc.deney == "deney_1_B") & (sonuc.model == XGB),
             (sonuc.küme == "zamansal") & (sonuc.model == LR)]
    olcutler = [("kapsama", "Genel kapsama"), ("kapsama_1", "Temerrüt kapsaması"),
                ("tek", "Tek etiketli kümeler")]
    yontemler = [("standart", "Standart", "#185C8B"), ("sınıf koşullu", "Sınıf koşullu", "#168075"),
                 ("APS", "APS", "#BB4B14")]
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(1, 3, figsize=(9.8, 4.2), sharey=True)
        fig.subplots_adjust(left=.065, right=.995, top=.84, bottom=.29, wspace=.11)
        for ax, (kolon, baslik) in zip(axs, olcutler):
            temizle(ax)
            ax.grid(axis="y", color=CIZGI, lw=.6)
            ax.set_title(baslik, fontsize=11.5, weight="bold", pad=9)
            ax.set_ylim(0,111)
            ax.set_yticks(np.arange(0,101,20))
            ax.set_xticks([0,1], ["2014 B\nXGBoost", "Ocak 2016\nLojistik regresyon"])
            ax.tick_params(labelsize=9)
            if kolon != "tek":
                ax.axhline(95, color="#465769", ls=(0, (3, 3)), lw=1.2, zorder=3)
            for i, (anahtar, isim, renk) in enumerate(yontemler):
                d = (sonuc.α == .05) & (sonuc.yöntem == anahtar)
                deger = [100*sonuc.loc[d & maske, kolon].item() for maske in secim]
                x = np.arange(2) + (i-1)*.267
                ax.bar(x, deger, width=.23, color=renk, label=isim)
                for xx, yy in zip(x,deger):
                    ax.text(xx, yy+2.6, sayi(yy,1), weight="bold", color=renk, ha="center",
                            fontsize=8.5, zorder=4, bbox=dict(fc="white", ec="none", pad=.2))
        axs[0].set_ylabel("Oran (%)", color=YAZI)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.52,.02))
        fig.savefig(yol, dpi=235, facecolor="white")
        plt.close(fig)
