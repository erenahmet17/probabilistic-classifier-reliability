"""Maliyet oranları ve nominal nakit farkı için rapor grafikleri."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from model_grafik import STIL, CIZGI, YAZI, sayi, temizle
from modelleme import LR, XGB

RENK = {"Ham":"#185C8B", "Platt":"#BB4B14", "İzotonik":"#168075"}
PANELLER = [("deney_1_B", "test", XGB, "2014 · 60 değişken"),
            ("deney_2", "test", LR, "2011 · İç test"),
            ("deney_2", "zamansal", LR, "Ocak 2016 · Zamansal test")]


def nakit_sekli(dolar, yol):
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(1,3,figsize=(9.5, 3.65), sharex=True, sharey=True)
        fig.subplots_adjust(left=.095, right=.985, bottom=.285, top=.755, wspace=.11)
        for ax, (ad,kume,model,baslik) in zip(axs, PANELLER):
            temizle(ax)
            veri = dolar[(dolar.deney == ad) & (dolar.model == model)
                         & (dolar.kume == kume)].set_index("yontem")
            ax.set_title(baslik, weight="bold", pad=24, fontsize=11)
            ax.text(.5,1.05,model,transform=ax.transAxes,ha="center")
            ax.set_yticks([2,1,0],list(RENK))
            ax.set_ylim(-.45,2.68)
            ax.set_xlim(-27,14)
            ax.xaxis.set_major_locator(MultipleLocator(10))
            ax.grid(axis="x",color=CIZGI,lw=.65)
            ax.axvline(0, color="#576677", ls="--", lw=1)
            for y,(isim,r) in zip((2,1,0),RENK.items()):
                a = veri.loc[isim]
                ax.hlines(y, a.alt95_05, a.ust95_05, color=r, lw=1.7)
                ax.vlines([a.alt95_05, a.ust95_05], y-.09,y+.09,color=r,lw=1)
                x = a.ortalama_fark_05
                ax.plot(x,y,"o",color=r,ms=5.5)
                ax.text(x,y+.22,sayi(x),ha="center",color=r,weight="bold",
                        bbox=dict(fc="white",ec="none",pad=.3))
        fig.text(.54,.107,"Kredi başına nakit farkı (ABD doları)",ha="center",fontsize=10.5)
        fig.text(.54,.024,"Maliyet eşiği ile 0,5 eşiği arasındaki fark ve %95 eşli bootstrap aralığı",
                 ha="center",fontsize=9.5)
        fig.savefig(yol,dpi=235,facecolor="white")
        plt.close(fig)


def senaryo_sekli(senaryo, yol):
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(2,1,figsize=(7.65,4.75))
        fig.subplots_adjust(left=.17,right=.975,bottom=.18,top=.89,hspace=.8)
        for ax, (ad,kume,model,baslik) in zip(axs,PANELLER[::2]):
            temizle(ax)
            d = senaryo[(senaryo.deney == ad) & (senaryo.model == model)
                        & (senaryo.kume == kume)].copy()
            d["azalma"] = -100*d.fark_05/d.gozlenen_05
            tablo = d.pivot(index="yontem",columns="r",values="azalma").loc[list(RENK)]
            ax.set_title(f"{baslik}  ·  {model}",weight="bold",fontsize=11,pad=7)
            ax.set_xticks(np.arange(5),[str(int(r)) for r in tablo.columns])
            ax.set_yticks(np.arange(3),list(tablo.index))
            for i, satir in enumerate(tablo.to_numpy()):
                for j, v in enumerate(satir):
                    renk = plt.cm.Blues(.055 + .83*np.clip(v/75,0,1)) if v >= 0 else "#F6DECE"
                    ax.add_patch(plt.Rectangle((j-.49,i-.48),.98,.96,fc=renk,ec="none"))
                    ax.text(j,i,sayi(v if abs(v)>.005 else 0),ha="center",va="center",
                            color="white" if v>52 else YAZI,weight="bold")
            ax.set_xlim(-.5,4.5)
            ax.set_ylim(2.5,-.5)
        fig.text(.57,.074,"Yanlış negatif maliyetinin yanlış pozitif maliyetine oranı",
                 ha="center",fontsize=10)
        fig.text(.53,.014,"Hücreler 0,5 eşiğine göre maliyetteki azalmayı (%) gösterir. Negatif değer artış anlamına gelir.",
                 ha="center",fontsize=9)
        fig.savefig(yol,dpi=235,facecolor="white")
        plt.close(fig)
