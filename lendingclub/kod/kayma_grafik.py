"""Ocak 2016 geri bildirim gerektirmeyen uyumlu tahmin karşılaştırması."""

import matplotlib.pyplot as plt
import numpy as np

from model_grafik import STIL, CIZGI, YAZI, sayi, temizle
from modelleme import LR, XGB

RENKLER = {"Standart":"#185C8B", "Ağırlıklı":"#B74817", "Sınıf koşullu":"#137C70"}


def hedef95(ana, yol):
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(1,3,figsize=(9.85,4.1),sharey=True)
        fig.subplots_adjust(left=.062,right=.99,top=.82,bottom=.255,wspace=.11)
        grup = ana[ana.hedef == 95].set_index(["model","yontem"])
        for ax, (ad,baslik) in zip(axs,[("kapsama","Genel kapsama"),
                                       ("kapsama_1","Temerrüt kapsaması"),("tek","Tek etiketli kümeler")]):
            temizle(ax)
            ax.set_title(baslik,fontsize=11.5,weight="bold",pad=9)
            ax.grid(axis="y",color=CIZGI,lw=.6)
            ax.set_ylim(0,111)
            ax.set_yticks(range(0,101,20))
            ax.set_xticks([0,1], [LR,XGB])
            ax.tick_params(labelsize=9)
            if ad!="tek":
                ax.axhline(95,color="#4B6573",ls=(0,(3,3)),lw=1,zorder=3)
            for i,(isim,renk) in enumerate(RENKLER.items()):
                v = [100*grup.loc[(m,isim),ad] for m in [LR,XGB]]
                x = np.arange(2)+(i-1)*.269
                ax.bar(x,v,.234,color=renk,label=isim)
                for xx,yy in zip(x,v):
                    ax.text(xx,yy+3.4,sayi(yy,1),ha="center",fontsize=8.5,
                            color=renk,weight="bold",zorder=4,bbox=dict(fc="white",ec="none",pad=.3))
        axs[0].set_ylabel("Oran (%)",color=YAZI)
        h,l = axs[0].get_legend_handles_labels()
        fig.legend(h,l,loc="lower center",ncol=3,bbox_to_anchor=(.53,.036),frameon=False)
        fig.savefig(yol,dpi=230,facecolor="white")
        plt.close(fig)


def temerrut(ana, yol):
    with plt.rc_context(STIL):
        fig, axs = plt.subplots(1,2,figsize=(8.35,3.95))
        fig.subplots_adjust(left=.16,right=.90,top=.81,bottom=.265,wspace=.56)
        for ax,m in zip(axs,[LR,XGB]):
            temizle(ax)
            ax.set_title(m,fontsize=11.5,weight="bold",pad=13)
            ax.grid(axis="x",color=CIZGI,lw=.6)
            ax.set_yticks([2,1,0],["%90","%95","%99"])
            ax.set_ylim(-.52,2.55)
            ax.set_xticks(np.arange(0,101,20))
            ax.set_xlim(-3,101)
            ax.tick_params(labelsize=9)
            for i,(ad,renk) in enumerate(RENKLER.items()):
                d = ana[(ana.model==m)&(ana.yontem==ad)].sort_values("hedef")
                y = np.array([2,1,0])+(1-i)*.28
                v = d.kapsama_1.to_numpy()*100
                ax.hlines(y,0,v,color=renk,lw=1.25)
                ax.scatter(v,y,s=22,color=renk,label=ad,zorder=3)
                for x,yy in zip(v,y):
                    ax.text(x+3,yy,sayi(x,1),ha="left",va="center",fontsize=9,color=renk,
                            weight="bold",bbox=dict(fc="white",ec="none",pad=.25))
        axs[0].set_ylabel("Hedef kapsama",color=YAZI)
        fig.text(.52,.14,"Temerrütle sonuçlanan kredilerde kapsama (%)",ha="center")
        h,l = axs[0].get_legend_handles_labels()
        fig.legend(h,l,loc="lower center",ncol=3,bbox_to_anchor=(.52,.005),frameon=False)
        fig.savefig(yol,dpi=230,facecolor="white")
        plt.close(fig)
