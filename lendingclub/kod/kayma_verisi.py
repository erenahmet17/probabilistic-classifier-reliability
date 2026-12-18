"""Zamansal deneyin 18 girdisini ve Ocak 2016 zaman denetimini hazırlar."""

import gzip
import json

import numpy as np
import pandas as pd

from modelleme import BILGI, HAZIR, KOK
from kredi_tahsilat import HAM, ozet

GIRDI = BILGI["ozellikler"]["deney_2"]
ESKI = HAZIR / BILGI["dosyalar"]["deney_2"]
OCAK = KOK / "veri/degerlendirme/ocak_2016_kayma.parquet"
BELGE = OCAK.with_suffix(".json")
HAM_X = [c for c in GIRDI if c not in ("kredi_gecmisi_ay","fico")] + [
    "earliest_cr_line","fico_range_low","fico_range_high"]
DENETIM = ["id","term","application_type","issue_d","loan_status","last_pymnt_d",
           "settlement_date","debt_settlement_flag_date"]


def ocak_oku():
    """Etiket durumunu filtrelemeden Ocak ayındaki bütün uygun kredileri al."""
    assert ozet(HAM) == BILGI["sha256"]
    with gzip.open(HAM, "rt", encoding="utf-8") as f:
        kolon = f.readline().strip().split(",")
    tarih_alanlari = [c for c in kolon if c.endswith("_d") or "date" in c]
    belge = json.loads(BELGE.read_text(encoding="utf-8")) if BELGE.exists() else {}
    if OCAK.exists() and belge.get("kaynak") == BILGI["sha256"] and belge.get("alt_kume")==ozet(OCAK):
        ham = pd.read_parquet(OCAK)
    else:
        parcalar = []
        for d in pd.read_csv(HAM, usecols=HAM_X+DENETIM, dtype={"id":"string"},
                             chunksize=120_000, low_memory=False):
            al = (d.issue_d.eq("Jan-2016") & d.term.str.strip().eq("36 months")
                  & d.application_type.eq("Individual"))
            if al.any():
                parcalar.append(d.loc[al].copy())
        ham = pd.concat(parcalar,ignore_index=True).sort_values("id",ignore_index=True)
        assert len(ham)==22448 and ham.id.is_unique
        OCAK.parent.mkdir(exist_ok=True,parents=True)
        ham.to_parquet(OCAK,index=False)
        pd.testing.assert_frame_equal(ham,pd.read_parquet(OCAK),check_exact=True)
        BELGE.write_text(json.dumps({"kaynak":BILGI["sha256"],"alt_kume":ozet(OCAK),
                                     "n":len(ham)},indent=2), encoding="utf-8")
    assert ham.issue_d.eq("Jan-2016").all() and ham.id.is_unique and len(ham)==22448
    return ham, tarih_alanlari


def zaman_denetimi(ham):
    """Son ödeme ve uzlaşma alanları yalnızca tarih kapsamını incelemek içindir."""
    ay = pd.to_datetime(ham.last_pymnt_d,format="%b-%Y")
    d = pd.DataFrame({"durum":ham.loan_status, "ay":ay, "ayni":ay.eq("2016-01-01"),
                      "sonraki":ay.gt("2016-01-01"), "eksik":ay.isna(),
                      "uzlasma":ham.settlement_date.notna(),
                      "uzlasma_isareti":ham.debt_settlement_flag_date.notna()})
    assert not ay.lt("2016-01-01").any()
    return d.groupby("durum",as_index=False).agg(
        n=("durum","size"), ilk_son_odeme=("ay","min"), son_son_odeme=("ay","max"),
        ocakta=("ayni","sum"), ocaktan_sonra=("sonraki","sum"), eksik=("eksik","sum"),
        uzlasma_tarihi=("uzlasma","sum"), isaret_tarihi=("uzlasma_isareti","sum"))


def ozellikler(ham):
    """01'deki satır dönüşümlerini sonuçtan bağımsız olarak eksiksiz kohorta uygula."""
    x = ham.set_index("id")[HAM_X].copy()
    x["fico"] = (x.pop("fico_range_low")+x.pop("fico_range_high")) / 2
    ilk = pd.to_datetime(x.pop("earliest_cr_line"),format="%b-%Y")
    x["kredi_gecmisi_ay"] = (12*(2016-ilk.dt.year) + 1 - ilk.dt.month).astype("int32")
    kod = {"< 1 year": 0, "1 year": 1, **{f"{a} years":a for a in range(2,10)}, "10+ years":10}
    sure = x.emp_length.map(kod)
    assert sure.isna().equals(x.emp_length.isna())
    x["emp_length"] = sure.astype(float)
    x = x[GIRDI].sort_index()
    assert x.shape == (22448,18) and x.index.is_unique
    assert x.kredi_gecmisi_ay.ge(0).all() and x.fico.notna().all()
    return x


def girdileri_oku(ham):
    """2011 eğitim girdileri, 2011 kalibrasyon girdileri, Ocak ayının tüm girdileri."""
    hazir = pd.read_parquet(ESKI, columns=["id","kume"]+GIRDI).set_index("id")
    def bolum(ad):
        return hazir.loc[hazir.kume==ad,GIRDI].sort_index()
    a,k,z = [bolum(b) for b in ("egitim","kal","zamansal")]
    yeni = ozellikler(ham)
    pd.testing.assert_frame_equal(yeni.loc[z.index],z,check_exact=True,check_dtype=False)
    assert len(yeni.index.difference(z.index))==140
    assert len(a)==8461 and len(k)==2820 and len(z)==22308
    assert len(a.index.union(k.index).union(yeni.index)) == len(a)+len(k)+len(yeni)
    return a,k,yeni
