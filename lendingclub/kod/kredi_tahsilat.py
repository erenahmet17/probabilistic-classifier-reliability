"""06 için ayrılmış kredilerin tahsilatlarını ham kaynaktan kimlikle eşleştirir."""

import hashlib
import json

import numpy as np
import pandas as pd

from modelleme import BILGI, KOK, CIKTI

SKOR = KOK / "veri/tahminler"
HAM = KOK / "veri/ham" / BILGI["kaynak"]
TUTAR = KOK / "veri/degerlendirme/tahsilatlar.parquet"
BILDIRIM = TUTAR.with_suffix(".json")
ALAN = ["loan_amnt", "funded_amnt", "total_pymnt", "total_rec_prncp", "total_rec_int",
        "total_rec_late_fee", "recoveries", "collection_recovery_fee", "out_prncp"]


def ozet(dosya):
    with dosya.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def kimlikler():
    s = pd.read_parquet(SKOR / "ham_skorlar.parquet", columns=["id", "tarih", "kume", "y"])
    ids = s.drop_duplicates().reset_index(drop=True)
    assert ids.id.is_unique and len(ids) == 92976
    assert not ids.id.isin(pd.read_parquet(CIKTI/"02_katlar.parquet", columns=["id"]).id).any()
    assert set(ids.kume) == {"kal","test","zamansal"}
    return ids


def eslestir(ids):
    """Ham dosya yalnızca sonuç değerlendirmesi için taranır, nakit akışları modele gitmez."""
    assert ozet(HAM) == BILGI["sha256"]
    parcalar = []
    for parca in pd.read_csv(HAM, usecols=["id","issue_d","loan_status"] + ALAN,
                             dtype={"id":"string"}, chunksize=120_000, low_memory=False):
        parcalar.append(parca[parca.id.isin(ids.id)].copy())
    raw = pd.concat(parcalar, ignore_index=True)
    assert len(raw) == len(ids) and raw.id.is_unique
    return raw


def oku_tahsilat():
    ids = kimlikler()
    # İlk taramadan sonra kaynağın ve kayıtlı alt kümenin özetlerini kontrol et.
    belge = json.loads(BILDIRIM.read_text(encoding="utf-8")) if BILDIRIM.exists() else {}
    hazir = (TUTAR.exists() and belge.get("ham") == BILGI["sha256"]
             and belge.get("alt_kume") == ozet(TUTAR) and ozet(HAM) == BILGI["sha256"])
    raw = pd.read_parquet(TUTAR) if hazir else eslestir(ids)
    d = ids.merge(raw, on="id", how="left", validate="one_to_one")
    assert len(d) == len(raw) and not d.isna().any().any()
    assert d.y.eq(d.loan_status.map(BILGI["hedef"])).all()
    assert d.tarih.eq(pd.to_datetime(d.issue_d, format="%b-%Y")).all()
    assert np.isfinite(d[ALAN].to_numpy()).all() and d.funded_amnt.gt(0).all()
    assert d.out_prncp.eq(0).all() and d.recoveries.ge(d.collection_recovery_fee).all()
    # Tahsilat toplamı, geri kazanımı zaten içerir.
    bilesenler = ["total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries"]
    d["kontrol_farki"] = d.total_pymnt - d[bilesenler].sum(axis=1)
    assert d.kontrol_farki.abs().max() <= .010001
    d["donem"] = d.tarih.dt.year
    d["nakit"] = d.total_pymnt - d.collection_recovery_fee - d.funded_amnt
    d["oran"] = d.nakit / d.funded_amnt
    if not hazir:
        TUTAR.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(TUTAR, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(TUTAR), raw, check_exact=True)
        BILDIRIM.write_text(json.dumps({"ham": BILGI["sha256"], "alt_kume": ozet(TUTAR),
                                         "n": len(raw)}, indent=2), encoding="utf-8")
    return d
