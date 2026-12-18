"""ClinVar research-v3 için iki ayrı VUS grubunu hazırlar. Kaynak pakete yazmaz."""

import numpy as np
import pandas as pd

import veri
from ekim_ham_skor import Predictor, ham_skor, sha256

KIMLIK = ["hgvs_id", "VariationID", "AlleleID"]
VERI = veri.KOK / "veri" / "clinvar"


def kaynagi_dogrula(dosya, beklenen):
    if sha256(dosya) != beklenen:
        raise ValueError(f"Kaynak dosyası research-v3 ile uyuşmuyor: {dosya.name}")


def ortusenleri_ayir(vus, bolmeler):
    """Temmuz'un etiketli bölmelerinde yer alan kimlikleri Ekim VUS'larından çıkar."""
    for alan in KIMLIK:
        if vus[alan].isna().any() or not vus[alan].is_unique:
            raise ValueError(f"VUS kimliği eksik veya tekrarlı: {alan}")
    maske = vus["hgvs_id"].isin(bolmeler["hgvs_id"])
    dislanan = vus.loc[maske, KIMLIK].merge(bolmeler[KIMLIK + ["split"]], on=KIMLIK,
                                            how="left", validate="one_to_one")
    kalan = vus.loc[~maske].copy()
    if dislanan["split"].isna().any() or any(kalan[k].isin(bolmeler[k]).any() for k in KIMLIK):
        raise ValueError("Temmuz ve Ekim kimlikleri arasında tutarsızlık var.")
    return kalan.reset_index(drop=True), dislanan


def ozellikler(dosya, grup, alanlar, *, alt_kume=False):
    """Yalnızca VUS kayıtlarını eşleştir. Tahmine yalnızca modelin dokuz özelliği girer."""
    sutunlar = KIMLIK + ["is_vus", "label", "consequence"] + alanlar
    filtre = [("is_vus", "=", True)]
    if alt_kume:
        filtre.append(("hgvs_id", "in", grup["hgvs_id"].tolist()))
    kaynak = pd.read_parquet(dosya, columns=sutunlar, filters=filtre)
    anahtar = ["hgvs_id", "VariationID"] if alt_kume else KIMLIK
    df = grup.merge(kaynak, on=anahtar, how="left", validate="one_to_one")
    if not (df["is_vus"].eq(True).fillna(False).all() and df["label"].isna().all()
            and df["consequence"].eq("missense").fillna(False).all()):
        raise ValueError("Kimlik, VUS durumu veya missense kapsamı eşleşmedi.")
    return df.drop(columns=["is_vus", "label"])


def yeniden_siniflananlar(model, temmuz, ekim, bolmeler):
    """Temmuz VUS özelliklerinden skorla. Ekim sınıfını skorlama sonrasında bağla."""
    dis = pd.read_parquet(veri.CLINVAR_V3 / "external_predictions.parquet")
    alt = dis.loc[dis.evaluation_group == "reclassified_vus", ["hgvs_id", "VariationID"]]
    if len(alt) != 15 or not alt.hgvs_id.is_unique or alt.hgvs_id.isin(bolmeler.hgvs_id).any():
        raise ValueError("Yeniden sınıflandırılan VUS kimliklerini kontrol edin.")
    referans = alt.merge(ekim, on=["hgvs_id", "VariationID"], how="left", validate="one_to_one")
    if not referans.label.isin([0, 1]).all():
        raise ValueError("Ekim ana testinde 15 kaydın tümü bulunamadı.")
    # Ekim referans skoru yalnızca kayıtlı sigmoid dönüşümünü doğrulamak içindir.
    ids = referans[["hgvs_id", "VariationID", veri.REPO_KALIBRE]]
    df = ozellikler(temmuz, ids, model.manifest["features"], alt_kume=True)
    sonuc = df[KIMLIK].copy()
    sonuc[veri.HAM] = ham_skor(model, df)
    np.testing.assert_allclose(sonuc[veri.HAM], referans[veri.HAM], atol=1e-7, rtol=0, equal_nan=False)
    sonuc["label"] = referans["label"].to_numpy(dtype=int)
    return sonuc


def hazirla(k):
    paket = veri.CLINVAR_V3
    model = Predictor(paket)
    m = model.manifest
    surec = veri.CLINVAR / "data" / "processed"
    temmuz = surec / "2026-07-v3" / "dataset.parquet"
    ekim = surec / "2026-10-v3" / "dataset.parquet"
    kaynagi_dogrula(temmuz, m["provenance"]["dataset_sha256"])
    kaynagi_dogrula(ekim, m["vus_source"]["dataset_sha256"])
    for ad in ["vus_scores.parquet", "split_manifest.parquet", "test_predictions.parquet",
               "external_predictions.parquet"]:
        kaynagi_dogrula(paket / ad, m["optional_files"][ad])

    bolmeler = pd.read_parquet(paket / "split_manifest.parquet", columns=KIMLIK + ["split"])
    tum = pd.read_parquet(paket / "vus_scores.parquet",
                          columns=KIMLIK + [veri.REPO_KALIBRE, "af_available"])
    if len(tum) != m["vus_counts"]["n_scored"] or tum.af_available.isna().any():
        raise ValueError("VUS sayısı veya AF göstergesi eksik.")
    vus, dislanan = ortusenleri_ayir(tum, bolmeler)
    dislanan["cdtp_kal"] = dislanan.hgvs_id.isin(k["kal"].hgvs_id)
    if len(vus) != 296417 or vus.hgvs_id.isin(k["ekim"].hgvs_id).any():
        raise ValueError("Ekim VUS grubunun sayısı veya etiketli kümelerle ayrıklığı değişmiş.")
    yeni = yeniden_siniflananlar(model, temmuz, k["ekim"], bolmeler)
    df = ozellikler(ekim, vus, m["features"])
    vus[veri.HAM] = ham_skor(model, df)
    return vus, dislanan, yeni
