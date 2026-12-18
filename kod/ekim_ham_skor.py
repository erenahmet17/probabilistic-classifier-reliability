"""Ekim için ham XGBoost olasılıklarını kayıtlı research-v3 modelinden üretir.

ÇDTP klasöründe ClinVar ortamıyla bir kez çalıştırılır.
    ../ClinVar/.venv/Scripts/python.exe kod/ekim_ham_skor.py
Kaynak pakete yazmaz. Modeli ve sigmoid dönüşümünü yeniden eğitmez.
"""

import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

import veri

sys.path.insert(0, str(veri.CLINVAR / "src"))
from clinvar_classifier.features import make_features
from clinvar_classifier.inference import Predictor
from clinvar_classifier.io import sha256


def ham_skor(model, df):
    """Aynı özelliklerden hem ham olasılığı hem kayıtlı sigmoid skoru doğrula."""
    x = make_features(df, model.manifest["feature_contract"])
    np.testing.assert_allclose(model.score_features(x), df[veri.REPO_KALIBRE],
                               rtol=0, atol=1e-7, equal_nan=False, err_msg="Sigmoid skor uyuşmuyor")
    # binary:logistic için Booster.predict doğrudan pozitif sınıf olasılığını verir.
    p = model.model.predict(xgb.DMatrix(x))
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Geçersiz XGBoost olasılığı.")
    return p


def main():
    model = Predictor(veri.CLINVAR_V3)
    veri_seti = veri.CLINVAR / "data" / "processed" / "2026-10-v3" / "dataset.parquet"
    kayit = json.loads((veri.CLINVAR_V3 / "external_metrics.json").read_text(encoding="utf-8"))
    if sha256(veri_seti) != kayit["later_dataset_sha256"]:
        raise ValueError("Ekim özellik dosyası kayıtlı dış değerlendirmeyle eşleşmiyor.")

    # Eğitim kodunun kaydettiği predict_proba çıktılarıyla doğrudan karşılaştır.
    test = veri.test_tahminleri()
    np.testing.assert_allclose(ham_skor(model, test), test[veri.HAM], rtol=0, atol=1e-7,
                               equal_nan=False, err_msg="İç testin ham skoru uyuşmuyor")

    ekim = veri.ekim_kaynagi()
    if len(ekim) != kayit["groups"]["new_labeled_variants"]["n"] or not ekim.hgvs_id.is_unique:
        raise ValueError("Ekim ana kümesinin boyutu veya kimlikleri geçersiz.")
    anahtar = ["hgvs_id", "VariationID", "label"]
    sutunlar = anahtar + ["consequence"] + model.manifest["features"]
    ozellik = pd.read_parquet(veri_seti, columns=sutunlar)
    df = ekim.merge(ozellik, on=anahtar, how="left", sort=False, validate="one_to_one")
    if not df["consequence"].eq("missense").fillna(False).all():
        raise ValueError("Ekim kaydı eksik veya model kapsamı dışında.")

    sonuc = df[anahtar + [veri.REPO_KALIBRE]].copy()
    sonuc[veri.HAM] = ham_skor(model, df)
    veri.EKIM_HAM.parent.mkdir(parents=True, exist_ok=True)
    sonuc.to_parquet(veri.EKIM_HAM, index=False)
    print(f"{len(test)} iç test ve {len(sonuc)} Ekim kaydı doğrulandı. Çıktı: {veri.EKIM_HAM}")


if __name__ == "__main__":
    main()
