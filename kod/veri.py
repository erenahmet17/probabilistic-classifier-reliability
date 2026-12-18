"""ClinVar research-v3 tahminlerini yükler ve çalışmanın kümelerini oluşturur.

Kümelerin rolü (karışmamalı):
    kal      variant_test'in yarısı. Platt/izotonik fit ve uyumlu tahmin eşiği q̂ BURADA belirlenir.
    test     variant_test'in diğer yarısı. Yalnızca ölçüm.
    gen_test Eğitimde hiç görülmemiş genler. İkinci test kümesi, yalnızca ölçüm.
    ekim     Sürümler arası zamansal doğrulama. Ekim 2026'da çalışma ölçütlerini sağlayan
             ve Temmuz 2026'nın etiketli analiz kümesinde bulunmayan 4.541 missense varyant.
             ClinVar'ın sigmoid skoru ve ham XGBoost olasılığı ayrı sütunlarda tutulur.

Model bu satırların hiçbirini eğitimde görmedi; variant_test'i bölmek bu yüzden geçerlidir.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
CLINVAR = Path(os.environ.get("CLINVAR_REPO_DIR", KOK.parent / "ClinVar"))
CLINVAR_V3 = CLINVAR / "artifacts" / "research-v3"
EKIM_HAM = KOK / "veri" / "clinvar" / "ekim_ham_skor.parquet"
TOHUM = 42

# Skor sütunları:
#   raw_model_score  XGBoost'un ham olasılık çıktısı (kalibre EDİLMEMİŞ). Çalışmanın "temel model"i.
#   model_score      ClinVar reposunun ayrı 8.417 satırda yaptığı sigmoid kalibrasyonu sonrası skor.
HAM = "raw_model_score"
REPO_KALIBRE = "model_score"


def test_tahminleri() -> pd.DataFrame:
    return pd.read_parquet(CLINVAR_V3 / "test_predictions.parquet")


def ekim_kaynagi() -> pd.DataFrame:
    """Temmuz ve Ekim sürümleri arasında etiketli kümeye katılan varyantları döndürür.

    ClinVar kodu iki sürümü hgvs_id üzerinden karşılaştırır. Temmuz ham dosyasında
    bulunan bir varyant da Ekim'de ölçütleri sağlayabilir. LastEvaluated seçimde
    kullanılmaz. Yeniden sınıflandırılan 15 VUS ana grubun içinde de yer aldığından
    yalnızca ana grubu okuruz.
    """
    df = pd.read_parquet(CLINVAR_V3 / "external_predictions.parquet")
    return df[df["evaluation_group"] == "new_labeled_variants"].reset_index(drop=True)


def zamansal_tahminler() -> pd.DataFrame:
    """Ekim skorlarını kaynak sırasını koruyarak birleştirir. ACI'da eşit tarihler bu sırayı kullanır."""
    if not EKIM_HAM.is_file():
        raise FileNotFoundError("Ekim ham skorları için önce kod/ekim_ham_skor.py çalıştırılmalı.")
    kaynak = ekim_kaynagi()
    ham = pd.read_parquet(EKIM_HAM)
    # Kimliklerin yanı sıra etiket ve referans skor da aynı sürüme ait olmalı.
    df = kaynak.merge(ham, on=["hgvs_id", "VariationID", "label", REPO_KALIBRE],
                      how="left", sort=False, validate="one_to_one")
    if (len(ham) != len(kaynak) or not df["hgvs_id"].is_unique
            or not df[HAM].between(0, 1).fillna(False).all()):
        raise ValueError("Ekim ham skorları eksik, geçersiz veya ClinVar kaynağıyla uyumsuz.")
    return df


def kumeler(tohum: int = TOHUM) -> dict[str, pd.DataFrame]:
    """kal / test / gen_test / ekim kümelerini döndürür. Aynı tohum her zaman aynı bölmeyi verir."""
    df = test_tahminleri()
    vt = df[df["split"] == "variant_test"].reset_index(drop=True)
    sira = np.random.default_rng(tohum).permutation(len(vt))
    yari = len(vt) // 2
    return {
        "kal": vt.iloc[sira[:yari]].reset_index(drop=True),
        "test": vt.iloc[sira[yari:]].reset_index(drop=True),
        "gen_test": df[df["split"] == "gene_test"].reset_index(drop=True),
        "ekim": zamansal_tahminler(),
    }


def diziler(df: pd.DataFrame, skor: str = HAM) -> tuple[np.ndarray, np.ndarray]:
    """(olasılık dizisi p, etiket dizisi y) döndürür. Metrik fonksiyonları yalnızca bunları alır."""
    return df[skor].to_numpy(dtype=float), df["label"].to_numpy(dtype=int)


if __name__ == "__main__":
    for ad, k in kumeler().items():
        y = k["label"].to_numpy()
        print(f"{ad:9s} n={len(k):6,d}  patojenik={int(y.sum()):5,d}  benign={int((1 - y).sum()):5,d}")
