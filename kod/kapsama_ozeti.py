"""ClinVar ve LendingClub için bölme başına kapsama ve dağılım özeti."""

import pandas as pd


def kapsama_ozeti(kayit, alfa):
    """Her tohuma eşit ağırlık verir. Hedefe tam eşit kapsama başarı sayılır.

    Standart sapma bölmeler arasındaki örneklem standart sapmasıdır (ddof=1).
    Yüzdelikler doğrusal enterpolasyonla hesaplanır. Yuvarlama yalnızca sunumda yapılır.
    """
    detay = pd.DataFrame(kayit)
    gruplar = ["yöntem", "alt grup"]
    if "model" in detay:
        gruplar.insert(0, "model")
    if detay.duplicated(gruplar + ["tohum"]).any():
        raise ValueError("Aynı grup ve tohum birden fazla kez kaydedilmiş.")
    if not ((detay["n"] > 0) & detay["kapsanan"].between(0, detay["n"])).all():
        raise ValueError("Geçersiz grup büyüklüğü veya kapsanan örnek sayısı.")

    detay["kapsama"] = detay["kapsanan"] / detay["n"]
    detay["hedef"] = 1 - alfa
    detay["hedefe_ulasti"] = detay["kapsama"] >= detay["hedef"]
    ozet = detay.groupby(gruplar, sort=False).agg(
        ortalama=("kapsama", "mean"),
        alt_5=("kapsama", lambda v: v.quantile(0.05)),
        ust_95=("kapsama", lambda v: v.quantile(0.95)),
        minimum=("kapsama", "min"),
        maksimum=("kapsama", "max"),
        standart_sapma=("kapsama", "std"),
        bolme_sayisi=("tohum", "size"),
        hedef=("hedef", "first"),
        hedefe_ulasan=("hedefe_ulasti", "sum"),
    ).reset_index()
    ozet["hedef_alti"] = ozet["bolme_sayisi"] - ozet["hedefe_ulasan"]
    return detay, ozet
