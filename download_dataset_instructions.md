# Veri Seti İndirme

## Önerilen veri seti

Kaggle üzerinde "Traffic Density Singapore" veri setini kullan.

Bu veri setinde 5 sınıf vardır:

- Empty
- Low
- Medium
- High
- Traffic Jam

## Kaggle API ile indirme

Önce Kaggle API kurulumu:

```bash
pip install kaggle
```

Kaggle hesabından `kaggle.json` dosyasını indir:

```text
Account > API > Create New Token
```

Windows için:

```bash
mkdir %USERPROFILE%\.kaggle
copy kaggle.json %USERPROFILE%\.kaggle\
```

Veri setini indir:

```bash
kaggle datasets download -d rahat52/traffic-density-singapore
```

Zip dosyasını aç ve klasörü şu hale getir:

```text
dataset/
    Empty/
    Low/
    Medium/
    High/
    Traffic Jam/
```

## Alternatif veri seti

TRANCOS veri seti araç sayımı için kullanılabilir. Eğer TRANCOS kullanılırsa, araç sayısına göre sınıf etiketi üretilebilir:

- 0-10 araç: Low
- 11-25 araç: Medium
- 26+ araç: High
