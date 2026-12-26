# Derin Öğrenme Tabanlı Araç Yoğunluğu Tahmini ile Dinamik Trafik Işığı Kontrol Sistemi

Bu proje, trafik görüntülerinden araç yoğunluğunu derin öğrenme ile tahmin eder ve tahmin edilen yoğunluğa göre trafik ışığı yeşil süresini belirler.

## Kullanılan yapay zekâ yapıları

- CNN: Trafik görüntülerinden görsel özellik çıkarır.
- GRU: Ardışık görüntülerde yoğunluğun zamansal değişimini öğrenir.
- LSTM: GRU ile karşılaştırma modeli olarak kullanılır.

## Önerilen veri seti

Ana veri seti:
- Kaggle: Traffic Density Singapore
- Sınıflar: Empty, Low, Medium, High, Traffic Jam

Klasör yapısı şu şekilde olmalıdır:

```text
dataset/
    Empty/
    Low/
    Medium/
    High/
    Traffic Jam/
```

Alternatif veri seti:
- TRANCOS: Araç sayımı için kullanılabilir. Araç sayısına göre düşük/orta/yüksek yoğunluk etiketi üretilebilir.

## Kurulum

```bash
pip install -r requirements.txt
```

## Eğitim

Önce CNN modelini eğit:

```bash
python train_cnn.py
```

Sonra CNN + GRU modelini eğit:

```bash
python train_sequence_model.py --model gru
```

CNN + LSTM karşılaştırması için:

```bash
python train_sequence_model.py --model lstm
```

## Arayüzü çalıştırma

```bash
streamlit run app.py
```

## Proje çıktısı

Model şu sınıflardan birini tahmin eder:

- Empty
- Low
- Medium
- High
- Traffic Jam

Buna göre yeşil ışık süresi atanır:

- Empty: 10 saniye
- Low: 20 saniye
- Medium: 35 saniye
- High: 50 saniye
- Traffic Jam: 70 saniye
