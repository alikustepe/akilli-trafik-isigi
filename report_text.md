# Rapor Metni

## Proje Başlığı

Derin Öğrenme Tabanlı Araç Yoğunluğu Tahmini ile Dinamik Trafik Işığı Kontrol Sistemi

## Problem Tanımı

Günümüzde birçok trafik ışığı sabit zaman aralıklarıyla çalışmaktadır. Bu durum, bazı yönlerde araç yoğunluğu fazla iken bazı yönlerde trafik az olmasına rağmen gereksiz beklemelere neden olmaktadır. Bu projede trafik görüntüleri kullanılarak araç yoğunluğunu tahmin eden ve bu tahmine göre trafik ışığı sürelerini dinamik olarak ayarlayan bir sistem geliştirilmiştir.

## Amaç

Bu projenin amacı, trafik görüntülerinden derin öğrenme yöntemiyle yoğunluk tahmini yapmak ve tahmin edilen yoğunluk sınıfına göre yeşil ışık süresini otomatik olarak belirlemektir.

## Kullanılan Yöntem

Projede CNN, GRU ve LSTM tabanlı derin öğrenme yapıları kullanılmıştır. CNN modeli trafik görüntülerinden görsel özellikleri çıkarır. GRU ve LSTM modelleri ise ardışık görüntülerde trafik yoğunluğunun zamansal değişimini öğrenmek için kullanılmıştır.

## Model Mimarisi

Modelin girişinde trafik görüntüleri yer alır. Görüntüler önce CNN katmanlarından geçirilerek özellik vektörlerine dönüştürülür. Ardından bu özellikler GRU veya LSTM katmanına verilerek zaman bağımlılığı öğrenilir. Son katmanda softmax aktivasyonu kullanılarak yoğunluk sınıfı tahmin edilir.

## Sınıflar

Model beş farklı trafik yoğunluğu sınıfı tahmin eder:

- Empty
- Low
- Medium
- High
- Traffic Jam

## Karar Mekanizması

Tahmin edilen yoğunluk sınıfına göre yeşil ışık süresi belirlenir:

- Empty: 10 saniye
- Low: 20 saniye
- Medium: 35 saniye
- High: 50 saniye
- Traffic Jam: 70 saniye

## Sonuç

Geliştirilen sistem, sabit süreli trafik ışığı sistemi yerine araç yoğunluğuna göre çalışan daha esnek bir yapı sunmaktadır. Yoğun yollara daha uzun, boş veya az yoğun yollara daha kısa yeşil ışık verilerek trafik akışının iyileştirilmesi hedeflenmiştir.
