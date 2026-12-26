from config import GREEN_TIME_RULES

def calculate_green_time(predicted_class: str) -> int:
    """
    Tahmin edilen trafik yoğunluğu sınıfına göre yeşil ışık süresini döndürür.
    """
    return GREEN_TIME_RULES.get(predicted_class, 30)


def get_density_comment(predicted_class: str) -> str:
    """
    Tahmin sonucunu açıklayan kısa yorum üretir.
    """
    comments = {
        "Empty": "Yolda neredeyse araç yok. Kısa yeşil süre yeterlidir.",
        "Low": "Trafik yoğunluğu düşüktür. Normalden kısa yeşil süre verilir.",
        "Medium": "Trafik orta seviyededir. Dengeli yeşil süre uygulanır.",
        "High": "Trafik yoğundur. Daha uzun yeşil süre gerekir.",
        "Traffic Jam": "Trafik sıkışıklığı vardır. Maksimum yeşil süre uygulanır."
    }
    return comments.get(predicted_class, "Yoğunluk bilinmiyor.")
