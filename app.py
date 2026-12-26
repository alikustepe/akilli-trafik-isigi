import streamlit as st
from PIL import Image
import tempfile

from predict_image import predict_single_image
from vehicle_counter import (
    count_vehicles,
    density_from_vehicle_count,
    green_time_from_vehicle_count,
    draw_vehicle_boxes
)


st.set_page_config(page_title="Akıllı Trafik Işığı Sistemi", layout="centered")

st.title("🚦 Derin Öğrenme Tabanlı Akıllı Trafik Işığı Sistemi")

st.write("""
Bu sistem trafik görüntüsünden yoğunluk tahmini yapar.
CNN modeli görüntünün genel yoğunluğunu tahmin eder.
YOLO modeli ise görüntüdeki araçları tespit ederek araç sayısını hesaplar.
Araç sayısına göre trafik ışığı yeşil süresi belirlenir.
""")

uploaded_file = st.file_uploader(
    "Trafik görüntüsü yükle",
    type=["jpg", "jpeg", "png"]
)

model_path = st.text_input(
    "CNN model dosyası",
    "cnn_traffic_density_final.keras"
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Yüklenen trafik görüntüsü", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.convert("RGB").save(tmp.name)
        temp_path = tmp.name

    if st.button("Yoğunluğu Tahmin Et"):
        try:
            # CNN ile yoğunluk tahmini
            result = predict_single_image(temp_path, model_path=model_path)

            # YOLO ile araç sayımı
            vehicle_count, detections = count_vehicles(temp_path)

            # Araç sayısına göre yoğunluk ve süre
            count_density = density_from_vehicle_count(vehicle_count)
            vehicle_green_time = green_time_from_vehicle_count(vehicle_count)

            # YOLO'nun saydığı araçlara kutucuk çiz
            boxed_image_path = draw_vehicle_boxes(temp_path, detections)

            # CNN sonucu
            st.subheader("CNN Yoğunluk Tahmini")
            st.write(f"**CNN yoğunluk tahmini:** {result['class_name']}")
            st.write(f"**Güven oranı:** %{result['confidence'] * 100:.2f}")
            st.write(f"**CNN'e göre yeşil ışık süresi:** {result['green_time']} saniye")

            # Sınıf olasılıkları
            st.subheader("CNN Sınıf Olasılıkları")

            probabilities = result.get("probabilities", {})

            if isinstance(probabilities, dict):
                for class_name, probability in probabilities.items():
                    probability = float(probability)
                    st.write(f"{class_name}: %{probability * 100:.2f}")
            else:
                st.warning("Sınıf olasılıkları sözlük formatında gelmedi.")

            # YOLO araç sayımı
            st.subheader("YOLO Araç Sayımı")
            st.write(f"**Tespit edilen araç sayısı:** {vehicle_count}")
            st.write(f"**Araç sayısına göre yoğunluk:** {count_density}")
            st.write(f"**Araç sayısına göre yeşil ışık süresi:** {vehicle_green_time} saniye")

            # Kutucuklu görsel
            st.subheader("Kutucuklu Araç Tespiti")
            st.image(
                boxed_image_path,
                caption="YOLO ile tespit edilen araçlar",
                use_container_width=True
            )

            # Final karar
            st.subheader("Final Trafik Işığı Kararı")
            st.write(f"**Uygulanacak yoğunluk seviyesi:** {count_density}")
            st.write(f"**Uygulanacak yeşil ışık süresi:** {vehicle_green_time} saniye")

            if vehicle_green_time <= 20:
                st.success("Trafik düşük seviyede. Kısa yeşil süre yeterlidir.")
            elif vehicle_green_time <= 35:
                st.info("Trafik orta seviyededir. Dengeli yeşil süre uygulanır.")
            elif vehicle_green_time <= 50:
                st.warning("Trafik yoğundur. Daha uzun yeşil süre uygulanır.")
            else:
                st.error("Trafik sıkışıklığı tespit edildi. Maksimum yeşil süre uygulanır.")

            # CNN - YOLO karşılaştırması
            st.subheader("CNN - YOLO Karşılaştırması")

            cnn_density = result["class_name"]

            st.write(f"**CNN yoğunluk tahmini:** {cnn_density}")
            st.write(f"**YOLO araç sayımına göre yoğunluk:** {count_density}")

            if cnn_density == count_density:
                st.success("CNN tahmini ile YOLO araç sayımı uyumludur.")
            else:
                st.warning(
                    "CNN tahmini ile YOLO araç sayımı farklı sonuç vermiştir. "
                    "Final karar araç sayısına göre verilmiştir."
                )

        except Exception as e:
            st.error(f"Hata oluştu: {e}")