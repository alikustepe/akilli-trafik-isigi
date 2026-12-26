import numpy as np
import tensorflow as tf
from config import IMAGE_SIZE
from traffic_light import calculate_green_time, get_density_comment

MODEL_CLASS_NAMES = ["Empty", "High", "Low", "Medium", "Traffic Jam"]


def predict_single_image(image_path, model_path="cnn_traffic_density_final.keras"):
    model = tf.keras.models.load_model(model_path)

    img = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    arr = tf.keras.utils.img_to_array(img)

    # DİKKAT:
    # Burada arr / 255.0 YAPMIYORUZ.
    # Çünkü modelin içinde zaten Rescaling(1./255) katmanı var.
    arr = np.expand_dims(arr, axis=0)

    prediction = model.predict(arr, verbose=0)[0]

    class_index = int(np.argmax(prediction))
    class_name = MODEL_CLASS_NAMES[class_index]
    confidence = float(prediction[class_index])

    green_time = calculate_green_time(class_name)
    comment = get_density_comment(class_name)

    probabilities = {
        MODEL_CLASS_NAMES[i]: float(prediction[i])
        for i in range(len(MODEL_CLASS_NAMES))
    }

    return {
        "class_name": class_name, #Tahmin edilen trafik yoğunluğu sınıfı
        "confidence": confidence, #Modelin bu tahmine güven skoru
        "green_time": green_time, #Önerilen yeşil ışık süresi
        "comment": comment, #Yoğunluk hakkında açıklama
        "probabilities": probabilities #Tüm sınıfların tahmin olasılıkları
    }


if __name__ == "__main__":
    result = predict_single_image("test.jpg")
    print(result)