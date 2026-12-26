from ultralytics import YOLO
import cv2

# COCO veri setindeki araç sınıf numaraları:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASS_IDS = [2, 3, 5, 7]

CLASS_NAME_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


def count_vehicles(image_path, model_name="yolov8s.pt", conf_threshold=0.30, min_box_area=500):
    """
    YOLO modeli ile görüntüdeki araçları tespit eder ve sayar.
    Sadece car, motorcycle, bus ve truck sınıfları sayılır.
    """

    model = YOLO(model_name)

    results = model(
        image_path,
        conf=conf_threshold,
        iou=0.45,
        verbose=False
    )

    vehicle_count = 0
    detections = []

    for result in results:
        boxes = result.boxes

        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id not in VEHICLE_CLASS_IDS:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            width = x2 - x1
            height = y2 - y1
            box_area = width * height

            # Çok küçük tespitleri ele ama uzaktaki araçları tamamen silme
            if box_area < min_box_area:
                continue

            vehicle_count += 1

            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAME_MAP.get(class_id, "vehicle"),
                "confidence": confidence,
                "box": [x1, y1, x2, y2],
                "area": box_area
            })

    return vehicle_count, detections


def draw_vehicle_boxes(image_path, detections, output_path="detected_vehicles.jpg"):
    """
    YOLO'nun saydığı araçların etrafına kutucuk çizer.
    Kutulu resmi output_path konumuna kaydeder.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Görüntü okunamadı. image_path hatalı olabilir.")

    for index, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = map(int, det["box"])
        class_name = det["class_name"]
        confidence = det["confidence"]

        # Yeşil kutu çiz
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Etiket metni
        label = f"{index}. {class_name} {confidence:.2f}"

        # Etiket arka planı için yazı boyutu
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        text_size, _ = cv2.getTextSize(label, font, font_scale, thickness)
        text_width, text_height = text_size

        text_x = x1
        text_y = max(y1 - 10, text_height + 10)

        # Etiket arka plan kutusu
        cv2.rectangle(
            image,
            (text_x, text_y - text_height - 6),
            (text_x + text_width + 6, text_y + 4),
            (0, 255, 0),
            -1
        )

        # Etiket yazısı
        cv2.putText(
            image,
            label,
            (text_x + 3, text_y),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

    cv2.imwrite(output_path, image)

    return output_path


def density_from_vehicle_count(vehicle_count):
    """
    Araç sayısına göre yoğunluk sınıfı döndürür.
    """

    if vehicle_count == 0:
        return "Empty"
    elif vehicle_count <= 8:
        return "Low"
    elif vehicle_count <= 18:
        return "Medium"
    elif vehicle_count <= 35:
        return "High"
    else:
        return "Traffic Jam"


def green_time_from_vehicle_count(vehicle_count):
    """
    Araç sayısına göre yeşil ışık süresi döndürür.
    """

    if vehicle_count == 0:
        return 10
    elif vehicle_count <= 8:
        return 20
    elif vehicle_count <= 18:
        return 35
    elif vehicle_count <= 35:
        return 50
    else:
        return 70