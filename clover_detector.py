import cv2
import numpy as np
import math
import os
from datetime import datetime
import tflite_runtime.interpreter as tflite

# ==============================
# CONFIGURATION BLOCK
# ==============================
CONFIG = {
    # CAMERA SETTINGS
    "FRAME_RESOLUTION": (640, 480),
    "FPS_TARGET": 10,
    "FRAME_SKIP": 2,
    "CROP_ACTIVE_REGION": True,
    "CROP_PERCENT": 0.70,

    # GEOMETRY FILTER
    "MIN_AREA": 400,
    "MAX_AREA": 25000,
    "GEOMETRY_THRESHOLD": 0.70,

    # MACHINE LEARNING
    "USE_ML": True,
    "ML_MODEL_PATH": "clover_model.tflite",
    "ML_THRESHOLD": 0.80,
    "ML_INPUT_SIZE": (64, 64),

    # LOGGING
    "ENABLE_LOGGING": True,
    "SAVE_DETECTION_IMAGES": True,
    "DETECTION_IMAGE_FOLDER": "detections",
    "LOG_FILE": "detections_log.csv",

    # PERFORMANCE MODE: PERFORMANCE / BALANCED / ACCURACY
    "MODE": "BALANCED",
}
# ==============================

# ----------- MODE TUNING -----------
if CONFIG["MODE"] == "PERFORMANCE":
    CONFIG["FRAME_RESOLUTION"] = (480, 360)
    CONFIG["FRAME_SKIP"] = 3
    CONFIG["GEOMETRY_THRESHOLD"] = 0.60
    CONFIG["ML_THRESHOLD"] = 0.85

elif CONFIG["MODE"] == "ACCURACY":
    CONFIG["FRAME_RESOLUTION"] = (800, 600)
    CONFIG["FRAME_SKIP"] = 1
    CONFIG["GEOMETRY_THRESHOLD"] = 0.80
    CONFIG["ML_THRESHOLD"] = 0.90

# Prepare logging folder
if CONFIG["SAVE_DETECTION_IMAGES"]:
    os.makedirs(CONFIG["DETECTION_IMAGE_FOLDER"], exist_ok=True)

if CONFIG["ENABLE_LOGGING"]:
    if not os.path.exists(CONFIG["LOG_FILE"]):
        with open(CONFIG["LOG_FILE"], "w") as f:
            f.write("timestamp,confidence,x,y,w,h,image_path\n")

# ==============================
# GEOMETRY SCORE FUNCTION
# ==============================
def geometry_score(contour):
    if contour is None or len(contour) < 8:
        return 0.0

    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.01 * peri, True)

    if len(approx) < 6:
        return 0.0

    hull = cv2.convexHull(approx, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0.0

    try:
        defects = cv2.convexityDefects(approx, hull)
    except:
        return 0.0

    if defects is None:
        return 0.0

    depths = [d[0][3] for d in defects]
    if not depths:
        return 0.0

    depths = np.array(depths, dtype=np.float32)
    max_depth = np.max(depths)
    if max_depth <= 0:
        return 0.0

    normalized = depths / max_depth
    lobe_count = sum(d > 0.45 for d in normalized)

    M = cv2.moments(contour)
    if M["m00"] == 0:
        return 0.0
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    distances = [math.sqrt((p[0][0]-cx)**2 + (p[0][1]-cy)**2) for p in approx]
    if len(distances) < 6:
        return 0.0

    distances = np.array(distances)
    mean_r = np.mean(distances)
    std_r = np.std(distances)
    radial_variation = np.clip(std_r / mean_r, 0, 1.5)

    if lobe_count == 0:
        lobe_score = 0.0
    elif lobe_count >= 5:
        lobe_score = 0.6
    else:
        lobe_score = min(lobe_count / 4.0, 1.0)

    radial_score = np.clip(1.0 - abs(radial_variation - 0.35), 0.0, 1.0)
    final_score = (0.65 * lobe_score) + (0.35 * radial_score)
    return float(np.clip(final_score, 0.0, 1.0))

# ==============================
# LOAD TFLITE MODEL
# ==============================
if CONFIG["USE_ML"]:
    interpreter = tflite.Interpreter(model_path=CONFIG["ML_MODEL_PATH"])
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

def classify_with_tflite(image):
    img_resized = cv2.resize(image, CONFIG["ML_INPUT_SIZE"])
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)

    interpreter.set_tensor(input_details[0]['index'], img_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    return float(output[0][0])

# ==============================
# LOG DETECTION
# ==============================
def log_detection(confidence, bbox, frame):
    x, y, w, h = bbox
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    img_path = ""
    if CONFIG["SAVE_DETECTION_IMAGES"]:
        img_path = os.path.join(CONFIG["DETECTION_IMAGE_FOLDER"], f"det_{ts}.jpg")
        cv2.imwrite(img_path, frame)

    if CONFIG["ENABLE_LOGGING"]:
        with open(CONFIG["LOG_FILE"], "a") as f:
            f.write(f"{ts},{confidence:.3f},{x},{y},{w},{h},{img_path}\n")

# ==============================
# CROP FUNCTION
# ==============================
def crop_contour(frame, contour):
    x, y, w, h = cv2.boundingRect(contour)
    return frame[y:y+h, x:x+w], (x, y, w, h)

# ==============================
# MAIN LOOP
# ==============================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["FRAME_RESOLUTION"][0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["FRAME_RESOLUTION"][1])
cap.set(cv2.CAP_PROP_FPS, CONFIG["FPS_TARGET"])

frame_count = 0
print("Running Hybrid Clover Detector… press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera failed")
        break

    frame_count += 1
    if frame_count % CONFIG["FRAME_SKIP"] != 0:
        continue

    original = frame.copy()

    # Crop active region for speed
    if CONFIG["CROP_ACTIVE_REGION"]:
        h, w = frame.shape[:2]
        p = CONFIG["CROP_PERCENT"]
        y1 = int((1 - p)/2 * h)
        y2 = int((1 + p)/2 * h)
        x1 = int((1 - p)/2 * w)
        x2 = int((1 + p)/2 * w)
        frame = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        area = cv2.contourArea(c)
        if area < CONFIG["MIN_AREA"] or area > CONFIG["MAX_AREA"]:
            continue

        score_geo = geometry_score(c)

        if score_geo >= CONFIG["GEOMETRY_THRESHOLD"]:
            crop_img, bbox = crop_contour(original, c)

            score_ml = 1.0 # default for no ML
            if CONFIG["USE_ML"]:
                try:
                    score_ml = classify_with_tflite(crop_img)
                except:
                    score_ml = 0.0

            if score_ml >= CONFIG["ML_THRESHOLD"]:
                # log candidate
                log_detection(score_ml, bbox, original)
                x, y, w, h = bbox
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, f"G:{score_geo:.2f} M:{score_ml:.2f}", (x,y-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv2.imshow("Hybrid Clover Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
