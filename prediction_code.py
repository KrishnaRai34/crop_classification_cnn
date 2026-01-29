import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    
# ==============================
# CONFIG
# ==============================
MODEL_PATH = r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model\resnet50_13_crop_classifier_weight_balance_23_dec.h5"
IMG_SIZE = (224, 224)

# ==============================
# Load model & class labels
# ==============================
model = load_model(MODEL_PATH)

# Load class indices mapping (from training generator)
# During training, class indices are stored in train_gen.class_indices
# Save them to a JSON after training if not already saved
import json
with open(r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model\class_indices.json", "r") as f:
    class_indices = json.load(f)
 
# Reverse mapping: idx → class_name
idx_to_class = {v: k for k, v in class_indices.items()}

# ==============================
# Prediction for a single image
# ==============================
def predict_image(img_path, threshold=0.10):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = model.predict(x, verbose=0)[0]

    confidence = float(np.max(preds))
    pred_class = int(np.argmax(preds))

    if confidence < threshold:
        return {"class": "00_unknown", "confidence": confidence}

    return {
        "class": idx_to_class[pred_class],
        "confidence": confidence
    }


# ==============================
# Prediction for all images in a folder
# ==============================
def predict_folder(folder_path, threshold=0.10):
    results = []
    for fname in os.listdir(folder_path):
        if fname.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(folder_path, fname)
            pred = predict_image(img_path, threshold)
            results.append({"file": fname, **pred})
    return results

# ==============================
# Example usage
# ==============================
if __name__ == "__main__":
    test_image = r"D:\crop_claasification_cnn\Survey_image\crop_wise_survey_img\10_mustard\285641_conf_0.88.jpg"
    print("Single Image Prediction:", predict_image(test_image))

#     test_folder = r"D:\crop_claasification_cnn\Survey_image\crop_wise_survey_img\10_mustard\282500_conf_0.80.jpg"
#     print("Batch Folder Prediction:", predict_folder(test_folder))

# from collections import Counter
# class_counts = Counter([pred["class"] for pred in predict_folder(test_folder)])

# print("Predicted crop counts:")
# for crop, count in class_counts.items():
#     print(f"{crop}: {count}")
# 0.8790121674537659
#