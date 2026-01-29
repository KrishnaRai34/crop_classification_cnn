import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import json

# ==============================
# Load TFLite model
# ==============================
interpreter = tf.lite.Interpreter(model_path=r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model\resnet50_13_crop_classifier_29_Dec_v2_code.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ==============================
# Load class indices (mapping)
# ==============================
with open(r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model\class_indices.json", "r") as f:
    class_indices = json.load(f)

# Reverse mapping: idx → class_name
idx_to_class = {v: k for k, v in class_indices.items()}

# ==============================
# Load and preprocess test image
# ==============================
img_path = r"D:\crop_claasification_cnn\Survey_image\crop_wise_survey_img\10_mustard\285641_conf_0.88.jpg"
img = image.load_img(img_path, target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

# ==============================
# Run inference
# ==============================
interpreter.set_tensor(input_details[0]['index'], x.astype(np.float32))
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index'])
print(output_data)

# ==============================
# Decode prediction
# ==============================
pred_class = int(np.argmax(output_data, axis=1)[0])
confidence = float(np.max(output_data))
class_name = idx_to_class[pred_class]

print(f"✅ Predicted Crop: {class_name} (Confidence: {confidence:})")
#9888721108436584