import tensorflow as tf

# Path to your trained Keras model
MODEL_PATH = r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model\resnet50_13_crop_classifier_29_Dec_v2_code.h5"
TFLITE_MODEL_PATH = r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model\resnet50_13_crop_classifier_29_Dec_v2_code.tflite"

# Load the model
model = tf.keras.models.load_model(MODEL_PATH)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# (Optional) Optimize for mobile
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Convert model
tflite_model = converter.convert()

# Save .tflite file
with open(TFLITE_MODEL_PATH, "wb") as f:
    f.write(tflite_model)

print(f"TFLite model saved at: {TFLITE_MODEL_PATH}")
