import tensorflow as tf

model = tf.keras.models.load_model("edge_defect_cnn_tf")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Light optimization (no calibration needed)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open("wafer_cnn.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ TFLite model created (float / hybrid quant)")
