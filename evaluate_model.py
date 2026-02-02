import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CLASSES = [
    'BASOPHIL',
    'EOSINOPHIL',
    'LYMPHOCYTE',
    'MONOCYTE',
    'NEUTROPHIL'
]

model = tf.keras.models.load_model("model/hematovision_wbc_model.h5")

test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(
    "dataset/test",
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)

print("\n📊 Classification Report:\n")
print(classification_report(test_data.classes, y_pred, target_names=CLASSES))

print("\n📉 Confusion Matrix:\n")
print(confusion_matrix(test_data.classes, y_pred))
