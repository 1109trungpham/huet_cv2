import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt
from glob import glob

# ==== Cấu hình cơ bản ====
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")
PRED_DIR = os.path.join(BASE_DIR, "prediction")

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
NUM_CLASSES = 6

# ==== 1️⃣ Load dữ liệu ====
train_ds = image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# Tăng tốc đọc dữ liệu
train_ds = train_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

# ==== 2️⃣ Data Augmentation ====
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# ==== 3️⃣ Mô hình Transfer Learning ====
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False  # freeze toàn bộ trọng số pre-trained

# ==== 4️⃣ Xây mô hình ====
inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
model = models.Model(inputs, outputs)

# ==== 5️⃣ Compile ====
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==== 6️⃣ Train ====
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# ==== 7️⃣ Biểu đồ học ====
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend(); plt.title("Accuracy")

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend(); plt.title("Loss")
plt.show()

# ==== 8️⃣ Fine-tuning (tuỳ chọn) ====
# Sau khi mô hình ổn định, bạn có thể mở khóa vài tầng cuối để fine-tune

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False  # chỉ mở khóa 40 tầng cuối cùng

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

# ==== 9️⃣ Dự đoán ====
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

def predict_image(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    preds = model.predict(img_array)
    label = class_names[np.argmax(preds)]
    return label

prediction_files = glob(os.path.join(PRED_DIR, "*.jpg"))
print(f"Tổng ảnh cần dự đoán: {len(prediction_files)}")

for file in prediction_files[:5]:
    print(file, "→", predict_image(file))

# ==== 🔟 Lưu mô hình ====
model.save("mobilenetv2_classifier.h5")
