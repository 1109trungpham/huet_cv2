import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# Đường dẫn dữ liệu
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")
PRED_DIR = os.path.join(BASE_DIR, "prediction")

# Thông số cơ bản
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
NUM_CLASSES = 6

# 1️⃣ Tạo dataset từ thư mục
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

# Tăng tốc độ đọc dữ liệu
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# 2️⃣ Xây dựng mô hình CNN
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(150, 150, 3)),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

# 3️⃣ Compile mô hình
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 4️⃣ Huấn luyện mô hình
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

# 5️⃣ Vẽ biểu đồ Accuracy / Loss
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.legend(); plt.title("Accuracy")

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend(); plt.title("Loss")
plt.show()

# 6️⃣ Dự đoán trên tập Prediction
from tensorflow.keras.preprocessing import image
from glob import glob

prediction_files = glob(os.path.join(PRED_DIR, "*.jpg"))
print(f"Tổng số ảnh cần dự đoán: {len(prediction_files)}")

class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    preds = model.predict(img_array)
    label = class_names[np.argmax(preds)]
    return label

# Ví dụ: dự đoán 5 ảnh đầu
for file in prediction_files[:5]:
    print(file, "→", predict_image(file))

# Lưu
model.save("cnn_classifier.h5")

# Tải lại
# model = tf.keras.models.load_model("cnn_classifier.h5")