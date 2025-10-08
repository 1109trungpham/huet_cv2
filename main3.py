# ======================================================
# 🌄 AlexNet - Landscape Classification (Train/Test/Predict)
# ======================================================

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import os

# ======================================================
# 1️⃣ Cấu hình dữ liệu
# ======================================================

train_dir = 'data/train'
test_dir = 'data/test'
predict_dir = 'data/prediction'

# Các lớp bạn đã mô tả:
# {'tòa nhà': 0, 'rừng': 1, 'sông băng': 2, 'núi': 3, 'biển': 4, 'đường phố': 5}

# ======================================================
# 2️⃣ Chuẩn bị ImageDataGenerator
# ======================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)
predict_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(227, 227),
    batch_size=32,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(227, 227),
    batch_size=32,
    class_mode='categorical'
)

predict_generator = predict_datagen.flow_from_directory(
    predict_dir,
    target_size=(227, 227),
    batch_size=32,
    class_mode=None,   # ❗ không có nhãn
    shuffle=False
)

num_classes = len(train_generator.class_indices)
print(f"Số lớp: {num_classes}")
print("Các lớp:", train_generator.class_indices)

# ======================================================
# 3️⃣ Xây dựng mô hình AlexNet
# ======================================================
model = Sequential([
    Conv2D(96, (11,11), strides=4, activation='relu', input_shape=(227, 227, 3)),
    BatchNormalization(),
    MaxPooling2D((3,3), strides=2),

    Conv2D(256, (5,5), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D((3,3), strides=2),

    Conv2D(384, (3,3), padding='same', activation='relu'),
    Conv2D(384, (3,3), padding='same', activation='relu'),
    Conv2D(256, (3,3), padding='same', activation='relu'),
    MaxPooling2D((3,3), strides=2),

    Flatten(),
    Dense(4096, activation='relu'),
    Dropout(0.5),
    Dense(4096, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.summary()

# ======================================================
# 4️⃣ Compile mô hình
# ======================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ======================================================
# 5️⃣ Huấn luyện mô hình
# ======================================================
history = model.fit(
    train_generator,
    epochs=20,
    validation_data=test_generator
)

# ======================================================
# 6️⃣ Đánh giá mô hình
# ======================================================
test_loss, test_acc = model.evaluate(test_generator)
print(f"\n🎯 Test Accuracy: {test_acc:.4f}")
print(f"📉 Test Loss: {test_loss:.4f}")

# ======================================================
# 7️⃣ Vẽ biểu đồ Accuracy và Loss
# ======================================================
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Test')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Test')
plt.title('Loss')
plt.legend()

plt.show()

# ======================================================
# 8️⃣ Dự đoán trên tập Predict
# ======================================================
predictions = model.predict(predict_generator)
predicted_classes = np.argmax(predictions, axis=1)

# Lấy tên lớp
class_labels = list(train_generator.class_indices.keys())

# Gán nhãn dự đoán cho từng file
filenames = predict_generator.filenames
results = [(filename, class_labels[pred]) for filename, pred in zip(filenames, predicted_classes)]

# Lưu ra file CSV
import pandas as pd
df = pd.DataFrame(results, columns=['filename', 'predicted_label'])
df.to_csv("predicted_results.csv", index=False)

print("✅ Đã lưu file predicted_results.csv")
