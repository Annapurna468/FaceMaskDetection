import os
import numpy as np
import cv2
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

data = []
labels = []

dataset_path = "dataset"
categories = ["with_mask", "without_mask"]

for category in categories:
    path = os.path.join(dataset_path, category)
    label = categories.index(category)

    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        image = cv2.imread(img_path)

        # Skip unreadable images
        if image is None:
            continue

        image = cv2.resize(image, (100, 100))
        data.append(image)
        labels.append(label)

# Convert to numpy arrays
data = np.array(data, dtype="float32") / 255.0
labels = to_categorical(labels)

print("Total images loaded:", len(data))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Save model
model.save("models/mask_detector.keras")

print("Model trained and saved successfully!")