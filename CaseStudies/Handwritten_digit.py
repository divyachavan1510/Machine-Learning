import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import fetch_openml
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D
from tensorflow.keras.utils import to_categorical

# Step 2: Load USPS Dataset
usps = fetch_openml('USPS', version=1)
X = np.array(usps.data)
y = np.array(usps.target.astype('int'))

# Step 3: Normalize and Split
X = X / 255.0
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Flatten for ML models
X_train_flat = X_train
X_test_flat = X_test

# Step 4: Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_flat, y_train)
y_pred_lr = lr_model.predict(X_test_flat)
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

# Step 5: Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_flat, y_train)
y_pred_rf = rf_model.predict(X_test_flat)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# Step 6: CNN Model
X_train_cnn = X_train.reshape(-1, 16, 16, 1)
X_test_cnn = X_test.reshape(-1, 16, 16, 1)

# 🔧 FIX: one label (10) exists → we need 11 classes (0–10)
num_classes = y.max() + 1
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

cnn_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(16,16,1)),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')
])

cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
cnn_model.fit(X_train_cnn, y_train_cat, validation_split=0.1, epochs=7, batch_size=64)

loss, acc = cnn_model.evaluate(X_test_cnn, y_test_cat)
print("CNN Test Accuracy:", acc)

# Step 7: Visualize Predictions
plt.figure(figsize=(8,4))
for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(X_test_cnn[i].reshape(16,16), cmap='gray')
    plt.title(f"Pred: {np.argmax(cnn_model.predict(X_test_cnn[i:i+1]))}")
    plt.axis('off')
plt.show()
