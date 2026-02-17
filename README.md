# final-project
# =============================
# Final Project Notebook
# =============================

# Task 1: Print TensorFlow version
import tensorflow as tf
print("TensorFlow Version:", tf.__version__)

# -----------------------------
# Task 2: Create test_generator
from tensorflow.keras.preprocessing.image import ImageDataGenerator

test_data_dir = "path_to_test_data"  # Replace with your test dataset path

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# -----------------------------
# Task 3: Create train_generator and print its length
train_data_dir = "path_to_train_data"  # Replace with your train dataset path
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

print("Length of train_generator:", len(train_generator))

# -----------------------------
# Task 4: Create model and print summary
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))
x = Flatten()(base_model.output)
x = Dense(256, activation='relu')(x)
output = Dense(train_generator.num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)

model.summary()

# -----------------------------
# Task 5: Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Task 6: Train Extract Features Model and plot accuracy
import matplotlib.pyplot as plt

extract_feat_model_history = model.fit(
    train_generator,
    epochs=5,
    validation_data=test_generator
)

plt.plot(extract_feat_model_history.history['accuracy'], label='train accuracy')
plt.plot(extract_feat_model_history.history['val_accuracy'], label='val accuracy')
plt.title('Extract Features Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# -----------------------------
# Task 7 & 8: Fine-tune model, plot loss and accuracy curves
for layer in base_model.layers:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

fine_tune_history = model.fit(
    train_generator,
    epochs=5,
    validation_data=test_generator
)

# Plot Loss
plt.plot(fine_tune_history.history['loss'], label='train loss')
plt.plot(fine_tune_history.history['val_loss'], label='val loss')
plt.title('Fine-Tuned Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Plot Accuracy
plt.plot(fine_tune_history.history['accuracy'], label='train accuracy')
plt.plot(fine_tune_history.history['val_accuracy'], label='val accuracy')
plt.title('Fine-Tuned Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# -----------------------------
# Task 9: Plot a test image using Extract Features Model
import numpy as np

index_to_plot = 1
img, label = test_generator[index_to_plot]

plt.imshow(img[0])
plt.title(f"Extract Features Prediction: {np.argmax(model.predict(img[0][np.newaxis]))}")
plt.axis('off')
plt.show()

# -----------------------------
# Task 10: Plot a test image using Fine-Tuned Model
plt.imshow(img[0])
plt.title(f"Fine-Tuned Prediction: {np.argmax(model.predict(img[0][np.newaxis]))}")
plt.axis('off')
plt.show()
