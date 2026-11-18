import os
import json
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# 1. Konfigurasi
DATA_DIR = 'MLD'
IMG_SIZE = (224, 224)
BATCH_SIZE = 16 
EPOCHS = 50

# 2. Preprocessing & Data Generators (Perbaikan Data Leakage)
# Datagen untuk training (dengan augmentasi)
train_datagen = ImageDataGenerator(
    rescale=1./255.,
    rotation_range=5,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    validation_split=0.3
)

# Datagen murni untuk validasi (HANYA rescale, TANPA augmentasi)
val_datagen = ImageDataGenerator(
    rescale=1./255.,
    validation_split=0.3
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

num_class = train_generator.num_classes
print(f"\nTotal Kelas: {num_class}")

# 3. Ekspor Mapping Kelas ke JSON
class_indices = train_generator.class_indices
# Balikkan dictionary dari {"codename": 0} menjadi {"0": "codename"}
class_mapping = {str(v): k for k, v in class_indices.items()}

with open('class_names.json', 'w') as f:
    json.dump(class_mapping, f, indent=4)
print("File 'class_names.json' berhasil dibuat!")

# 4. Arsitektur Model InceptionV3
pre_trained_model = InceptionV3(input_shape=(224, 224, 3), include_top=False, weights='imagenet')

# Bekukan base layer
for layer in pre_trained_model.layers:
    layer.trainable = False

# Potong di layer 'mixed7' sesuai eksperimen notebook
last_layer = pre_trained_model.get_layer('mixed7')
last_output = last_layer.output

# Head Model
x = layers.Flatten()(last_output)
x = layers.Dense(1024, activation='relu')(x)
x = layers.Dropout(0.2)(x)
output = layers.Dense(num_class, activation='softmax')(x)

model = Model(pre_trained_model.input, output)

model.compile(
    optimizer=RMSprop(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Callbacks & Training
# Simpan model TERBAIK saja, dan hilangkan optimizer state untuk memperkecil ukuran file
checkpoint = ModelCheckpoint(
    'best_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# Hentikan training jika tidak ada perbaikan dalam 10 epoch untuk menghemat waktu komputasi
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True
)

print("\nMemulai Proses Training...")
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

print("\nTraining selesai! Model terbaik disimpan sebagai 'best_model.keras'")