import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ---------------- PATHS ----------------
train_dir = "dataset/train"
test_dir = "dataset/test"

IMG_SIZE = 224
BATCH_SIZE = 8

# ---------------- DATA AUGMENTATION (CONTROLLED) ----------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

# ---------------- LOAD DATA ----------------
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

# ---------------- MODEL ----------------
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# 🔥 Freeze most layers
for layer in base_model.layers[:-50]:
    layer.trainable = False

# 🔥 Unfreeze last 50 layers
for layer in base_model.layers[-50:]:
    layer.trainable = True

# ---------------- CUSTOM HEAD ----------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# ---------------- COMPILE ----------------
model.compile(
    optimizer=Adam(learning_rate=0.00005),  # 🔥 lower LR
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ---------------- CLASS WEIGHT (IMPORTANT) ----------------
# 0 = normal, 1 = pneumonia
class_weight = {0: 1, 1: 2}

# ---------------- CALLBACK ----------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True
)

# ---------------- TRAIN ----------------
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=45,  # 🔥 more training
    callbacks=[early_stop],
    class_weight=class_weight
)

# ---------------- SAVE ----------------
model.save("model.h5")

print("✅ Improved model trained successfully")