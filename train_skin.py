import pandas as pd
import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

BASE_DIR = r"C:\Swati\githubprojects\Skin"
IMG_DIR = os.path.join(BASE_DIR, "images")
META_PATH = os.path.join(BASE_DIR, "HAM10000_metadata.csv")
df = pd.read_csv(META_PATH)
df["image_path"] = df["image_id"].apply(lambda x: os.path.join(IMG_DIR, f"{x}.jpg"))
df = df[df["image_path"].apply(os.path.exists)].reset_index(drop=True)
print(df.head())
print("Total rows:", len(df))
print("Missing image files:", df[~df["image_path"].apply(os.path.exists)].shape[0])


datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    horizontal_flip=True,
    zoom_range=0.1
)

train_gen = datagen.flow_from_dataframe(
    dataframe=df,
    x_col="image_path",
    y_col="dx",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training",
    shuffle=True,
)

val_gen = datagen.flow_from_dataframe(
    dataframe=df,
    x_col="image_path",
    y_col="dx",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)

num_classes = len(train_gen.class_indices)


base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5
)

models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)
model.save(os.path.join(models_dir, "skin_model.h5"))

with open(os.path.join(models_dir, "class_indices.json"), "w") as f:
    json.dump(train_gen.class_indices, f)

print("Model trained and saved.")
