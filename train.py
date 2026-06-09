import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2 #Basically a ready to use CNN model to acknowledge shape and borders
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224) #size of the img mobilenet expects 224x224 
BATCH_SIZE = 32 
NUM_CLASSES = 4

train_gen = ImageDataGenerator(rescale=1./255)
test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    "Training",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical" # save labels as one-hot vectors
)

test_data = test_gen.flow_from_directory(
    "Testing",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

base_model = MobileNetV2(
    weights="imagenet", # using mobilenet's biases, weigths, filters. To acknowledge image's shape etc. 
    include_top=False,
    input_shape=(224,224,3) # 224x224, R G B --- even tho its only white and black have to use 3 channels because of mobilenet's usage
)

base_model.trainable = False # freeze base model weights to prevent overfitting

x = base_model.output # take the raw feature map from the CNN
x = GlobalAveragePooling2D()(x) # 49x1280 --> 1x1280
x = Dense(128, activation="relu")(x)
output = Dense(NUM_CLASSES, activation="softmax")(x) # outputs a probability per class; softmax picks the highest as the prediction
# softmax forces all class probabilities to sum to 1, so each value represents the likelihood of that class
model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
model.fit(train_data, epochs=5, validation_data=test_data)

model.save("brain_tumor_model.h5")