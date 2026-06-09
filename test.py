from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

model = load_model("brain_tumor_model.h5")
classes = ["glioma", "meningioma", "notumor", "pituitary"]

img_path = "Testing/glioma/Te-gl_0017.jpg"

img = image.load_img(img_path, target_size=(224,224))
img = image.img_to_array(img) / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)
print("Prediction:", classes[np.argmax(prediction)])