import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
from tensorflow import keras

# Load the Teachable Machine model
model = keras.models.load_model('model.h5')

# Define a function to predict the gesture
def predict_gesture(image):
    img = tf.image.resize(image, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)
    return prediction

# Create a Streamlit app
st.title('Gesture to Power Mapper')

# Add a file uploader or camera capture
uploaded_file = st.file_uploader('Choose a file', type=['jpg', 'png', 'jpeg'])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    prediction = predict_gesture(np.array(image))
    st.write('Prediction:', prediction)
    power = np.argmax(prediction)
    st.write('Mapped Power:', power)

    # Map the predicted gesture to a game power
    if power == 0:
        st.write('Power: Fireball')
    elif power == 1:
        st.write('Power: Lightning Bolt')
    elif power == 2:
        st.write('Power: Healing Spell')
    else:
        st.write('Unknown Power')
