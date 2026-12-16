# Pneumonia Detection from Chest X-Rays: Streamlit app
#
# Run this app on your own computer (not in Google Colab):
#     streamlit run app.py
#
# The folder must contain the files from pneumonia_app_files.zip
# (created at the end of the training notebook):
#     models/final_model.keras
#     models/app_config.json
#     sample_images/*.png

import json
import time
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageFilter

st.set_page_config(page_title='Pneumonia X-Ray Demo', page_icon='🫁', layout='wide')

APP_FOLDER = Path(__file__).parent
config = json.loads((APP_FOLDER / 'models' / 'app_config.json').read_text())
IMAGE_SIZE = config['image_size']


# ---------------------------------------------------------------- model and image functions

@st.cache_resource
def load_model():
    """Load the trained model once and keep it in memory."""
    return keras.models.load_model(APP_FOLDER / config['model_file'], compile=False)


def prepare_image(image):
    """Resize the X-ray in exactly the same way as in the training notebook."""
    resized = tf.image.resize(np.array(image.convert('RGB')), [IMAGE_SIZE, IMAGE_SIZE])
    return tf.cast(tf.cast(resized, tf.uint8), tf.float32)


def predict_with_saliency(model, image_tensor):
    """Return the probability of Pneumonia and a saliency map.

    The saliency map shows how much each pixel changes the prediction.
    """
    batch = image_tensor[tf.newaxis]
    with tf.GradientTape() as tape:
        tape.watch(batch)
        probability = model(batch, training=False)[0, 0]
    gradients = tf.cast(tape.gradient(probability, batch)[0], tf.float32)
    saliency = tf.reduce_max(tf.abs(gradients), axis=-1).numpy()
    return float(probability), saliency


def make_overlay(image_tensor, saliency):
    """Colour the saliency map and lay it over the X-ray."""
    scaled = (255 * saliency / (saliency.max() + 1e-8)).astype('uint8')
    smooth = np.array(Image.fromarray(scaled).filter(ImageFilter.GaussianBlur(4))) / 255
    colours = plt.cm.jet(smooth / (smooth.max() + 1e-8))[..., :3]
    return np.clip(0.6 * image_tensor.numpy() / 255 + 0.4 * colours, 0, 1)


# ---------------------------------------------------------------- page header and sidebar

st.title('🫁 Pneumonia Detection from Chest X-Rays')
st.error('**Educational research prototype – not a medical device and not a diagnosis.** '
         'Always consult a qualified clinician.')

with st.sidebar:
    st.header('About the model')
    st.write(f"**Model:** {config['model_name']}")
    st.write(f"**Decision threshold:** {config['threshold']:.3f}")

    st.subheader('Internal test set (Mendeley)')
    st.write(f"Sensitivity: {config['internal_test']['sensitivity']:.3f}")
    st.write(f"Specificity: {config['internal_test']['specificity']:.3f}")
    st.write(f"ROC-AUC: {config['internal_test']['roc_auc']:.3f}")

    st.subheader('External test set (POLCOVID)')
    st.write(f"Sensitivity: {config['external_test']['sensitivity']:.3f}")
    st.write(f"Specificity: {config['external_test']['specificity']:.3f}")
    st.write(f"ROC-AUC: {config['external_test']['roc_auc']:.3f}")

    with st.expander('Limitations', expanded=True):
        st.write('- Trained mainly on X-rays of children aged 1–5 from one hospital.\n'
                 '- Performance is lower on adult X-rays from other hospitals.\n'
                 '- Cannot tell bacterial from viral pneumonia, or detect COVID-19.\n'
                 '- Uploaded images are processed in memory and never stored.')


# ---------------------------------------------------------------- choose an image

sample_paths = sorted((APP_FOLDER / 'sample_images').glob('*.png'))

image_sources = {
    'Use a sample image': lambda: st.selectbox(
        'Sample image', sample_paths, format_func=lambda path: path.stem.replace('_', ' ').title()),
    # st.stop() pauses the app here until a file has been uploaded
    'Upload my own X-ray': lambda: st.file_uploader(
        'Upload a chest X-ray (JPEG or PNG, up to 10 MB)', type=['jpg', 'jpeg', 'png']) or st.stop(),
}

source = st.radio('Choose an X-ray', list(image_sources), horizontal=True)
image_file = image_sources[source]()

try:
    image = Image.open(image_file)
    image.load()
except Exception:
    st.error('This file could not be opened as an image. Please upload a JPEG or PNG chest X-ray.')
    st.stop()


# ---------------------------------------------------------------- predict and show the result

model = load_model()

start_time = time.time()
image_tensor = prepare_image(image)
probability, saliency = predict_with_saliency(model, image_tensor)
overlay = make_overlay(image_tensor, saliency)
seconds = time.time() - start_time

label = config['class_names'][int(probability >= config['threshold'])]

left, right = st.columns(2)
left.image(image.convert('L').resize((IMAGE_SIZE, IMAGE_SIZE)), caption='Chest X-ray', width=380)
right.image(overlay, caption='Saliency map: red areas changed the prediction the most', width=380)

st.subheader(f'Result: {label}')
st.metric('Probability of pneumonia', f'{probability:.1%}')
st.progress(min(max(probability, 0.0), 1.0))
st.caption(f"The model predicts **Pneumonia** when the probability is at least {config['threshold']:.1%}. "
           f'Prediction time: {seconds:.1f} seconds.')
st.info('This result is for demonstration and learning only. It must not be used to make medical decisions.')
