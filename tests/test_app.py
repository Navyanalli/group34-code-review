"""Runs the Streamlit app with a tiny untrained model and random images (no patient data)."""

import json
import shutil
from pathlib import Path

import keras
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).parent.parent / 'app' / 'app.py'
SIZE = 224


def build_app(folder, threshold):
    """Copy app.py next to a small stand-in model, its settings and one sample image."""
    shutil.copy(APP_FILE, folder / 'app.py')
    (folder / 'models').mkdir()
    (folder / 'sample_images').mkdir()

    keras.Sequential([
        keras.Input((SIZE, SIZE, 3)),
        keras.layers.Rescaling(1 / 255),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(1, activation='sigmoid'),
    ]).save(folder / 'models' / 'final_model.keras')

    scores = {'sensitivity': 0.5, 'specificity': 0.5, 'f1': 0.5, 'roc_auc': 0.5}
    (folder / 'models' / 'app_config.json').write_text(json.dumps({
        'model_name': 'test_model', 'model_file': 'models/final_model.keras', 'threshold': threshold,
        'image_size': SIZE, 'class_names': ['Normal', 'Pneumonia'],
        'internal_test': scores, 'external_test': scores,
    }))
    pixels = np.random.default_rng(0).integers(0, 255, (300, 400), dtype='uint8')
    Image.fromarray(pixels).save(folder / 'sample_images' / 'normal_example_1.png')
    return folder / 'app.py'


@pytest.mark.parametrize('threshold, label', [(0.0, 'Pneumonia'), (1.01, 'Normal')])
def test_sample_image_gives_a_result(tmp_path, threshold, label):
    app = AppTest.from_file(str(build_app(tmp_path, threshold)), default_timeout=120).run()
    assert not app.exception
    assert f'Result: {label}' in [item.value for item in app.subheader]
    assert 0 <= float(app.metric[0].value.rstrip('%')) <= 100
    assert 'not a medical device' in app.error[0].value


def test_unreadable_image_shows_a_message(tmp_path):
    app_file = build_app(tmp_path, 0.5)
    (tmp_path / 'sample_images' / 'normal_example_1.png').write_bytes(b'this is not an image')
    app = AppTest.from_file(str(app_file), default_timeout=120).run()
    assert not app.exception
    assert any('could not be opened' in item.value for item in app.error)
    assert not app.metric
