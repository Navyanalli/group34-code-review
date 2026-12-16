"""Checks on the notebooks: valid code, no secrets, and no patient images."""

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
NOTEBOOKS = sorted((ROOT / 'notebooks').glob('*.ipynb'))
SECRET = re.compile(r'(AKIA|ASIA)[A-Z0-9]{16}|X-Amz-Signature|gh[pousr]_[A-Za-z0-9]{30,}')


def cells(path):
    return json.loads(path.read_text(encoding='utf-8'))['cells']


def source(cell):
    return ''.join(cell['source'])


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_are_valid_python(path):
    for cell in cells(path):
        code = source(cell)
        if cell['cell_type'] != 'code' or code.startswith('%%'):
            continue
        # Lines starting with ! or % are Colab commands, not Python
        ast.parse('\n'.join('' if line.startswith(('!', '%')) else line for line in code.splitlines()))


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_no_secrets(path):
    assert not SECRET.search(path.read_text(encoding='utf-8'))


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_no_patient_images_in_outputs(path):
    """Cells that draw X-rays with imshow must be committed without their image output."""
    for cell in cells(path):
        if 'imshow(' in source(cell):
            assert not any('image/png' in output.get('data', {}) for output in cell.get('outputs', []))


@pytest.mark.parametrize('file', ['app.py', '.streamlit/config.toml'])
def test_app_files_match_the_colab_notebook(file):
    """The Colab notebook writes its own copy of these files, so the copies must stay the same."""
    header = f'%%writefile /content/pneumonia_app/{file}\n'
    code = [source(cell) for cell in cells(ROOT / 'notebooks' / '02_streamlit_app_colab.ipynb')]
    embedded = next(text for text in code if text.startswith(header)).removeprefix(header)
    assert embedded.strip() == (ROOT / 'app' / file).read_text(encoding='utf-8').strip()
