# Contributing

1. Create a branch from `main`, such as `feature/external-evaluation`.
2. Make your change and run the checks:

   ```bash
   pip install -r requirements-dev.txt
   flake8 app tests
   pytest
   ```

3. Open a pull request and fill in the template. Someone other than the author reviews it before merging.

## Rules

- **Data:** never commit X-rays, models, tokens or signed links. See [docs/README_data.md](docs/README_data.md#before-you-commit).
- **Test sets:** do not use them for training, tuning or choosing thresholds.
- **App changes:** `app/app.py` and `app/.streamlit/config.toml` are also written by `notebooks/02_streamlit_app_colab.ipynb`. Update both copies; a test fails if they differ.
- **Results:** report only numbers from a saved run, including any missed targets.
- **Style:** `snake_case` for functions and variables, `UPPER_CASE` for constants, lines up to 120 characters.
