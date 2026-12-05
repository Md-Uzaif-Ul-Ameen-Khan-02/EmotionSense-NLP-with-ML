# EmotiSense — NLP Emotion Detection

A Streamlit web application for text emotion classification using the trained
TF-IDF + Logistic Regression model exported from the Jupyter Notebook.

## Project files

- `app.py` — Streamlit user interface and prediction logic
- `emotion_model.pkl` — saved TF-IDF vectorizer, Logistic Regression model,
  stopword set, and emotion-number mapping
- `requirements.txt` — Python dependencies

## Run locally

1. Install Python.
2. Open this folder in VS Code.
3. Open the VS Code terminal in this folder.
4. (Recommended) Create and activate a virtual environment:

   Windows PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the application:

   ```bash
   streamlit run app.py
   ```

7. Streamlit will open the application in your browser. If it does not,
   open the local address printed in the terminal (usually
   `http://localhost:8501`).

## Important

- Keep `emotion_model.pkl` in the same folder as `app.py`.
- The pickle file was reported as saved with scikit-learn 1.9.0.
  If loading fails, check the scikit-learn version used to create it.
- Only load pickle/joblib files from sources you trust.
- Prediction history is stored only in the current Streamlit session.
