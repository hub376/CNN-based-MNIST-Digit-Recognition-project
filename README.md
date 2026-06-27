# Handwritten Digit Recognizer (Streamlit + CNN)

A small computer vision app: draw a digit or upload an image, and a CNN
trained on MNIST predicts which number (0-9) it is.

## Files
- `train_model.py` — trains the CNN on MNIST and saves `mnist_cnn.keras`
- `app.py` — the Streamlit app (loads `mnist_cnn.keras` and serves predictions)
- `requirements.txt` — dependencies

## Run locally
```bash
pip install -r requirements.txt
python train_model.py        # creates mnist_cnn.keras (run once)
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a public (or private) GitHub repo, including the
   generated `mnist_cnn.keras` file.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick the repo/branch, set main file to `app.py`.
4. Click **Deploy**.
