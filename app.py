import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Digit Recognizer", page_icon="🔢")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mnist_cnn.keras")


model = load_model()

st.title("🔢 Handwritten Digit Recognizer")
st.write(
    "A small CNN trained on MNIST. Draw a digit or upload an image and it "
    "will guess which number (0-9) it is."
)


def predict(img_array_28x28):
    x = img_array_28x28.reshape(1, 28, 28, 1).astype("float32") / 255.0
    return model.predict(x, verbose=0)[0]


def show_results(preds):
    pred_label = int(np.argmax(preds))
    confidence = float(np.max(preds)) * 100
    st.subheader(f"Prediction: {pred_label}  ({confidence:.1f}% confident)")
    st.bar_chart(preds)


tab1, tab2 = st.tabs(["✏️ Draw", "📁 Upload image"])

with tab1:
    st.write("Draw one digit in the box below, then click Predict.")
    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

    if st.button("Predict drawn digit"):
        if canvas_result.image_data is None:
            st.warning("Draw a digit first.")
        else:
            img = Image.fromarray(
                canvas_result.image_data.astype("uint8")
            ).convert("L").resize((28, 28))
            preds = predict(np.array(img))
            show_results(preds)

with tab2:
    uploaded_file = st.file_uploader(
        "Upload an image of a handwritten digit", type=["png", "jpg", "jpeg"]
    )
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("L").resize((28, 28))
        st.image(img, caption="Uploaded image (resized to 28x28)", width=150)

        invert = st.checkbox(
            "Invert colors (use this if your digit is dark ink on a light background)",
            value=True,
        )
        if invert:
            img = ImageOps.invert(img)

        if st.button("Predict uploaded digit"):
            preds = predict(np.array(img))
            show_results(preds)

st.caption("Model: 2-conv-layer CNN trained on MNIST. See train_model.py.")
