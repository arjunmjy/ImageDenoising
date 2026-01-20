# minimal_streamlit_denoiser.py
# Minimal Streamlit app for image denoising using residual_denoiser.keras

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# -----------------------------
# Config
# -----------------------------
st.set_page_config(page_title="Image Denoiser", layout="centered")

MODEL_PATH = "residual_denoiser.keras"  # trained model name
PATCH_SIZE = 32        # must match training patch size
OVERLAP = 0.5
BATCH_SIZE = 8

# Force safe inference dtype (important if trained with mixed precision)
tf.keras.mixed_precision.set_global_policy("float32")


# -----------------------------
# Helpers
# -----------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def pil_to_np(img):
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


def np_to_pil(arr):
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        return Image.fromarray(arr.squeeze(-1), mode="L")
    return Image.fromarray(arr)


def denoise_patches(model, img):
    h, w, c = img.shape
    stride = int(PATCH_SIZE * (1 - OVERLAP))
    stride = max(1, stride)

    pad_h = (PATCH_SIZE - h % stride) % stride
    pad_w = (PATCH_SIZE - w % stride) % stride

    img = np.pad(img,
                 ((pad_h // 2, pad_h - pad_h // 2),
                  (pad_w // 2, pad_w - pad_w // 2),
                  (0, 0)),
                 mode="reflect")

    H, W, _ = img.shape
    acc = np.zeros_like(img)
    cnt = np.zeros((H, W, 1), dtype=np.float32)

    patches, coords = [], []
    for y in range(0, H - PATCH_SIZE + 1, stride):
        for x in range(0, W - PATCH_SIZE + 1, stride):
            patches.append(img[y:y+PATCH_SIZE, x:x+PATCH_SIZE])
            coords.append((y, x))

    for i in range(0, len(patches), BATCH_SIZE):
        batch = np.array(patches[i:i+BATCH_SIZE])
        preds = model.predict(batch, verbose=0)
        for p, (y, x) in zip(preds, coords[i:i+BATCH_SIZE]):
            acc[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += p
            cnt[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1

    out = acc / np.maximum(cnt, 1)

    out = out[pad_h//2:pad_h//2+h, pad_w//2:pad_w//2+w]
    return np.clip(out, 0, 1)


# -----------------------------
# UI
# -----------------------------

st.title("Image Denoiser")
st.caption("Autoencoder-based residual denoising")

# Load model once
try:
    model = load_model()
    st.success("Model loaded")
except Exception as e:
    st.error(f"Model load failed: {e}")
    st.stop()

uploaded = st.file_uploader("Upload image (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input image", use_column_width=True)

    if st.button("Denoise"):
        with st.spinner("Denoising..."):
            img_np = pil_to_np(img)
            den = denoise_patches(model, img_np)
            den_img = np_to_pil(den)

        st.image(den_img, caption="Denoised image", use_column_width=True)

        buf = io.BytesIO()
        den_img.save(buf, format="PNG")
        st.download_button("Download result", buf.getvalue(), "denoised.png", "image/png")

else:
    st.info("Upload an image to begin")
