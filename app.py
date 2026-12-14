import streamlit as st
import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageOps
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.exceptions import ConvergenceWarning
import warnings

st.set_page_config(page_title="AI Product Inspector", page_icon="🔎", layout="wide")

def process_product_image(pil_image):
    pil_img = pil_image.convert("L")
    gray = np.array(pil_img)
    denoised_pil = pil_img.filter(ImageFilter.MedianFilter(size=3))
    denoised = np.array(denoised_pil)
    eq = np.array(ImageOps.equalize(denoised_pil))

    f = np.fft.fft2(eq)
    fshift = np.fft.fftshift(f)
    rows, cols = eq.shape
    crow, ccol = rows // 2, cols // 2
    u, v = np.meshgrid(np.arange(cols) - ccol, np.arange(rows) - crow)
    D = np.sqrt(u**2 + v**2)
    D0 = 15
    H_hp = 1 - np.exp(-(D**2) / (2 * (D0**2)))
    freq_img = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * (1 + 0.5 * H_hp))))
    freq_img = np.clip(freq_img, 0, 255).astype(np.uint8)

    _, thresh = cv2.threshold(denoised, 85, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return gray, denoised, eq, freq_img, mask

def make_hologram(gray_img, defect_mask):
    colored = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    colored[defect_mask > 0] = [255, 0, 0]
    s = 256
    obj = cv2.resize(colored, (s, s))
    holo = np.zeros((s * 3, s * 3, 3), dtype=np.uint8)
    holo[0:s, s:2*s] = cv2.rotate(obj, cv2.ROTATE_180)
    holo[2*s:3*s, s:2*s] = obj
    holo[s:2*s, 0:s] = cv2.rotate(obj, cv2.ROTATE_90_CLOCKWISE)
    holo[s:2*s, 2*s:3*s] = cv2.rotate(obj, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return colored, holo

def synthetic_dataset():
    rng = np.random.default_rng(42)
    images, labels = [], []
    for i in range(50):
        normal = rng.normal(140, 10, (128, 128)).clip(0, 255).astype(np.uint8)
        defect = rng.normal(140, 10, (128, 128)).clip(0, 255).astype(np.uint8)
        if i % 2 == 0:
            cv2.line(defect, (20, 30 + (i % 40)), (105, 80), 40, 3)
        else:
            cv2.circle(defect, (60 + (i % 20), 60), 8, 35, -1)
        images.extend([normal, defect])
        labels.extend([0, 1])
    return images, np.array(labels)

@st.cache_resource
def train_demo_model():
    images, y = synthetic_dataset()
    Xb, Xp = [], []
    for img in images:
        gray, _, _, freq_img, mask = process_product_image(Image.fromarray(img))
        g = cv2.resize(gray, (32, 32)).flatten() / 255.0
        f = cv2.resize(freq_img, (32, 32)).flatten() / 255.0
        m = cv2.resize(mask, (32, 32)).flatten() / 255.0
        Xb.append(g)
        Xp.append(np.concatenate([f, m]))
    Xb, Xp = np.array(Xb), np.array(Xp)
    Xbtr, Xbte, Xptr, Xpte, ytr, yte = train_test_split(
        Xb, Xp, y, test_size=0.25, random_state=42, stratify=y
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        baseline = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42)
        proposed_eval = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        baseline.fit(Xbtr, ytr)
        proposed_eval.fit(Xptr, ytr)
    pred_b = baseline.predict(Xbte)
    pred_p = proposed_eval.predict(Xpte)
    metrics = {
        "Baseline Accuracy": accuracy_score(yte, pred_b),
        "Proposed Accuracy": accuracy_score(yte, pred_p),
        "Proposed Precision": precision_score(yte, pred_p, zero_division=0),
        "Proposed Recall": recall_score(yte, pred_p, zero_division=0),
        "Proposed F1": f1_score(yte, pred_p, zero_division=0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        final_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        final_model.fit(Xp, y)
    return final_model, metrics

def make_features(gray, freq_img, mask):
    f = cv2.resize(freq_img, (32, 32)).flatten() / 255.0
    m = cv2.resize(mask, (32, 32)).flatten() / 255.0
    return np.concatenate([f, m]).reshape(1, -1)

st.title("🔎 AI Product Inspector")
st.caption("Image Processing • Defect Detection • Hologram Visualization")

with st.sidebar:
    st.header("About the project")
    st.write("Upload a product image to run the image-processing pipeline and demo classifier.")
    st.info("Current model is trained on synthetic demo images. Validate with a real, labeled dataset before real-world use.")

uploaded = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg", "bmp"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        gray, denoised, equalized, freq_img, mask = process_product_image(image)
        model, metrics = train_demo_model()
        pred = int(model.predict(make_features(gray, freq_img, mask))[0])
        probs = model.predict_proba(make_features(gray, freq_img, mask))[0]
        confidence = float(probs[pred]) * 100
        detected, hologram = make_hologram(gray, mask)

        st.subheader("Inspection result")
        c1, c2 = st.columns(2)
        with c1:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with c2:
            if pred == 1:
                st.error(f"Demo model result: DEFECT detected • confidence {confidence:.1f}%")
            else:
                st.success(f"Demo model result: NORMAL • confidence {confidence:.1f}%")
            st.image(detected, caption="Detected regions highlighted in red", use_container_width=True)

        st.subheader("Processing pipeline")
        cols = st.columns(4)
        for col, title, arr in zip(cols, ["Grayscale", "Median Filter", "Histogram Equalization", "Frequency Domain"], [gray, denoised, equalized, freq_img]):
            col.image(arr, caption=title, clamp=True, use_container_width=True)
        st.image(mask, caption="Thresholding + Morphology defect mask", clamp=True, width=350)

        st.subheader("Four-view hologram layout")
        st.image(hologram, caption="Four-view layout for a hologram pyramid display", use_container_width=False)

        st.subheader("Demo evaluation (synthetic test split)")
        metric_cols = st.columns(5)
        for col, (name, value) in zip(metric_cols, metrics.items()):
            col.metric(name, f"{value:.3f}")
        st.warning("These evaluation metrics describe the synthetic demonstration dataset, not real manufacturing performance.")
    except Exception as e:
        st.error(f"Could not process this image: {e}")
else:
    st.info("Choose an image above to begin inspection.")
    st.markdown("**Workflow:** Upload → Preprocessing → Frequency analysis → Defect mask → MLP result → Hologram view")
