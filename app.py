import os
import glob
import hashlib
import warnings
import zipfile
import shutil

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageFilter, ImageOps
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="AI Product Inspector", page_icon="🔎", layout="wide")

IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
# If the dataset was uploaded as a ZIP to the GitHub repository root,
# extract only its data/ folder automatically on startup.
def extract_dataset_zip_if_needed():
    def image_files(folder):
        found = []
        for pattern in IMAGE_EXTENSIONS:
            found.extend(glob.glob(os.path.join(folder, pattern)))
            found.extend(glob.glob(os.path.join(folder, pattern.upper())))
        return found

    # Skip extraction only when BOTH classes already contain images.
    if all(image_files(os.path.join(DATA_DIR, label)) for label in ("NORMAL", "DEFECT")):
        return

    candidates = [
        os.path.join(APP_DIR, "IP_Product_Inspector_Watch_Update.zip"),
        os.path.join(APP_DIR, "dataset.zip"),
    ]
    # Also support GitHub's duplicate filenames and any other uploaded ZIP name.
    candidates.extend(glob.glob(os.path.join(APP_DIR, "*.zip")))

    seen = set()
    for archive_path in candidates:
        if archive_path in seen or not os.path.isfile(archive_path):
            continue
        seen.add(archive_path)
        try:
            with zipfile.ZipFile(archive_path, "r") as archive:
                extracted = 0
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    normalized = member.filename.replace("\\", "/").lstrip("/")
                    parts = normalized.split("/")
                    # Accept data/NORMAL/file.jpg or a ZIP with an outer folder.
                    data_index = next((i for i, part in enumerate(parts) if part == "data"), None)
                    if data_index is None or len(parts) <= data_index + 2:
                        continue
                    label = parts[data_index + 1]
                    if label not in ("NORMAL", "DEFECT"):
                        continue
                    filename = os.path.basename(parts[-1])
                    if not filename or not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        continue
                    destination_dir = os.path.join(DATA_DIR, label)
                    os.makedirs(destination_dir, exist_ok=True)
                    destination = os.path.join(destination_dir, filename)
                    with archive.open(member) as source, open(destination, "wb") as target:
                        shutil.copyfileobj(source, target)
                    extracted += 1
                if extracted:
                    return
        except (zipfile.BadZipFile, OSError) as exc:
            st.warning(f"تعذر قراءة ملف ZIP {os.path.basename(archive_path)}: {exc}")

    # A clear diagnostic appears on the page if the expected folders remain empty.

extract_dataset_zip_if_needed()
CLASS_DIRS = {"NORMAL": os.path.join(DATA_DIR, "NORMAL"), "DEFECT": os.path.join(DATA_DIR, "DEFECT")}


def list_dataset_files():
    files = {}
    for label, folder in CLASS_DIRS.items():
        found = []
        for pattern in IMAGE_EXTENSIONS:
            found.extend(glob.glob(os.path.join(folder, pattern)))
            found.extend(glob.glob(os.path.join(folder, pattern.upper())))
        files[label] = sorted(set(found))
    return files


def dataset_signature(files):
    parts = []
    for label in ("NORMAL", "DEFECT"):
        for path in files[label]:
            try:
                parts.append(f"{label}:{os.path.basename(path)}:{os.path.getsize(path)}:{os.path.getmtime(path)}")
            except OSError:
                pass
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def load_rgb(path):
    image = Image.open(path).convert("RGB")
    return image


def hog_features(pil_image):
    image = pil_image.convert("L").resize((160, 160))
    arr = np.asarray(image, dtype=np.uint8)
    arr = cv2.equalizeHist(arr)
    hog = cv2.HOGDescriptor(
        _winSize=(160, 160), _blockSize=(40, 40), _blockStride=(20, 20),
        _cellSize=(20, 20), _nbins=9
    )
    return hog.compute(arr).flatten()


def augment_image(image):
    base = image.convert("RGB")
    variants = [base]
    variants.append(base.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    variants.append(base.rotate(5, resample=Image.Resampling.BILINEAR, expand=False))
    variants.append(base.rotate(-5, resample=Image.Resampling.BILINEAR, expand=False))
    return variants


@st.cache_resource
def train_watch_model(signature, normal_paths, defect_paths):
    del signature  # used as a cache key so changes to the dataset trigger retraining
    features, labels = [], []
    skipped = []
    for label, paths in ((0, normal_paths), (1, defect_paths)):
        for path in paths:
            try:
                original = load_rgb(path)
                for variant in augment_image(original):
                    features.append(hog_features(variant))
                    labels.append(label)
            except Exception as exc:
                skipped.append(f"{os.path.basename(path)}: {exc}")
    if len(set(labels)) < 2:
        raise ValueError("لازم تكون فيه صور في مجلدي NORMAL و DEFECT معًا.")
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=2.0, class_weight="balanced", probability=True, random_state=42)
    )
    model.fit(np.asarray(features), np.asarray(labels))
    return model, len(normal_paths), len(defect_paths), skipped


def process_product_image(pil_image):
    pil_img = pil_image.convert("L")
    gray = np.asarray(pil_img)
    denoised_pil = pil_img.filter(ImageFilter.MedianFilter(size=3))
    denoised = np.asarray(denoised_pil)
    equalized = np.asarray(ImageOps.equalize(denoised_pil))

    spectrum = np.fft.fftshift(np.fft.fft2(equalized))
    rows, cols = equalized.shape
    crow, ccol = rows // 2, cols // 2
    u, v = np.meshgrid(np.arange(cols) - ccol, np.arange(rows) - crow)
    distance = np.sqrt(u ** 2 + v ** 2)
    high_pass = 1 - np.exp(-(distance ** 2) / (2 * 15 ** 2))
    frequency = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * (1 + 0.5 * high_pass))))
    frequency = np.clip(frequency, 0, 255).astype(np.uint8)

    # This mask is only a visualization from image processing; it is NOT the crack classifier.
    _, threshold = cv2.threshold(denoised, 85, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return gray, denoised, equalized, frequency, mask


def make_hologram(gray_img, visual_mask):
    colored = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    colored[visual_mask > 0] = [255, 0, 0]
    size = 256
    obj = cv2.resize(colored, (size, size))
    holo = np.zeros((size * 3, size * 3, 3), dtype=np.uint8)
    holo[0:size, size:2 * size] = cv2.rotate(obj, cv2.ROTATE_180)
    holo[2 * size:3 * size, size:2 * size] = obj
    holo[size:2 * size, 0:size] = cv2.rotate(obj, cv2.ROTATE_90_CLOCKWISE)
    holo[size:2 * size, 2 * size:3 * size] = cv2.rotate(obj, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return colored, holo


st.title("🔎 AI Product Inspector")
st.caption("Image Processing • Defect Detection • Hologram Visualization")

PRODUCT_CATEGORIES = {
    "Watches": "فحص زجاج الساعة الخارجي: سليم أم مكسور",
    "Electronics": "Electronic product and PCB inspection",
    "Textiles": "Clothing and fabric inspection",
}

with st.sidebar:
    st.header("About the project")
    st.write("Upload a product image and choose its product category.")
    st.info("نموذج الساعات يتعلم من الصور الحقيقية الموجودة داخل مجلدي NORMAL و DEFECT.")

st.subheader("Product category")
selected_category = st.selectbox("Choose the product type", options=list(PRODUCT_CATEGORIES.keys()))
st.caption(PRODUCT_CATEGORIES[selected_category])
uploaded = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        gray, denoised, equalized, frequency, visual_mask = process_product_image(image)
        highlighted, hologram = make_hologram(gray, visual_mask)

        st.subheader("Image processing")
        left, right = st.columns(2)
        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with right:
            st.image(highlighted, caption="Image-processing visualization (red areas are not a confirmed crack mask)", use_container_width=True)

        if selected_category == "Watches":
            st.subheader("Watch glass inspection")
            files = list_dataset_files()
            if not files["NORMAL"] or not files["DEFECT"]:
                st.error("ملفات التدريب غير موجودة. تأكد من رفع مجلدي data/NORMAL و data/DEFECT إلى GitHub بنفس الأسماء.")
            else:
                try:
                    signature = dataset_signature(files)
                    model, normal_count, defect_count, skipped = train_watch_model(
                        signature, tuple(files["NORMAL"]), tuple(files["DEFECT"])
                    )
                    features = hog_features(image).reshape(1, -1)
                    prediction = int(model.predict(features)[0])
                    probabilities = model.predict_proba(features)[0]
                    class_index = list(model.named_steps["svc"].classes_).index(prediction)
                    score = float(probabilities[class_index]) * 100
                    if prediction == 1:
                        st.error(f"النتيجة: DEFECT — زجاج مكسور | درجة النموذج: {score:.1f}%")
                    else:
                        st.success(f"النتيجة: NORMAL — زجاج سليم | درجة النموذج: {score:.1f}%")
                    st.caption(f"تم تحميل {normal_count} صورة سليمة و{defect_count} صورة مكسورة من مجلدات البيانات.")
                    st.warning("درجة النموذج ليست نسبة دقة مضمونة. مجموعة الصور الحالية صغيرة؛ اختبر صورًا جديدة لم تدخل التدريب قبل الاعتماد على النتيجة.")
                    if skipped:
                        with st.expander("صور لم يتمكن البرنامج من قراءتها"):
                            st.write(skipped)
                except Exception as exc:
                    st.error(f"تعذر تدريب نموذج الساعات: {exc}")
        elif selected_category == "Electronics":
            st.info("Electronics model has not been integrated yet. No real inspection result is produced.")
        else:
            st.info("Textiles model has not been integrated yet. No real inspection result is produced.")

        st.subheader("Processing pipeline")
        columns = st.columns(4)
        for col, title, arr in zip(columns, ["Grayscale", "Median Filter", "Histogram Equalization", "Frequency Domain"], [gray, denoised, equalized, frequency]):
            col.image(arr, caption=title, clamp=True, use_container_width=True)
        st.image(visual_mask, caption="Thresholding + Morphology visualization (not a trained crack segmentation mask)", clamp=True, width=350)

        st.subheader("Four-view hologram layout")
        st.image(hologram, caption="Four-view layout for a hologram pyramid display", use_container_width=False)
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
else:
    st.info("Choose a product category and upload an image to begin inspection.")
    st.markdown("**Workflow:** Select category → Upload → Preprocessing → Watch-glass classification → Hologram view")
