import os
import re
import time
import tempfile
import threading
from datetime import datetime
import requests
import av
import cv2
import imageio
import numpy as np
import pandas as pd
import torch
import easyocr
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from streamlit_js_eval import get_geolocation

# --- Page Configuration ---
st.set_page_config(
    page_title="Indian Vehicle Number Plate Recognition",
    layout="wide"
)

# --- Paths & Setup ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8s.pt")
RTO_CSV_PATH = os.path.join(BASE_DIR, "RTO_cleaned.csv")
OUTPUT_FILE = "detected_number_plates.txt"

# COCO vehicle class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]

LOG_HEADER = (
    "Serial No | Timestamp | Vehicle Number Plate | State | RTO | Location\n"
    "--------------------------------------------------------------------------------------------------\n"
)

def init_log_file():
    if not os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(LOG_HEADER)

init_log_file()

# --- Location Helper ---
@st.cache_data(show_spinner=False)
def reverse_geocode(lat, lon):
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}"
        headers = {"User-Agent": "IndianANPRStreamlitApp/1.0"}
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            addr = resp.json().get("address", {})
            city = addr.get("city") or addr.get("town") or addr.get("village") or addr.get("suburb") or ""
            state = addr.get("state") or ""
            parts = [p for p in [city, state] if p]
            if parts:
                return f"{', '.join(parts)} ({lat:.4f}, {lon:.4f})"
    except Exception:
        pass
    return f"{lat:.4f}, {lon:.4f}"

# --- Indian State & Plate Validation Constants ---
STATE_NAMES = {
    "AN": "Andaman and Nicobar Islands", "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh",
    "AS": "Assam", "BR": "Bihar", "CG": "Chhattisgarh", "CH": "Chandigarh",
    "DD": "Dadra and Nagar Haveli and Daman and Diu", "DL": "Delhi",
    "DN": "Dadra and Nagar Haveli and Daman and Diu", "GA": "Goa", "GJ": "Gujarat",
    "HP": "Himachal Pradesh", "HR": "Haryana", "JH": "Jharkhand", "JK": "Jammu and Kashmir",
    "KA": "Karnataka", "KL": "Kerala", "LA": "Ladakh", "LD": "Lakshadweep",
    "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur", "MP": "Madhya Pradesh",
    "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha", "PB": "Punjab", "PY": "Puducherry",
    "RJ": "Rajasthan", "SK": "Sikkim", "TG": "Telangana", "TN": "Tamil Nadu",
    "TR": "Tripura", "TS": "Telangana", "UK": "Uttarakhand", "UP": "Uttar Pradesh",
    "WB": "West Bengal"
}

VALID_STATE_CODES = set(STATE_NAMES.keys())
TO_DIGIT = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'G': '6', 'B': '8'}
TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '8': 'B'}

# --- Load Models & RTO Data ---
@st.cache_resource
def load_models(model_path):
    model = YOLO(model_path)
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
    return model, reader

@st.cache_data
def load_rto_data(csv_path):
    if not os.path.exists(csv_path):
        return {}

    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}

    code_col = next((cols[k] for k in cols if "code" in k or "reg" in k), df.columns[0])
    state_col = next((cols[k] for k in cols if "state" in k), None)
    rto_col = next((cols[k] for k in cols if any(w in k for w in ["rto", "office", "district", "location", "city", "place"])), df.columns[-1])

    rto_dict = {}
    for _, row in df.iterrows():
        code = re.sub(r'[^A-Z0-9]', '', str(row[code_col]).upper())
        if not code:
            continue

        raw_state = str(row[state_col]).strip() if state_col and pd.notna(row[state_col]) else ""
        if raw_state.upper() in STATE_NAMES:
            state_val = STATE_NAMES[raw_state.upper()]
        elif raw_state:
            state_val = raw_state
        else:
            state_val = STATE_NAMES.get(code[:2], "Unknown State")

        rto_val = str(row[rto_col]).strip() if pd.notna(row[rto_col]) else "Unknown RTO"
        rto_dict[code] = {"state": state_val, "rto": rto_val}

    return rto_dict

# --- Helper Functions ---
def clean_and_validate_plate(raw_text):
    text = re.sub(r'[^A-Z0-9]', '', raw_text.upper())

    if text.startswith("IND"):
        text = text[3:]

    # 1. BH-Series (e.g., 22 BH 6517 A)
    bh_match = re.search(r'([A-Z0-9]{2})BH([A-Z0-9]{4})([A-Z0-9]{1,2})', text)
    if bh_match:
        yy = ''.join(TO_DIGIT.get(c, c) for c in bh_match.group(1))
        nums = ''.join(TO_DIGIT.get(c, c) for c in bh_match.group(2))
        suffix = ''.join(TO_LETTER.get(c, c) for c in bh_match.group(3))
        if yy.isdigit() and nums.isdigit() and suffix.isalpha():
            return f"{yy} BH {nums} {suffix}"

    # 2. Standard Indian Plate (e.g., TS 08 FW 3544)
    std_match = re.search(r'([A-Z0-9]{2})([A-Z0-9]{2})([A-Z0-9]{1,2})([A-Z0-9]{4})', text)
    if std_match:
        state = ''.join(TO_LETTER.get(c, c) for c in std_match.group(1))
        district = ''.join(TO_DIGIT.get(c, c) for c in std_match.group(2))
        series = ''.join(TO_LETTER.get(c, c) for c in std_match.group(3))
        number = ''.join(TO_DIGIT.get(c, c) for c in std_match.group(4))

        if state in VALID_STATE_CODES and district.isdigit() and series.isalpha() and number.isdigit():
            return f"{state} {district} {series} {number}"

    return None

def get_plate_details(plate_text, rto_lookup):
    if " BH " in plate_text:
        return {
            "Vehicle Number Plate": plate_text,
            "State": "All India (Bharat Series)",
            "RTO": "Central / BH Registration"
        }

    clean = re.sub(r'[^A-Z0-9]', '', plate_text.upper())
    state_code = clean[:2]
    rto_code = clean[:4]
    full_state = STATE_NAMES.get(state_code, "Unknown State")

    info = rto_lookup.get(rto_code)
    if info:
        return {
            "Vehicle Number Plate": plate_text,
            "State": info["state"] if info["state"] != "Unknown State" else full_state,
            "RTO": info["rto"]
        }

    return {
        "Vehicle Number Plate": plate_text,
        "State": full_state,
        "RTO": f"RTO Code {rto_code} (Not in CSV)"
    }

def get_next_serial_no():
    init_log_file()
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()[2:] if line.strip()]
    return len(lines) + 1

def save_number_plate(plate_text, rto_lookup, location="Location Unavailable"):
    details = get_plate_details(plate_text, rto_lookup)
    serial_no = get_next_serial_no()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_loc = str(location).replace("|", "-")
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(
            f"{serial_no} | {timestamp} | {details['Vehicle Number Plate']} | "
            f"{details['State']} | {details['RTO']} | {safe_loc}\n"
        )

def extract_plates_from_crop(crop, reader, offset_x=0, offset_y=0):
    ocr_results = reader.readtext(crop)
    found = []

    for bbox, text, _ in ocr_results:
        plate_text = clean_and_validate_plate(text)
        if plate_text:
            xs = [int(pt[0]) + offset_x for pt in bbox]
            ys = [int(pt[1]) + offset_y for pt in bbox]
            found.append((plate_text, (min(xs), min(ys), max(xs), max(ys))))

    if not found and ocr_results:
        combined_text = " ".join([det[1] for det in ocr_results]).strip()
        plate_text = clean_and_validate_plate(combined_text)
        if plate_text:
            all_xs = [int(pt[0]) + offset_x for det in ocr_results for pt in det[0]]
            all_ys = [int(pt[1]) + offset_y for det in ocr_results for pt in det[0]]
            found.append((plate_text, (min(all_xs), min(all_ys), max(all_xs), max(all_ys))))

    return found

def detect_number_plate(image_rgb, model, reader, rto_lookup, conf_threshold=0.25, log_results=True, location="Location Unavailable"):
    use_classes = VEHICLE_CLASSES if len(model.names) > 10 else None
    results = model.predict(source=image_rgb, conf=conf_threshold, classes=use_classes, verbose=False)
    output_image = image_rgb.copy()
    detected_numbers = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            crop = image_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            plates_in_crop = extract_plates_from_crop(crop, reader, offset_x=x1, offset_y=y1)

            for plate_text, (px1, py1, px2, py2) in plates_in_crop:
                if plate_text not in detected_numbers:
                    detected_numbers.append(plate_text)
                    if log_results:
                        save_number_plate(plate_text, rto_lookup, location)

                cv2.rectangle(output_image, (px1, py1), (px2, py2), (0, 255, 0), 3)
                (tw, th), _ = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(output_image, (px1, max(0, py1 - th - 10)), (px1 + tw, py1), (0, 255, 0), -1)
                cv2.putText(output_image, plate_text, (px1, max(20, py1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    if not detected_numbers:
        plates_full = extract_plates_from_crop(image_rgb, reader, offset_x=0, offset_y=0)
        for plate_text, (px1, py1, px2, py2) in plates_full:
            if plate_text not in detected_numbers:
                detected_numbers.append(plate_text)
                if log_results:
                    save_number_plate(plate_text, rto_lookup, location)

            cv2.rectangle(output_image, (px1, py1), (px2, py2), (0, 255, 0), 3)
            (tw, th), _ = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(output_image, (px1, max(0, py1 - th - 10)), (px1 + tw, py1), (0, 255, 0), -1)
            cv2.putText(output_image, plate_text, (px1, max(20, py1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    return output_image, detected_numbers

def process_video(video_path, model, reader, rto_lookup, conf_threshold=0.25, frame_skip=10, location="Location Unavailable"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    writer = imageio.get_writer(
        output_path,
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264"
    )

    progress_bar = st.progress(0)
    live_preview = st.empty()
    seen_plates = set()
    last_boxes = []
    frame_count = 0
    use_classes = VEHICLE_CLASSES if len(model.names) > 10 else None

    while cap.isOpened():
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output_frame = frame_rgb.copy()

        if frame_count % frame_skip == 0:
            last_boxes = []
            results = model.predict(source=frame_rgb, conf=conf_threshold, classes=use_classes, verbose=False)
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    crop = frame_rgb[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    plates_in_crop = extract_plates_from_crop(crop, reader, offset_x=x1, offset_y=y1)
                    for plate_text, coords in plates_in_crop:
                        last_boxes.append((plate_text, coords))
                        if plate_text not in seen_plates:
                            seen_plates.add(plate_text)
                            save_number_plate(plate_text, rto_lookup, location)

        for label, (px1, py1, px2, py2) in last_boxes:
            cv2.rectangle(output_frame, (px1, py1), (px2, py2), (0, 255, 0), 3)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(output_frame, (px1, max(0, py1 - th - 10)), (px1 + tw, py1), (0, 255, 0), -1)
            cv2.putText(output_frame, label, (px1, max(20, py1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        proc_fps = int(1.0 / max(time.time() - start_time, 1e-5))
        cv2.putText(output_frame, f"FPS: {proc_fps}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(output_frame, f"Plates Found: {len(seen_plates)}", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        writer.append_data(np.asarray(output_frame, dtype=np.uint8))

        if frame_count % 5 == 0:
            live_preview.image(output_frame, caption=f"Processing frame {frame_count}/{total_frames}", use_container_width=True)

        frame_count += 1
        if total_frames > 0:
            progress_bar.progress(min(frame_count / total_frames, 1.0))

    cap.release()
    writer.close()
    progress_bar.empty()
    live_preview.empty()
    return output_path, list(seen_plates)

# --- Live Webcam Video Processor ---
class LivePlateProcessor(VideoProcessorBase):
    def __init__(self, model, reader, rto_lookup, conf_threshold, location="Location Unavailable"):
        self.model = model
        self.reader = reader
        self.rto_lookup = rto_lookup
        self.conf_threshold = conf_threshold
        self.location = location
        self.lock = threading.Lock()
        self.seen_plates = set()

    def recv(self, frame):
        image_rgb = frame.to_ndarray(format="rgb24")

        annotated_rgb, plates = detect_number_plate(
            image_rgb,
            self.model,
            self.reader,
            self.rto_lookup,
            self.conf_threshold,
            log_results=False,
            location=self.location
        )

        with self.lock:
            for p in plates:
                if p not in self.seen_plates:
                    self.seen_plates.add(p)
                    save_number_plate(p, self.rto_lookup, self.location)

        return av.VideoFrame.from_ndarray(annotated_rgb, format="rgb24")

# --- Sidebar Settings & Current Location ---
st.sidebar.title("Settings")
model_path_input = st.sidebar.text_input("YOLOv8 Model Path (best.pt / yolov8s.pt)", value=MODEL_PATH)
rto_csv_input = st.sidebar.text_input("RTO CSV Path (RTO.csv)", value=RTO_CSV_PATH)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
frame_skip = st.sidebar.slider("OCR Frame Skip (Higher = Faster)", 1, 30, 10, 1)

st.sidebar.subheader("Current Location")
loc_data = get_geolocation()
if loc_data and "coords" in loc_data:
    lat = loc_data["coords"]["latitude"]
    lon = loc_data["coords"]["longitude"]
    current_location = reverse_geocode(lat, lon)
    st.sidebar.success(f"Detected: {current_location}")
else:
    current_location = st.sidebar.text_input(
        "Allow browser location or enter manually:",
        value="Location Unavailable"
    )

if not os.path.exists(model_path_input):
    st.error(f"Model file not found at: `{model_path_input}`. Update the path in the sidebar.")
    st.stop()

with st.spinner("Loading YOLOv8, EasyOCR, and RTO database..."):
    best_model, reader = load_models(model_path_input)
    rto_lookup = load_rto_data(rto_csv_input)

if rto_lookup:
    st.sidebar.success(f"Loaded {len(rto_lookup)} RTO records.")
else:
    st.sidebar.warning("RTO CSV not found. Full state names will still work using built-in codes.")

# --- Main UI ---
st.title("Indian Vehicle Number Plate Recognition")
st.write("Detect vehicle number plates and identify their State & RTO using YOLOv8 and EasyOCR.")

tab1, tab2, tab3, tab4 = st.tabs(["Image Upload", "Video Upload", "Live Camera", "Detection Logs"])

# Tab 1: Image Upload
with tab1:
    uploaded_img = st.file_uploader("Upload a vehicle image", type=["jpg", "jpeg", "png"])
    if uploaded_img is not None:
        image = Image.open(uploaded_img).convert("RGB")
        image_np = np.array(image)

        with st.spinner("Detecting number plate..."):
            output_img, plates = detect_number_plate(
                image_np, best_model, reader, rto_lookup, conf_threshold, location=current_location
            )

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
        with col2:
            st.image(output_img, caption="Detected Number Plate", use_container_width=True)

        if plates:
            st.success(f"Recognized {len(plates)} valid plate(s):")
            details = [get_plate_details(p, rto_lookup) for p in plates]
            st.dataframe(pd.DataFrame(details), use_container_width=True, hide_index=True)
        else:
            st.warning("No valid Indian number plate detected.")

# Tab 2: Video Upload
with tab2:
    uploaded_vid = st.file_uploader("Upload a vehicle video", type=["mp4", "avi", "mov"])
    if uploaded_vid is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())

        if st.button("Process Video"):
            with st.spinner("Processing video frames..."):
                out_vid_path, detected_plates = process_video(
                    tfile.name, best_model, reader, rto_lookup, conf_threshold, frame_skip, location=current_location
                )

            st.success("Video processing completed!")
            if detected_plates:
                details = [get_plate_details(p, rto_lookup) for p in detected_plates]
                st.dataframe(pd.DataFrame(details), use_container_width=True, hide_index=True)
            else:
                st.warning("No valid Indian number plates detected in the video.")

            with open(out_vid_path, "rb") as vid_file:
                video_bytes = vid_file.read()
                st.video(video_bytes)
                st.download_button(
                    label="Download Processed Video",
                    data=video_bytes,
                    file_name="detected_video.mp4",
                    mime="video/mp4"
                )

# Tab 3: Live Camera (Live Video + Photo Capture)
with tab3:
    cam_mode = st.radio("Select Camera Mode", ["Live Video Stream", "Capture Photo"], horizontal=True)

    if cam_mode == "Live Video Stream":
        st.info("Click **START** to begin real-time detection. Valid plates with State, RTO & Location are saved automatically.")
        ctx = webrtc_streamer(
            key="live-plate-detection",
            video_processor_factory=lambda: LivePlateProcessor(
                best_model, reader, rto_lookup, conf_threshold, location=current_location
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )

        if ctx.video_processor:
            if st.button("Show Plates Detected in This Session"):
                with ctx.video_processor.lock:
                    live_plates = list(ctx.video_processor.seen_plates)
                if live_plates:
                    details = [get_plate_details(p, rto_lookup) for p in live_plates]
                    st.dataframe(pd.DataFrame(details), use_container_width=True, hide_index=True)
                else:
                    st.info("No valid Indian plates detected yet.")
    else:
        camera_img = st.camera_input("Capture a vehicle photo")
        if camera_img is not None:
            image = Image.open(camera_img).convert("RGB")
            image_np = np.array(image)

            with st.spinner("Detecting number plate..."):
                output_img, plates = detect_number_plate(
                    image_np, best_model, reader, rto_lookup, conf_threshold, location=current_location
                )

            st.image(output_img, caption="Detection Result", use_container_width=True)
            if plates:
                details = [get_plate_details(p, rto_lookup) for p in plates]
                st.dataframe(pd.DataFrame(details), use_container_width=True, hide_index=True)
            else:
                st.warning("No valid Indian number plate detected.")

# Tab 4: Logs (Table View + Refresh + TXT/CSV Download)
with tab4:
    col_title, col_ref = st.columns([4, 1])
    with col_title:
        st.subheader("Saved Number Plate Records")
    with col_ref:
        if st.button("🔄 Refresh Table"):
            st.rerun()

    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            log_content = f.read()

        lines = log_content.splitlines()
        rows = []
        for line in lines[2:]:
            parts = [p.strip() for p in line.split("|", 5)]
            if len(parts) >= 5:
                rows.append({
                    "Serial No": parts[0],
                    "Timestamp": parts[1],
                    "Vehicle Number Plate": parts[2],
                    "State": parts[3],
                    "RTO": parts[4],
                    "Location": parts[5] if len(parts) == 6 else "N/A"
                })

        if rows:
            log_df = pd.DataFrame(rows)
            st.dataframe(log_df, use_container_width=True, hide_index=True)

            col_txt, col_csv, col_clr = st.columns([1, 1, 1])
            with col_txt:
                st.download_button(
                    label="Download Logs (.txt)",
                    data=log_content,
                    file_name="detected_number_plates.txt",
                    mime="text/plain"
                )
            with col_csv:
                st.download_button(
                    label="Download Table (.csv)",
                    data=log_df.to_csv(index=False).encode("utf-8"),
                    file_name="detected_number_plates.csv",
                    mime="text/csv"
                )
            with col_clr:
                if st.button("Clear Logs"):
                    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                        f.write(LOG_HEADER)
                    st.rerun()
        else:
            st.info("No number plates saved yet.")