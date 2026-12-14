import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import tempfile
import os

st.set_page_config(
    page_title="Shree Pure Organics - Poultry Flock Counting AI",
    page_icon="🐔",
    layout="wide"
)

st.title("🐔 Automated Poultry Flock Counting & Monitoring System")
st.markdown("**Powered by YOLOv8 Computer Vision | Developed for Shree Pure Organics**")
st.markdown("---")

st.sidebar.header("⚙️ Model Parameters")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.05, 1.0, 0.15, 0.05)
iou_threshold = st.sidebar.slider("IoU Threshold", 0.1, 1.0, 0.45, 0.05)
img_size = st.sidebar.selectbox("Inference Resolution (imgsz)", [640, 1280], index=1)

@st.cache_resource
def load_model():
    return YOLO("yolov8m.pt")

with st.spinner("Loading YOLOv8-Medium Model..."):
    model = load_model()

input_type = st.radio("Select Input Source:", ["Image (Photo)", "Video (Compartment Footage)"], horizontal=True)

if input_type == "Image (Photo)":
    uploaded_file = st.file_uploader("Upload Poultry Farm Image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
            
        if st.button("Count Birds 🐔", type="primary"):
            with st.spinner("Analyzing flock..."):
                results = model.predict(
                    source=image,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    imgsz=img_size,
                    classes=[14]
                )
                
                res_plotted = results[0].plot()
                res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                bird_count = len(results[0].boxes)
                
                with col2:
                    st.subheader("AI Detection Result")
                    st.image(res_rgb, use_container_width=True)
                    st.success(f"### Total Detected Birds: **{bird_count}**")

else:
    uploaded_video = st.file_uploader("Upload Compartment Video (MP4/AVI)", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        
        st.video(tfile.name)
        
        if st.button("Analyze Video & Calculate 95th-Percentile Count", type="primary"):
            cap = cv2.VideoCapture(tfile.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            frame_counts = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            frame_idx = 0
            step = 5 
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx % step == 0:
                    results = model.predict(
                        source=frame,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=img_size,
                        classes=[14],
                        verbose=False
                    )
                    frame_counts.append(len(results[0].boxes))
                    
                frame_idx += 1
                if total_frames > 0:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))
                    status_text.text(f"Processing frame {frame_idx}/{total_frames}...")
                    
            cap.release()
            os.remove(tfile.name)
            
            if frame_counts:
                estimated_count = int(np.percentile(frame_counts, 95))
                max_count = int(np.max(frame_counts))
                
                st.markdown("### 📊 Compartment Analysis Report")
                m1, m2 = st.columns(2)
                m1.metric("Estimated Flock Count (95th Percentile)", f"{estimated_count} Birds")
                m2.metric("Peak Frame Detection", f"{max_count} Birds")
            else:
                st.warning("No frames could be processed.")
