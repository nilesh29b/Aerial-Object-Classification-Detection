import streamlit as st
import numpy as np
from PIL import Image
import cv2
from ultralytics import YOLO
import tempfile
import os

st.set_page_config(page_title="Aerial Drone/Bird Detector", page_icon="🚁", layout="wide")

st.title("🚁 Aerial Object Detection - Birds vs Drones")

st.sidebar.header("⚙️ Settings")
confidence_threshold = st.sidebar.slider("Detection Confidence", 0.0, 1.0, 0.25, 0.05)

@st.cache_resource
def load_model():
    try:
        model = YOLO('best.pt')
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.error("Make sure 'best.pt' is in the same folder as app.py")
        return None

with st.spinner("🔄 Loading YOLOv8 model..."):
    model = load_model()

if model:
    st.sidebar.success("✅ Model loaded successfully")
else:
    st.stop()

uploaded_file = st.file_uploader("📤 Upload an aerial image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📷 Original Image")
        st.image(image, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Detection Results")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        
        with st.spinner("🔍 Detecting objects..."):
            results = model.predict(
                source=tmp_path,
                conf=confidence_threshold,
                imgsz=640,
                device='cpu',
                verbose=False
            )
        
        result_img = results[0].plot()
        result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        
        st.image(result_img_rgb, use_container_width=True)
        
        boxes = results[0].boxes
        
        if len(boxes) > 0:
            st.success(f"✅ Detected **{len(boxes)}** object(s)")
            
            st.markdown("---")
            st.markdown("#### Detection Details:")
            
            for idx, box in enumerate(boxes):
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = '🐦 Bird' if cls == 0 else '🚁 Drone'
                
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.write(f"**Object {idx+1}:** {label}")
                with col_b:
                    st.write(f"{conf:.1%}")
                
                st.progress(conf)
        else:
            st.warning("⚠️ No objects detected. Try:")
            st.write("- Lowering confidence threshold (sidebar)")
            st.write("- Using a clearer image")
        
        os.unlink(tmp_path)

else:
    st.info("👆 **Upload an image to start detection**")
    
    st.markdown("---")
    st.markdown("### 📖 Instructions:")
    st.markdown("""
    1. Upload an aerial image containing birds or drones
    2. Adjust confidence threshold in sidebar (lower = more detections)
    3. View detected objects with bounding boxes
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Model Performance:")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("mAP@0.5", "74.6%")
    col2.metric("Precision", "77.6%")
    col3.metric("Recall", "69.2%")
    
    st.markdown("---")
    st.caption("YOLOv8n model trained on 3,319 aerial images")

st.markdown("---")
st.markdown(
    "<div style='text-align: center'><p>🎓 Aerial Detection Project | Built with Streamlit & YOLOv8</p></div>",
    unsafe_allow_html=True
)