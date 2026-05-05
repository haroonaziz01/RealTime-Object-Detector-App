# 🔍 AI-Based Object Detector (YOLOv8 & Streamlit)

A real-time computer vision web application that detects objects using the **YOLOv8** model. This app supports live camera streaming, video file processing, and static image analysis.

---

## 🌟 Key Features
- **Live Detection:** Real-time object detection via webcam using WebRTC.
- **Video Processing:** Upload and analyze recorded videos (MP4, AVI, MOV).
- **Image Analysis:** Static image object detection with instant results.
- **Customizable Confidence:** Real-time slider to adjust the model's sensitivity.
- **Visual Color Coding:** 
    - 🟢 **Green**: Humans/People
    - 🔵 **Blue**: Vehicles (Cars, Trucks, Buses)
    - 🔴 **Red**: Other Objects

---

## 🛠️ Built With
- **Python**: Core programming.
- **Streamlit**: Web interface.
- **Ultralytics**: YOLOv8 deep learning model.
- **OpenCV**: Image and video processing.
- **Streamlit-WebRTC**: Real-time browser-based camera streaming.

---

## 📥 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com
cd YOUR_PROJECT_NAME
```

### 2. Install required libraries
Run the following command to install all necessary dependencies:
```bash
pip install streamlit ultralytics opencv-python streamlit-webrtc av numpy Pillow
```

### 3. Run the App
Launch the Streamlit server:
```bash
streamlit run app.py
```

---

## 📋 Usage Guide
1. **Choose Input Mode**: Open the sidebar and select between **Live Camera**, **Upload Video**, or **Upload Image**.
2. **Adjust Confidence**: Use the slider to set the threshold. A higher value (e.g., 0.70) reduces false positives but might miss objects; a lower value (e.g., 0.30) detects more objects but may include errors.
3. **Download Model**: On the first run, the app will automatically download the `yolov8n.pt` weight file from Ultralytics.

---

## 📂 Project Structure
```text
├── app.py              # Main application code
├── README.md           # Project documentation
└── yolov8n.pt          # YOLOv8 model weights (Auto-downloaded)
```

---

## 👤 Author
**Your Name**  
KHAWAJA MUHAMMAD HAROON
