# 🐔 Automated Poultry Flock Counting & Monitoring System (YOLOv8 Computer Vision)

An end-to-end **Computer Vision & Agri-Tech AI** solution developed and deployed on real-world free-range poultry farm footage (*Shree Pure Organics*) to automate livestock counting and activity tracking.

## 🎯 Problem Statement
Manual counting of free-range poultry across multiple shed compartments is time-consuming and prone to human error. Additionally, native birds blend into natural soil backgrounds, making standard low-resolution detection inaccurate.

## 🛠️ Technical Solution & Model Optimization
* **Model Architecture:** Upgraded from YOLOv8-Nano to **YOLOv8-Medium (`yolov8m.pt`)** for superior feature extraction on camouflaged birds.
* **High-Resolution Inference:** Configured `imgsz=1280` and tuned confidence/IoU thresholds (`conf=0.15`, `iou=0.45`) to detect distant and overlapping birds accurately.
* **Multi-Compartment Aggregation:** Built an automated pipeline that processes multi-angle compartment videos (`COMP1`, `COMP2`, `COMP3`) and computes 95th-percentile frame counts to prevent occlusion undercounting.

## 🚀 Tech Stack
* **Language:** Python
* **Computer Vision:** Ultralytics YOLOv8, OpenCV, NumPy
* **Environment:** Google Colab (T4 GPU) & Google Drive Integration

**Developed by Somnath Gadekar** *(Certified AI & Machine Learning Engineer)*
