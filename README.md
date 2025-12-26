# 📄 Document Scanner using OpenCV (CamScanner-like)

A Computer Vision project that detects a document in an image, extracts it using perspective transformation, and enhances its readability — similar to popular apps like **CamScanner**.

---

## 🔍 Overview

This project uses **Python and OpenCV** to automatically:
- Detect the edges of a document
- Identify its four corners
- Apply a perspective (top-down) transformation
- Enhance the document using thresholding

It works even if the document is **tilted, rotated, or skewed**.

---

## ✨ Features

- Automatic document edge detection
- Contour-based corner detection
- Perspective correction (bird’s-eye view)
- Scanner-style black & white output
- Robust to rotation and skew

---

## 🧠 Concepts Used

- Image preprocessing (Grayscale, Gaussian Blur)
- Edge detection (Canny)
- Contour detection & approximation
- Corner point ordering
- Perspective transformation
- Image thresholding

---

## 🛠️ Tech Stack

- **Python**
- **OpenCV**
- **NumPy**

```

## 📂 Project Structure

CV-Document-Scanner/
│
├── Scanner.py # Main script
├── image.png # Input image
├── README.md
└── requirements.txt

```

## 🚀 How It Works

1. Load the input image  
2. Convert to grayscale and apply blur  
3. Detect edges using Canny  
4. Find contours and select the largest 4-point contour  
5. Order the document corners correctly  
6. Apply perspective transformation  
7. Apply thresholding for a scanned effect  

---

## ▶️ How to Run
```
Change the path depends on your device
pip install -r requirements.txt
python Scanner.py
```
