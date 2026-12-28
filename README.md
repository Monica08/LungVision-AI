
# 🫁 LungVision AI – AI-Powered Pneumonia Detection

LungVision AI is an intelligent deep learning-based web application designed to analyze chest X-ray images and identify pneumonia. It provides automated image analysis, visual explanations, and downloadable PDF reports through a user-friendly interface.

---

## ✨ Key Features

- 🔬 **Automated X-ray Analysis** – Analyze chest X-ray images using deep learning.
- 🫁 **Pneumonia Classification** – Identify images as Normal or Pneumonia.
- 🔥 **Visual Explanation** – Highlight important image regions using Grad-CAM heatmaps.
- 📑 **PDF Report** – Generate downloadable analysis reports.
- 👤 **Patient Information** – Enter patient name, age, and gender.
- 💻 **Simple Interface** – Easy-to-use web application.

---

## 🛠️ Technologies Used

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Flask (Python) |
| Deep Learning | TensorFlow / Keras |
| Image Processing | OpenCV |
| PDF Generation | ReportLab |

---

## 🔄 Application Workflow

```text
       👤 User Login
             |
             ▼
    📤 Upload Chest X-ray
             |
             ▼
      🤖 AI Model Analysis
             |
             ▼
    🫁 Pneumonia Classification
             |
       ┌─────┴─────┐
       ▼           ▼
    Normal     Pneumonia
       |           |
       └─────┬─────┘
             ▼
      🔥 Grad-CAM Heatmap
             |
             ▼
       📄 Generate PDF
             |
             ▼
      📥 Download Report
```

---

## 📂 Project Structure

```text
LungVision-AI/
│
├── app.py
│
├── templates/
│
├── static/
│
└── README.md
```

---

## ⚙️ Setup and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/LungVision-AI.git
```

### 2. Navigate to the Project

```bash
cd LungVision-AI
```

### 3. Install Required Dependencies

```bash
pip install flask tensorflow opencv-python numpy reportlab
```

### 4. Add the Trained Model

Place your trained `model.h5` file in the project folder.

### 5. Start the Application

```bash
python app.py
```

### 6. Access the Application

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 🧠 Deep Learning Model

- **Model Architecture:** Convolutional Neural Network (CNN).
- **Classification Type:** Binary Classification.
- **Output Classes:** Normal and Pneumonia.
- **Prediction Method:** Threshold-Based Prediction.
- **Visualization:** Gradient-weighted Class Activation Mapping (Grad-CAM).

---

## 📦 Project Requirements

The following files are not included in the GitHub repository due to file size limitations:

- `model.h5` – Trained deep learning model.
- Dataset used for model training and testing.

Download or provide the trained model and place it in the project directory before running the application.

---

## ⚕️ Disclaimer

This project is developed for educational purposes only. Its predictions are not intended to replace professional medical examination, diagnosis, or treatment.


---

## 🚀 Future Enhancements

- 📈 Improve model accuracy.
- 🩺 Extend detection to additional diseases.
- 📱 Develop a mobile application.
- 🎨 Improve user interface and user experience.

---

<p align="center">
  <b>🫁 LungVision AI</b><br>
  AI-Powered Medical Image Analysis
</p>
