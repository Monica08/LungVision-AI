from flask import Flask, render_template, request, redirect, session
import os
import numpy as np
import cv2
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = "static/uploads"
REPORT_FOLDER = "static/reports"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# Load model
model = load_model("model.h5", compile=False)
print("✅ Model loaded")


# ---------------- HEATMAP ----------------
def generate_heatmap(img_array):
    last_conv_layer = model.get_layer("conv5_block2_out")

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_output = conv_output[0]

    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap.numpy(), 0)
    heatmap /= (np.max(heatmap) + 1e-8)

    return heatmap


def save_heatmap(img_path, heatmap):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))

    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.where(heatmap > 0.4, heatmap, 0)

    heatmap = heatmap / (np.max(heatmap) + 1e-8)
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    output = cv2.addWeighted(img, 0.4, heatmap, 0.8, 0)

    filename = "heatmap_" + os.path.basename(img_path)
    path = os.path.join(UPLOAD_FOLDER, filename)

    cv2.imwrite(path, output)

    return path


# ---------------- PDF ----------------
def generate_pdf(name, result, confidence, original_path, heatmap_path=None):
    path = os.path.join(REPORT_FOLDER, "report.pdf")

    doc = SimpleDocTemplate(path)
    styles = getSampleStyleSheet()

    content = []

    # LOGO + TITLE
    content.append(Image("static/logo.png", width=60, height=60))
    content.append(Spacer(1, 5))

    content.append(Paragraph("<b><font size=16>MediVisionAI</font></b>", styles['Title']))
    content.append(Paragraph("<font size=10>AI Medical Imaging System</font>", styles['Normal']))
    content.append(Spacer(1, 10))

    content.append(Paragraph("<b>Medical Diagnostic Report</b>", styles['Heading2']))
    content.append(Spacer(1, 10))

    content.append(Paragraph(f"<b>Patient Name:</b> {name}", styles['Normal']))
    content.append(Paragraph(f"<b>Diagnosis:</b> {result}", styles['Normal']))
    content.append(Paragraph(f"<b>Confidence:</b> {confidence}%", styles['Normal']))
    content.append(Spacer(1, 10))

    content.append(Image(original_path, width=180, height=180))
    content.append(Spacer(1, 10))

    if heatmap_path:
        content.append(Image(heatmap_path, width=180, height=180))
        content.append(Spacer(1, 10))

    content.append(Paragraph(
        "Consult a qualified medical professional for further diagnosis.",
        styles['Normal']
    ))

    doc.build(content)

    return "reports/report.pdf"


# ---------------- ROUTES ----------------
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == "POST":
        if request.form['username']=="admin" and request.form['password']=="123":
            session['user']="admin"
            return redirect('/')
    return render_template("login.html")


@app.route('/logout')
def logout():
    session.pop('user',None)
    return redirect('/login')


@app.route('/')
def dashboard():
    if 'user' not in session:
        return redirect('/login')
    return render_template("index.html")


@app.route('/about')
def about():
    return render_template("about.html")


# ---------------- ANALYZE ----------------
@app.route('/analyze', methods=['GET','POST'])
def analyze():
    if 'user' not in session:
        return redirect('/login')

    if request.method == "POST":
        name = request.form['patient_name']
        file = request.files['file']

        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        img = image.load_img(filepath, target_size=(224,224))
        arr = image.img_to_array(img)/255.0
        arr = np.expand_dims(arr, axis=0)

        pred = float(model.predict(arr)[0][0])
        print("Prediction:", pred)

        # 🔥 THRESHOLD FIX
        if pred > 0.3:
            result = "PNEUMONIA"
            confidence = round(pred * 100, 2)
        else:
            result = "NORMAL"
            confidence = round((1 - pred) * 100, 2)

        heatmap_file = None
        heatmap_path = None

        if result == "PNEUMONIA":
            heatmap = generate_heatmap(arr)
            heatmap_path = save_heatmap(filepath, heatmap)
            heatmap_file = os.path.basename(heatmap_path)

        pdf_file = generate_pdf(name, result, confidence, filepath, heatmap_path)

        return render_template(
            "analyze.html",
            result=result,
            confidence=confidence,
            image=file.filename,
            heatmap=heatmap_file,
            pdf=pdf_file
        )

    return render_template("analyze.html")


if __name__ == "__main__":
    app.run(debug=True)