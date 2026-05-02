from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Classes
class_names = [
    "cordana",
    "healthy",
    "others",
    "pestalotiopsis",
    "sigatoka"
]

# Treatments
treatments = {
    "healthy": "Leaf is healthy. Maintain irrigation and proper fertilizer.",
    "cordana": "Remove infected leaves and spray fungicide.",
    "pestalotiopsis": "Prune affected leaves and apply copper fungicide.",
    "sigatoka": "Remove infected leaves and spray fungicide regularly.",
    "others": "Please upload proper banana leaf image."
}

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 5)

checkpoint = torch.load("best_model.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# Home
@app.route("/")
def home():
    return render_template("home.html")

# Detect page
@app.route("/detect")
def detect():
    return render_template("detect.html")

# Predict
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    image = Image.open(filepath).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probs, 1)

    pred_class = class_names[predicted.item()]
    conf = round(confidence.item()*100, 2)

    treatment = treatments[pred_class]

    return render_template(
        "output.html",
        image_path=filepath,
        prediction=pred_class,
        confidence=conf,
        treatment=treatment
    )

if __name__ == "__main__":
    app.run(debug=True)