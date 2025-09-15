# app.py - Flask API for CNN Image Classification
from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# CNN model (same as in train.py)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Load trained model
model = SimpleCNN()
model.load_state_dict(torch.load("model/cnn_model.pth"))
model.eval()

# Flask app
app = Flask(__name__)

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# CIFAR-10 class names
classes = ['plane','car','bird','cat','deer','dog','frog','horse','ship','truck']

@app.route("/")
def home():
    return "✅ CNN Image Classifier API is running! Use POST /predict."

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})
    file = request.files["file"]
    image = Image.open(file.stream).convert("RGB")
    image = transform(image).unsqueeze(0)

    outputs = model(image)
    _, predicted = torch.max(outputs, 1)
    label = classes[predicted.item()]
    return jsonify({"prediction": label})

if __name__ == "__main__":
    app.run(debug=True)
