# 🖼️ CNN Image Classification with Flask & PyTorch  

A simple **Convolutional Neural Network (CNN)** image classifier built with **Python, PyTorch, and Flask**.  
The model is trained on the **CIFAR-10 dataset** (10 classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck)  
and served through a REST API for predictions.  

---

## 🚀 Features
- CNN model built with **PyTorch**  
- Trained on CIFAR-10 dataset  
- REST API built with **Flask**  
- Supports image file upload for prediction  
- Tested with **Postman**  

---

## 📂 Project Structure
CNN-Image-Classification/
│── app.py # Flask API for predictions
│── train.py # Train CNN model on CIFAR-10
│── requirements.txt # Dependencies
│── README.md # Documentation
│── model/
│ └── cnn_model.pth # Saved trained model
│── test_images/
├── cat.jpg
├── dog.jpg
├── car.jpg
├── plane.jpg
└── frog.jpg

yaml

---

## ⚙️ Installation

Clone the repo:
```bash
git clone https://github.com/poojabheem/CNN-Image-Classification.git
cd CNN-Image-Classification
Create and activate a virtual environment:

bash
Copy code
python -m venv venv
venv\Scripts\activate   # Windows
# OR
source venv/bin/activate  # Mac/Linux
Install dependencies:

bash
Copy code
pip install -r requirements.txt
🏋️ Train the Model
Run:

bash
Copy code
python train.py
This will train the CNN for a few epochs and save the model at:

bash
model/cnn_model.pth
▶️ Run the API
Start the Flask server:

bash
python app.py
Server will run at:

cpp
http://127.0.0.1:5000/
📬 Testing with Postman
Open Postman.

Create a new request:

Method: POST

URL: http://127.0.0.1:5000/predict

Go to Body → form-data.

Key = file

Type = File

Value = upload an image (e.g., cat.jpg from test_images/).

Click Send.

✅ Example Response
json
{
  "prediction": "cat"
}
📊 Classes Supported
plane ✈️

car 🚗

bird 🐦

cat 🐱

deer 🦌

dog 🐶

frog 🐸

horse 🐴

ship 🚢

truck 🚛