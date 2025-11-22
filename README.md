# 🎭 Facial Emotion Recognition Using CNN

A deep learning model built with PyTorch to classify human facial emotions from images.
The model was trained on **50,000 images** and achieved:

* **Training Accuracy:** 84%
* **Validation Accuracy:** 85%

---

## 📌 Project Overview

This project uses a custom Convolutional Neural Network (CNN) to recognize emotions from human faces.
It covers:

* Dataset preprocessing
* Data augmentation
* Model architecture
* Training and validation loops
* Saving the best model weights
* Final accuracy results

---

## 🚀 Features

* End-to-end training pipeline using **PyTorch**
* Automatic model checkpointing
* GPU support (Google Colab)
* Data augmentation for improved generalization
* Supports inference on real-world images

---

## 📂 Project Structure

```  
│── notebook/
│   ├── face_recogntion.ipynb              
│── model/
│   ├── best_model.pth
│──dataset /
│   ├── dataset_link.txt                   
│── README.md
│── requirments.txt
```

---

## 🧠 Model Architecture

The model is a lightweight CNN with:

* **3.3M parameters**
* Several convolutional + ReLU + MaxPool layers
* Fully-connected classifier head
* Softmax output over emotion classes

Designed to be fast and efficient while maintaining strong accuracy.

---

## 📊 Training Results

| Metric                  | Accuracy |
| ----------------------- | -------- |
| **Training Accuracy**   | 84%      |
| **Validation Accuracy** | 85%      |

The model shows good generalization and balanced learning.

---

## 🖼️ Example Emotions

The model is trained to classify emotions such as:

* Happy
* Sad
* Angry
* Surprise
* Fear

(Adjust based on your actual dataset.)

---

## 🛠️ How to Use the Model

### **1. Load the model**

```python
import torch
from model import EmotionCNN

model = EmotionCNN()
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()
```

### **2. Run inference on an image**

```python
from PIL import Image
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor()
])

img = Image.open("your_image.jpg")
img = transform(img).unsqueeze(0)

with torch.no_grad():
    output = model(img)
    predicted = torch.argmax(output, dim=1)

print("Predicted emotion:", predicted.item())
```

---

## 📦 Dataset

The dataset consists of **50,000 facial images**, each labeled with an emotion.
Images were preprocessed using:

* Grayscale or RGB normalization
* Resizing
* Random horizontal flip
* Random crop (data augmentation)

---

## 💾 Saving & Loading Weights

The best weights were saved during training using:

```python
torch.save(model.state_dict(), "best_model.pth")
```

This file is included for easy reuse.

---

## 🧪 Future Improvements

* Add transfer learning (ResNet, MobileNet, EfficientNet)
* Improve accuracy above 90%
* Train on larger datasets
* Build a real-time webcam emotion detector

---

## 📜 License

This project is open-source under the MIT License.


