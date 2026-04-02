<p align="center">
  <img src="thumbnail13.png" width="800">
</p>

# 🌿 Plant Leaf Disease Detection using CNN

## 📌 Project Overview
This project implements a **Deep Learning based Plant Leaf Disease Detection system** using a **Convolutional Neural Network (CNN)**.  
The model is trained to classify plant leaf diseases from images using the **PlantVillage dataset**.

The system can predict diseases from crops such as:

- Apple
- Corn (Maize)
- Grape
- Potato
- Tomato

It detects **25 different plant disease classes** and identifies whether a plant leaf is healthy or infected.

---

## 🧠 Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Tkinter (GUI)
- CNN (Convolutional Neural Network)


---

## ⚙️ Model Architecture

The CNN model includes:

- Multiple **Convolutional Layers**
- **MaxPooling Layers**
- **Batch Normalization**
- **Dropout for regularization**
- **Fully Connected Dense Layers**
- **Softmax output layer**

Input Image Size:
```
128 x 128 x 3
```

Output:
```
25 plant disease classes
```

---

## 📊 Dataset

The model is trained using the **PlantVillage Dataset**, which contains thousands of labeled plant leaf images.

Dataset Classes include:

- Apple Scab
- Apple Black Rot
- Cedar Apple Rust
- Corn Gray Leaf Spot
- Grape Black Rot
- Potato Early Blight
- Tomato Bacterial Spot
- Tomato Yellow Leaf Curl Virus
- Tomato Mosaic Virus

and more.

---

## 🚀 How to Run the Project

### 1️⃣ Clone the repository

```
git clone https://github.com/selvan-01/Plant-Leaf-Disease-Detection-CNN.git

```

---

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Train the Model

```
python Cnn_train_fin.py
```

This will train the CNN model and save:

```
model1.json
model1.h5
```

---

### 4️⃣ Test the Model

```
python predict.py
```

---

### 5️⃣ Run the GUI Application

```
python predict_GUI.py
```

A GUI window will open where you can:

- Browse a leaf image
- Predict the disease

---

## 📸 Example Output

The system predicts the plant disease from the uploaded leaf image and displays the result.

Example:

```
Predicted Disease: Tomato___Early_blight
```

---

## 🎯 Future Improvements

- Add **Mobile App Integration**
- Deploy using **Flask / Streamlit**
- Improve accuracy using **Transfer Learning**
- Deploy model to **Cloud**

---


## 🔗 Links

- 💼 [LinkedIn](https://www.linkedin.com/in/senthamil45)
- 🌍 [Portfolio](https://senthamill.vercel.app/)
- 💻 [GitHub](https://github.com/selvan-01/Plant-Leaf-Disease-Detection-CNN.git)

## 👨‍💻 Author

**S. Senthamil Selvan**

- AI & Data Analytics Enthusiast
- Computer Science Engineering Student

---

⭐ If you like this project, give it a star on GitHub!
