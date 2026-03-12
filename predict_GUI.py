"""
Project: Plant Leaf Disease Detection using CNN
GUI: Tkinter
Model: Keras (.json + .h5)

This program allows the user to:
1. Browse a leaf image
2. Send the image to a trained CNN model
3. Predict the disease present in the leaf
4. Display the result in the GUI
"""

# ===============================
# Import Required Libraries
# ===============================

import tkinter as tk                     # GUI library
from tkinter import filedialog           # For opening file browser
import numpy as np                       # Numerical operations
from keras.preprocessing import image    # Image preprocessing
from keras.models import model_from_json # Load model architecture


# ===============================
# Create Main GUI Window
# ===============================

win = tk.Tk()
win.title("Leaf Disease Detection using CNN")
win.geometry("550x250")


# ===============================
# Label to Display Prediction
# ===============================

result_label = tk.Label(win, text="", fg="black", font=("Arial", 14))
result_label.pack(pady=10)


# ===============================
# Function: Load Model and Predict
# ===============================

def predict_disease():

    try:

        # -----------------------------------
        # Load the trained CNN model
        # -----------------------------------

        json_file = open("model1.json", "r")
        loaded_model_json = json_file.read()
        json_file.close()

        loaded_model = model_from_json(loaded_model_json)

        # Load trained weights
        loaded_model.load_weights("model1.h5")


        # -----------------------------------
        # Class Labels (PlantVillage Dataset)
        # -----------------------------------

        labels = [
            "Apple___Apple_scab",
            "Apple___Black_rot",
            "Apple___Cedar_apple_rust",
            "Apple___Healthy",

            "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
            "Corn_(maize)___Common_rust_",
            "Corn_(maize)___Healthy",
            "Corn_(maize)___Northern_Leaf_Blight",

            "Grape___Black_rot",
            "Grape___Esca_(Black_Measles)",
            "Grape___Healthy",
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",

            "Potato___Early_blight",
            "Potato___Healthy",
            "Potato___Late_blight",

            "Tomato___Bacterial_spot",
            "Tomato___Early_blight",
            "Tomato___Healthy",
            "Tomato___Late_blight",
            "Tomato___Leaf_Mold",
            "Tomato___Septoria_leaf_spot",
            "Tomato___Spider_mites Two-spotted_spider_mite",
            "Tomato___Target_Spot",
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
            "Tomato___Tomato_mosaic_virus"
        ]


        # -----------------------------------
        # Open File Dialog to Select Image
        # -----------------------------------

        file_path = filedialog.askopenfilename()


        # -----------------------------------
        # Image Preprocessing
        # -----------------------------------

        test_image = image.load_img(file_path, target_size=(128, 128))
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)


        # -----------------------------------
        # Predict Disease
        # -----------------------------------

        prediction = loaded_model.predict(test_image)

        predicted_class = labels[prediction.argmax()]


        # -----------------------------------
        # Display Result in GUI
        # -----------------------------------

        result_label.configure(text=predicted_class)


    except IOError:
        print("Error loading file")


# ===============================
# Title Label
# ===============================

title_label = tk.Label(
    win,
    text="GUI for Leaf Disease Detection",
    fg="blue",
    font=("Arial", 16)
)

title_label.pack(pady=10)


# ===============================
# Browse Image Button
# ===============================

browse_button = tk.Button(
    win,
    text="Browse Image",
    width=25,
    height=2,
    fg="white",
    bg="green",
    command=predict_disease
)

browse_button.pack(pady=20)


# ===============================
# Keyboard Shortcut
# ===============================

win.bind("<Return>", lambda event: predict_disease())


# ===============================
# Run the Application
# ===============================

win.mainloop()



