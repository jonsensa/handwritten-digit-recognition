Handwritten Character Recognition (Digits + Letters)

This project is a handwritten character recognition system built with Python. It supports two recognition tasks: handwritten digits (0–9) using the MNIST dataset, and handwritten letters (A–Z) using the EMNIST Letters dataset. The system compares a deep learning approach (CNN) with a traditional machine learning baseline (Logistic Regression) for both tasks. A Streamlit-based GUI is included so users can upload an image and see the predicted character and confidence.

What the system includes

Digits recognition (0–9): CNN model and Logistic Regression baseline
Letters recognition (A–Z): CNN model and Logistic Regression baseline (with HOG features)

Preprocessing to improve real-world input (cropping/centering, normalization, optional auto-orientation for letters CNN)

Streamlit GUI with task selection and model selection

Project files
app.py: Streamlit GUI for uploading images, selecting task/model, and displaying predictions

main.py: Trains the digits CNN and digits Logistic Regression baseline and saves the trained models

training/train_letters_cnn.py: Trains the letters CNN model and saves the trained model and class metadata

training/train_letters_logreg.py: Trains the letters Logistic Regression baseline using HOG features and saves the trained model

preprocess.py: Shared preprocessing utilities used by training scripts and the GUI

models/: Folder where trained models are saved at runtime (ignored by git)

How to run: 

Install the required Python packages listed in requirements.txt.

Train the digits models by running main.py. This generates the digits CNN and digits Logistic Regression models in the models folder.

Train the letters models by running training/train_letters_cnn.py and training/train_letters_logreg.py. This generates the letters CNN model, letters Logistic Regression model, and a metadata file mapping output indices to letters.

Start the GUI by running the Streamlit app file (app.py). In the UI, choose whether you want to recognize digits or letters, then choose CNN or Logistic Regression, upload an image, and view the prediction and confidence.

Important note about the models folder
The models folder is ignored in git, so trained model files are not pushed to GitHub. When someone clones the repository, they must train the models locally using the training scripts before running the GUI.

In short:
Install dependencies from requirements.txt.
Train digits models by running main.py.
Train letters models by running training/train_letters_cnn.py and training/train_letters_logreg.py.
Start the GUI by running Streamlit with app.py.