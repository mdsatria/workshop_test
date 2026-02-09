# Flask untuk web interface
import base64

# utility
import re

# Numpy untuk pemrosesan matriks
import numpy as np
from flask import Flask, render_template, request

# PIL untuk pengolahan image input
from PIL import Image
from tensorflow import keras

# TensorFlow dan tf.keras untuk AI
# from tensorflow.keras.models import load_model

# inisialisasi Flask app
app = Flask(__name__)

# Tentukan path weight dan model yang sudah ditrain
MODEL_PATH = "models/best_model.keras"
# Load model
model = keras.models.load_model(MODEL_PATH)
# Msg ke server, model berhasil di-load
print("Model loaded. Start serving...")


# decoding image dari base64 ke representasi png
def convertImage(imgData1):
    imgstr = re.search(b"base64,(.*)", imgData1).group(1)
    with open("output.png", "wb") as output:
        output.write(base64.b64decode(imgstr))


@app.route("/")
def index():
    # initModel()
    # render out pre-built HTML file di halaman index
    return render_template("index.html")


@app.route("/predict/", methods=["GET", "POST"])
def predict():
    # saat method dipanggil, angka yang digambar user akan dikonversi ke image. lakukan inference dengan model. kembalikan hasil klasifikasi
    # ambil raw data
    imgData = request.get_data()
    print("imgData :- ", type(imgData))
    # encode ke image format
    convertImage(imgData)
    # resize png dan convert ke grayscale
    n_size = 28
    x = np.array(Image.open("output.png").resize((n_size, n_size)).convert("L"))
    # image invert
    x = np.invert(x)
    # normalisasi nilai piksel
    x = x.astype(np.float32)
    x /= 255
    # reshape image ke dimensi yang dibutuhkan model
    x = x.reshape(1, -1)
    # prediksi
    predictions = model.predict(x, verbose=0)
    print(predictions)
    response = np.argmax(predictions, axis=1)
    response = str(response[0])
    return response


if __name__ == "__main__":
    # import serving package
    from waitress import serve

    # serve on port 8080
    serve(app, host="0.0.0.0", port=8080)
