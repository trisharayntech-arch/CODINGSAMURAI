import cv2
import numpy as np
from tensorflow.keras.models import load_model

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = load_model(os.path.join(BASE_DIR, "facialemotionmodel.keras"))

haar_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(haar_file)

print(haar_file)
print(face_cascade.empty())

def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

webcam = cv2.VideoCapture(0)

labels = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise"
}

while True:
    ret, im = webcam.read()

    if not ret:
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    try:
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (p, q, r, s) in faces:
            image = gray[q:q+s, p:p+r]
            image = cv2.resize(image, (48, 48))

            img = extract_features(image)

            pred = model.predict(img, verbose=0)
            prediction_label = labels[pred.argmax()]

            cv2.rectangle(im, (p, q), (p+r, q+s), (255, 0, 0), 2)

            cv2.putText(
                im,
                prediction_label,
                (p, q-10),
                cv2.FONT_HERSHEY_COMPLEX_SMALL,
                2,
                (0, 0, 255),
                2
            )

        cv2.imshow("Output", im)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except cv2.error:
        pass

webcam.release()
cv2.destroyAllWindows()