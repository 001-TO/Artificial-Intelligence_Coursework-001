# ------------------------------------------------------------------
#   Group number : B24
#   Student ID   : 100426221
#   Partner IDs  : 100487430, 100476024.
# ------------------------------------------------------------------

from pathlib import Path #Handles folders and file names.
import urllib.request #Allows for the download of the hand model if it is missing.
import pandas as pd #Builds table and writes CSV.
import mediapipe as mp #Loads images and runs model.
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

#Downloads the mediapipe hand detector file if it is missing and does nothing
#if it is already downloaded.
MODEL_PATH = Path("hand_landmarker.task")
if not MODEL_PATH.exists():
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    
    
#Loads model and looks for a hand and ignores any detection with confidence
#below 0.5.
landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
)

rows = []  #Starts empty and each pass of the loop handles one image and then appends one row.
for image_path in sorted(Path("data").glob("*/*")):  #Means every file one folder deep in 'data'.
    label = image_path.parent.name  # 'A' .. 'Z'
    image = mp.Image.create_from_file(str(image_path))
    result = landmarker.detect(image)

    coords = [0.0] * 63  #This turns the hand into 63 numbers and starts from 0 which is no hand detected.
    detected = 0
    if result.hand_landmarks:
        detected = 1 #If a hand is detected.
        coords = [
            value
            for lm in result.hand_landmarks[0]
            for value in (lm.x, lm.y, lm.z)
        ]

    #this names the columns
    row = {"filename": image_path.name, "label": label, "detected": detected}
    for i, value in enumerate(coords):
        landmark, axis = divmod(i, 3)  #splits flat index into a landmark number and an axis
        row[f"{'xyz'[axis]}{landmark}"] = value
    rows.append(row)  #stores the photo

pd.DataFrame(rows).to_csv("hand_features.csv", index=False)  #stores the table in hand_features.csv
landmarker.close() #releases the model