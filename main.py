import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Set the path to the directory containing training images
path = 'Training_images'
images = []
classNames = []

# List all images in the directory
if not os.path.exists(path):
    print(f"Error: Directory '{path}' does not exist.")
    exit()

myList = os.listdir(path)
print(f"Training images found: {myList}")

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    if curImg is None:
        print(f"Warning: Unable to load image {cl}. Skipping...")
        continue
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])
print(f"Class names: {classNames}")


def findEncodings(images):
    """Encodes faces from a list of images."""
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            encode = face_recognition.face_encodings(img)[0]
            encodeList.append(encode)
        except IndexError:
            print("Warning: No face detected in one of the training images. Skipping...")
            continue
    return encodeList


def markAttendance(name):
    """Marks attendance in 'Attendance.csv' for a recognized person."""
    try:
        # Check if the attendance file exists; create it if not
        if not os.path.exists('Attendance.csv'):
            with open('Attendance.csv', 'w') as f:
                f.write('Name,Time')  # Add header row

        with open('Attendance.csv', 'r+') as f:
            myDataList = f.readlines()
            nameList = [line.split(',')[0] for line in myDataList]

            # Log attendance if the name is not already present
            if name not in nameList:
                now = datetime.now()
                dtString = now.strftime('%H:%M:%S')
                f.write(f'\n{name},{dtString}')
                print(f"Attendance marked for {name}")
            else:
                print(f"{name} is already marked present.")
    except Exception as e:
        print(f"Error while handling the attendance file: {e}")


#### FOR CAPTURING SCREEN RATHER THAN WEBCAM
# def captureScreen(bbox=(300, 300, 690 + 300, 530 + 300)):
#     capScr = np.array(ImageGrab.grab(bbox))
#     capScr = cv2.cvtColor(capScr, cv2.COLOR_RGB2BGR)
#     return capScr

# Encode known faces
encodeListKnown = findEncodings(images)
if len(encodeListKnown) == 0:
    print("Error: No faces were encoded. Check your training images.")
    exit()

print('Encoding complete.')

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Unable to access the webcam.")
    exit()

while True:
    success, img = cap.read()
    if not success:
        print("Error: Unable to capture video from webcam.")
        break

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)  # Resize frame for faster processing
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    # Detect faces in the current frame and encode them
    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        # Compare detected face encodings with known encodings
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        # Find the best match
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4  # Scale back up

            # Draw bounding box and label
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

            # Mark attendance
            markAttendance(name)

    # Display the webcam feed
    cv2.imshow('Webcam', img)

    # Check for key press (Spacebar to stop)
    key = cv2.waitKey(1) & 0xFF
    if key == 32:  # Spacebar key code is 32
        print("Spacebar pressed. Exiting...")
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows() 