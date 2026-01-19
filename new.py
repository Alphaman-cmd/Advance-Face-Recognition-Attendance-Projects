
#this code works with the following code in main.py:
import cv2
import numpy as np
import face_recognition 
import os
from datetime import datetime
from openpyxl import Workbook, load_workbook

# Set the path to the directory containing training images
path = 'Training_images'
images = []
classNames = []

# Specify the path where the Excel file will be stored
excel_file_path = r'C:\path\to\your\Attendance.xlsx'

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

# Initialize Excel File
if not os.path.exists(excel_file_path):
    os.makedirs(os.path.dirname(excel_file_path), exist_ok=True)  # Ensure the directory exists
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    ws.append(["Name", "Present", "Absent"])   
    for name in classNames:
        ws.append([name.upper(), 0, 0])   
    wb.save(excel_file_path)
    print(f"Created new attendance file at {excel_file_path}.")


def markAttendance(name, marked_present):
    """Marks attendance in the Excel file for a recognized person."""
    if name in marked_present:
        print(f"Attendance for {name} is already recorded for this session.")
        return

    wb = load_workbook(excel_file_path)
    ws = wb.active

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=False):
        if row[0].value == name:
            row[1].value += 1   
            print(f"{name} is marked present. Present count: {row[1].value}")
            marked_present.add(name)   
            break

    wb.save(excel_file_path)
    wb.close()


# Encode known faces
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


encodeListKnown = findEncodings(images)
if len(encodeListKnown) == 0:
    print("Error: No faces were encoded. Check your training images.")
    exit()

print('Encoding complete.')

# Track attendance for the session
marked_present = set()

# Start Attendance Process
start_input = input("Enter 'start' to begin attendance: ").strip().lower()
if start_input != "start":
    print("Attendance process not started. Exiting...")
    exit()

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
            markAttendance(name, marked_present)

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

# Mark absentees
wb = load_workbook(excel_file_path)
ws = wb.active

for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=False):
    if row[0].value not in marked_present:  # If the name is not in the present list
        row[2].value += 1  # Increment "Absent" count

wb.save(excel_file_path)
wb.close()

print(f"Attendance process complete. Check the file at {excel_file_path} for details.")
