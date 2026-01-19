import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import openpyxl

# Set up Excel file path
excel_file_path = r'Attendance.xlsx'

# Initialize Excel file if it doesn't exist
if not os.path.exists(excel_file_path):
    os.makedirs(os.path.dirname(excel_file_path), exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    
    # Add header and name columns
    ws.append(["Name", "Present (Scans)", "Absent"])
    for name in classNames:
        if name.upper() not in [cell.value for cell in(ws[1:ws.max_row])]:
            ws.append([name.upper(), 0, 0])
    
    wb.save(excel_file_path)
    print(f"Excel file created at {excel_file_path}.")

# Start attendance process
marked_present = {}  # Dictionary to track attendance counts per student

start_input = input("Enter 'start' to begin attendance: ").strip().lower()
if start_input != "start":
    print("Attendance process not started. Exiting...")
    exit()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Unable to access the webcam.")
    exit()

# Set up scanning parameters
total_time = 90  # Total time in seconds (90 sec for testing purposes)
scan_interval = 10  # Scan every 10 seconds
max_scans = int(total_time / scan_interval)  # Calculate total scans needed

print(f"Webcam will be scanned every {scan_interval} seconds for a total of {max_scans} scans.")

# Track attendance in a dictionary (key: student name, value: attendance count)
attendance_dict = {}

# Initialize variables to track the number of scans
current_scan = 0

while current_scan < max_scans:
    try:
        success, img = cap.read()
        if not success:
            print("Error: Unable to capture video from webcam.")
            break
        
        # Resize and convert color space for faster processing
        imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
        
        # Detect faces in the current frame
        faces_cur_frame = face_recognition.face_locations(imgS)
        encodes_cur_frame = face_recognition.face_encodings(imgS, faces_cur_frame)

        # Track attendance for this scan
        for encode_face, face_loc in zip(encodes_cur_frame, faces_cur_frame):
            matches = face_recognition.compare_faces(encodeListKnown, encode_face)
            face_dis = face_recognition.face_distance(encodeListKnown, encode_face)

            match_index = np.argmin(face_dis)
            
            if matches[match_index]:
                name = classNames[match_index].upper()
                
                # Update attendance count for each scan
                if name not in attendance_dict:
                    attendance_dict[name] = 1
                else:
                    attendance_dict[name] += 1

        current_scan += 1
        print(f"Scan {current_scan}/{max_scans} completed.")

    except KeyboardInterrupt:
        print("Attendance process stopped early. Exiting...")
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()

print("\nFinal attendance counts after all scans:")
for name, count in attendance_dict.items():
    print(f"{name}: {count} out of {max_scans} scans")

# Update Excel file with final attendance status
wb = load_workbook(excel_file_path)
ws = wb.active

for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
    name = row[0].value
    present_count = row[1].value
    
    # Determine if the student is present based on attendance_dict
    final_present = 1 if (attendance_dict.get(name, 0) >= 6) else 0
    
    # Update "Present" and "Absent" counts in Excel
    row[1].value = final_present
    row[2].value = 1 - final_present

wb.save(excel_file_path)
wb.close()

print(f"\nFinal attendance summary saved to {excel_file_path}.")
