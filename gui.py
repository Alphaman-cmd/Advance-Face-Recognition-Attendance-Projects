import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
from openpyxl import Workbook, load_workbook
import threading

class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1200x800")
        
        # Variables
        self.is_running = False
        self.marked_present = set()
        self.encodeListKnown = []
        self.classNames = []
        
        # Initialize components
        self.create_widgets()
        self.load_known_faces()
        
    def create_widgets(self):
        # Video Frame
        self.video_frame = ttk.LabelFrame(self.root, text="Camera Feed")
        self.video_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        self.video_label = ttk.Label(self.video_frame)
        self.video_label.pack(pady=5, padx=5, fill=tk.BOTH, expand=True)
        
        # Control Panel
        control_frame = ttk.Frame(self.root)
        control_frame.pack(pady=10, fill=tk.X)
        
        self.btn_start = ttk.Button(control_frame, text="Start Attendance", command=self.start_attendance)
        self.btn_start.pack(side=tk.LEFT, padx=5)
        
        self.btn_stop = ttk.Button(control_frame, text="Stop", command=self.stop_attendance, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5)
        
        self.btn_exit = ttk.Button(control_frame, text="Exit", command=self.on_exit)
        self.btn_exit.pack(side=tk.RIGHT, padx=5)
        
        # Log Console
        log_frame = ttk.LabelFrame(self.root, text="Attendance Log")
        log_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        self.log_text = tk.Text(log_frame, height=10, state=tk.DISABLED)
        self.log_text.pack(pady=5, padx=5, fill=tk.BOTH, expand=True)
        
        # Status Bar
        self.status_var = tk.StringVar()
        self.status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
    def log_message(self, message):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
        
    def update_status(self, message):
        self.status_var.set(message)
        self.root.update_idletasks()
        
    def load_known_faces(self):
        path = 'Training_images'
        if not os.path.exists(path):
            messagebox.showerror("Error", f"Directory '{path}' not found!")
            return
            
        images = []
        self.classNames = []
        
        for cl in os.listdir(path):
            curImg = cv2.imread(f'{path}/{cl}')
            if curImg is not None:
                images.append(curImg)
                self.classNames.append(os.path.splitext(cl)[0])
        
        if not images:
            messagebox.showerror("Error", "No valid images found in training directory!")
            return
        
        self.encodeListKnown = self.find_encodings(images)
        self.log_message(f"Loaded {len(self.classNames)} known faces")
        
    def find_encodings(self, images):
        encodeList = []
        for img in images:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            try:
                encode = face_recognition.face_encodings(img)[0]
                encodeList.append(encode)
            except IndexError:
                continue
        return encodeList
        
    def start_attendance(self):
        self.is_running = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.marked_present.clear()
        
        # Start webcam thread
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam")
            return
            
        self.thread = threading.Thread(target=self.process_video, daemon=True)
        self.thread.start()
        self.log_message("Attendance system started")
        
    def stop_attendance(self):
        self.is_running = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.mark_absentees()
        self.log_message("Attendance system stopped")
        
    def process_video(self):
        while self.is_running:
            success, img = self.cap.read()
            if not success:
                break
            
            imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
            imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
            
            facesCurFrame = face_recognition.face_locations(imgS)
            encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)
            
            for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
                matches = face_recognition.compare_faces(self.encodeListKnown, encodeFace)
                faceDis = face_recognition.face_distance(self.encodeListKnown, encodeFace)
                
                if len(faceDis) == 0:
                    continue
                
                matchIndex = np.argmin(faceDis)
                
                if matches[matchIndex]:
                    name = self.classNames[matchIndex].upper()
                    self.mark_attendance(name)
                    
                    y1, x2, y2, x1 = faceLoc
                    y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
                    cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            
            # Convert image for Tkinter
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            
            # Update GUI
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
            
        self.cap.release()
        
    def mark_attendance(self, name):
        if name in self.marked_present:
            return
            
        excel_file_path = r'C:\path\to\your\Attendance.xlsx'
        try:
            wb = load_workbook(excel_file_path)
            ws = wb.active
            
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=False):
                if row[0].value == name:
                    row[1].value += 1
                    self.marked_present.add(name)
                    self.log_message(f"{name} marked present (Total: {row[1].value})")
                    break
            
            wb.save(excel_file_path)
            wb.close()
        except Exception as e:
            self.log_message(f"Error updating attendance: {str(e)}")
        
    def mark_absentees(self):
        excel_file_path = r'C:\path\to\your\Attendance.xlsx'
        try:
            wb = load_workbook(excel_file_path)
            ws = wb.active
            
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=False):
                if row[0].value not in self.marked_present:
                    row[2].value += 1
                    self.log_message(f"{row[0].value} marked absent (Total: {row[2].value})")
            
            wb.save(excel_file_path)
            wb.close()
        except Exception as e:
            self.log_message(f"Error marking absentees: {str(e)}")
        
    def on_exit(self):
        if self.is_running:
            self.stop_attendance()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = AttendanceApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_exit)
    root.mainloop()