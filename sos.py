import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
import time
import json
import csv
import threading
import requests
import geocoder
import numpy as np
import speech_recognition as sr
import sounddevice as sd
import cv2
import mediapipe as mp
import pyttsx3
from datetime import datetime
import customtkinter as ctk
from PIL import Image, ImageTk
import urllib.parse
from twilio.rest import Client
import folium
import webbrowser
from geopy.geocoders import Nominatim
import subprocess
import socket

# ===== CONFIGURATION =====
# Safety Parameters
SUSPICIOUS_PHRASES = ["help", "help me", "i'm scared", "sos", "stop", "leave me", "please stop", "danger"]
VOLUME_THRESHOLD = 0.5
BLINK_THRESHOLD = 0.25
CONSEC_FRAMES = 2
ALERT_DELAY = 5
PEOPLE_THRESHOLD = 3  # Alert when more than this number of people detected
SAFE_MODE_CHECK_INTERVAL = 30  # Seconds between safety checks

# File Paths
CSV_FILE = "sos_alerts.csv"
JSON_FILE = "sos_alerts.json"
CONTACTS_FILE = "emergency_contacts.json"
SETTINGS_FILE = "app_settings.json"

# Twilio Configuration
TWILIO_ACCOUNT_SID = "-"use yours"-"
TWILIO_AUTH_TOKEN = "-"use yours"-"
TWILIO_SENDING_NUMBER = ""

# YOLO Configuration
YOLO_PATH = "yolo"
YOLO_CONFIG = os.path.join(YOLO_PATH, "yolov4-tiny.cfg")
YOLO_WEIGHTS = os.path.join(YOLO_PATH, "yolov4-tiny.weights")
YOLO_NAMES = os.path.join(YOLO_PATH, "coco.names")

# ===== CORE FUNCTIONALITY CLASSES =====
class SafetySystem:
    def __init__(self, app):
        self.app = app
        self.triggered = False
        self.recognizer = sr.Recognizer()
        self.mic = sr.Microphone()
        self.sampling_duration = 1
        self.ensure_files_exist()
        
        # Camera and detection
        self.cap = None
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, 
            max_num_faces=1, 
            refine_landmarks=True
        )
        self.blink_count = 0
        self.last_blink_time = 0
        self.camera_active = False
        self.object_detection_active = False
        self.people_count = 0
        
        # Location
        self.current_location = "Locating..."
        self.current_address = "Locating..."
        self.current_map_url = ""
        self.lat = 0
        self.lng = 0
        self.location_update_thread = threading.Thread(target=self.update_location, daemon=True)
        self.location_update_thread.start()
        
        # Load emergency contacts
        self.emergency_contacts = self.load_contacts()
        
        # Initialize Twilio client
        self.twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        
        # Load YOLO model
        self.load_yolo_model()
        
        # Safe Mode
        self.safe_mode_active = False
        self.last_safe_check = 0
        self.safe_mode_thread = None
        self.safe_mode_event = threading.Event()

    def load_yolo_model(self):
        """Load YOLO model for object detection"""
        try:
            # Load class names
            with open(YOLO_NAMES, 'r') as f:
                self.class_names = f.read().strip().split('\n')
            
            # Initialize DNN network
            self.net = cv2.dnn.readNetFromDarknet(YOLO_CONFIG, YOLO_WEIGHTS)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            
            # Get output layer names
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers().flatten()]
            print("YOLO model loaded successfully")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.net = None

    def ensure_files_exist(self):
        # SOS alerts
        for file in [CSV_FILE, JSON_FILE]:
            if not os.path.exists(file):
                if file.endswith('.csv'):
                    with open(file, "w", newline="", encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow(["timestamp", "reason", "detail", "location", "map_url", "people_count", "address"])
                else:
                    with open(file, "w", encoding='utf-8') as f:
                        json.dump([], f)
        
        # Emergency contacts
        if not os.path.exists(CONTACTS_FILE):
            with open(CONTACTS_FILE, "w", encoding='utf-8') as f:
                json.dump([], f)
        
        # App settings
        if not os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "w", encoding='utf-8') as f:
                json.dump({"theme": "dark", "volume": 0.5}, f)

    def load_contacts(self):
        try:
            if os.path.exists(CONTACTS_FILE):
                with open(CONTACTS_FILE, "r", encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            print(f"Error loading contacts: {e}")
        return []

    def save_contacts(self):
        try:
            with open(CONTACTS_FILE, "w", encoding='utf-8') as f:
                json.dump(self.emergency_contacts, f, indent=2)
        except Exception as e:
            print(f"Error saving contacts: {e}")

    def add_contact(self, name, phone):
        self.emergency_contacts.append({"name": name, "phone": phone})
        self.save_contacts()

    def remove_contact(self, index):
        if 0 <= index < len(self.emergency_contacts):
            self.emergency_contacts.pop(index)
            self.save_contacts()

    def update_location(self):
        """Get precise location using multiple methods"""
        while True:
            try:
                # Method 1: Using geocoder with multiple providers
                g = geocoder.ip('me')
                if g.ok and g.latlng:
                    self.lat, self.lng = g.latlng
                    self.current_location = f"{self.lat:.6f}, {self.lng:.6f}"
                    self.current_map_url = f"https://www.google.com/maps?q={self.lat},{self.lng}"
                    
                    # Get precise address
                    try:
                        geolocator = Nominatim(user_agent="jothi_ai_safety")
                        location = geolocator.reverse(f"{self.lat}, {self.lng}", exactly_one=True)
                        if location:
                            self.current_address = location.address
                        else:
                            self.current_address = "Address not available"
                    except:
                        self.current_address = "Address not available"
                else:
                    # Method 2: Using ipinfo.io
                    response = requests.get("https://ipinfo.io", timeout=5)
                    if response.ok:
                        data = response.json()
                        loc = data.get("loc", "").split(",")
                        if len(loc) == 2:
                            self.lat, self.lng = float(loc[0]), float(loc[1])
                            self.current_location = f"{self.lat:.6f}, {self.lng:.6f}"
                            self.current_map_url = f"https://www.google.com/maps?q={self.lat},{self.lng}"
                            self.current_address = data.get("city", "Unknown") + ", " + data.get("country", "Unknown")
                
                # Method 3: Using system commands (for more precision)
                if not hasattr(self, 'lat') or self.lat == 0:
                    try:
                        # Try to get location from system
                        result = subprocess.check_output(["whereami", "-f", "json"], timeout=5)
                        loc_data = json.loads(result)
                        self.lat = loc_data.get("latitude", 0)
                        self.lng = loc_data.get("longitude", 0)
                        self.current_location = f"{self.lat:.6f}, {self.lng:.6f}"
                        self.current_map_url = f"https://www.google.com/maps?q={self.lat},{self.lng}"
                    except:
                        pass
            except Exception as e:
                print(f"Location error: {e}")
                self.current_location = "Location service unavailable"
                self.current_address = "Address not available"
            
            # Update status bar in main thread
            if self.app:
                self.app.after(0, self.app.update_status_bar)
            
            time.sleep(30)  # Update every 30 seconds

    def trigger_sos(self, reason, detail):
        if self.triggered:
            return
            
        self.triggered = True
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        alert = {
            "timestamp": timestamp,
            "reason": reason,
            "detail": detail,
            "location": self.current_location,
            "map_url": self.current_map_url,
            "people_count": self.people_count,
            "address": self.current_address
        }
        
        # Log alert
        self.log_alert(alert)
        
        # Send SMS to emergency contacts
        self.send_sms_alerts(alert)
        
        # Update UI
        if self.app:
            self.app.after(0, lambda: self.app.show_alert(alert))
        
        # Reset after alert
        time.sleep(5)
        self.triggered = False

    def log_alert(self, alert):
        # CSV Logging
        try:
            with open(CSV_FILE, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    alert['timestamp'], alert['reason'], alert['detail'],
                    alert['location'], alert['map_url'], alert['people_count'],
                    alert['address']
                ])
        except Exception as e:
            print(f"CSV logging error: {e}")
        
        # JSON Logging
        try:
            if os.path.exists(JSON_FILE):
                with open(JSON_FILE, 'r+', encoding='utf-8') as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError:
                        data = []
                    data.append(alert)
                    f.seek(0)
                    json.dump(data, f, indent=2, ensure_ascii=False)
                    f.truncate()
            else:
                with open(JSON_FILE, 'w', encoding='utf-8') as f:
                    json.dump([alert], f, indent=2)
        except Exception as e:
            print(f"JSON logging error: {e}")

    def send_sms_alerts(self, alert):
        if not self.emergency_contacts:
            print("No emergency contacts configured")
            return
            
        message_body = (
            f"🚨 JOTHI AI SOS ALERT 🚨\n"
            f"Timestamp: {alert['timestamp']}\n"
            f"Reason: {alert['reason']}\n"
            f"Detail: {alert['detail']}\n"
            f"People Detected: {alert['people_count']}\n"
            f"Location: {alert['location']}\n"
            f"Address: {alert['address']}\n"
            f"Map: {alert['map_url']}"
        )
        
        for contact in self.emergency_contacts:
            try:
                message = self.twilio_client.messages.create(
                    body=message_body,
                    from_=TWILIO_SENDING_NUMBER,
                    to=contact['phone']
                )
                print(f"SMS sent to {contact['name']} ({contact['phone']})")
            except Exception as e:
                print(f"Failed to send SMS to {contact['name']}: {str(e)}")
                
    # NEW METHOD: Send custom message with location
    def send_custom_message(self, message, contacts):
        """Send custom message to selected contacts with location"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Create message with location information
        full_message = (
            f"{message}\n\n"
            f"📍 Current Location: {self.current_address}\n"
            f"🗺 Map: {self.current_map_url}\n"
            f"🕒 Time: {timestamp}"
        )
        
        # Send to selected contacts
        for contact in contacts:
            try:
                self.twilio_client.messages.create(
                    body=full_message,
                    from_=TWILIO_SENDING_NUMBER,
                    to=contact['phone']
                )
                print(f"Message sent to {contact['name']} ({contact['phone']})")
            except Exception as e:
                print(f"Failed to send message to {contact['name']}: {str(e)}")
        
        # Log in history
        alert = {
            "timestamp": timestamp,
            "reason": "Custom Message",
            "detail": message,
            "location": self.current_location,
            "map_url": self.current_map_url,
            "people_count": self.people_count,
            "address": self.current_address
        }
        self.log_alert(alert)
        
        return True

    def start_voice_detection(self):
        def voice_thread():
            self.calibrate_mic()
            while self.app.voice_detection_active:
                try:
                    with self.mic as source:
                        audio = self.recognizer.listen(source, timeout=3, phrase_time_limit=2)
                        command = self.recognizer.recognize_google(audio).lower()
                        print(f"Heard: {command}")
                        if any(phrase in command for phrase in SUSPICIOUS_PHRASES):
                            self.trigger_sos("Voice Command", command)
                except (sr.WaitTimeoutError, sr.UnknownValueError):
                    continue
                except sr.RequestError as e:
                    print(f"Voice error: {e}")
                except Exception as e:
                    print(f"Voice detection error: {e}")
        
        threading.Thread(target=voice_thread, daemon=True).start()

    def calibrate_mic(self):
        with self.mic as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)

    def start_sound_detection(self):
        def sound_callback(indata, frames, time_info, status):
            if not self.app.sound_detection_active:
                return
            volume_norm = np.linalg.norm(indata) * 10
            if volume_norm > VOLUME_THRESHOLD:
                self.trigger_sos("Loud Noise", f"Volume: {volume_norm:.2f}")
        
        try:
            self.sound_stream = sd.InputStream(callback=sound_callback)
            self.sound_stream.start()
        except Exception as e:
            print(f"Sound detection error: {e}")

    def start_eye_detection(self):
        if not self.cap:
            try:
                self.cap = cv2.VideoCapture(0)
                if not self.cap.isOpened():
                    print("Error: Could not open camera.")
                    return
            except Exception as e:
                print(f"Camera error: {e}")
                return
        
        self.camera_active = True
        
        def eye_thread():
            while self.app.eye_detection_active and self.camera_active:
                try:
                    ret, frame = self.cap.read()
                    if not ret:
                        continue
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.face_mesh.process(frame_rgb)
                    
                    if results.multi_face_landmarks:
                        for face_landmarks in results.multi_face_landmarks:
                            landmarks = face_landmarks.landmark
                            left_eye = self.eye_aspect_ratio(landmarks, [33, 160, 158, 133, 153, 144])
                            right_eye = self.eye_aspect_ratio(landmarks, [362, 385, 387, 263, 373, 380])
                            ear = (left_eye + right_eye) / 2.0
                            
                            if ear < BLINK_THRESHOLD:
                                now = time.time()
                                if now - self.last_blink_time > 0.3:
                                    self.blink_count += 1
                                    self.last_blink_time = now
                                    
                                    if self.blink_count >= CONSEC_FRAMES:
                                        self.trigger_sos("Eye Blink", f"Blinks: {self.blink_count}")
                                        self.blink_count = 0
                    
                    # Update camera feed in UI
                    if self.app.current_page == "eye":
                        frame = cv2.resize(frame, (640, 480))
                        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_pil = Image.fromarray(img)
                        self.app.after(0, lambda: self.app.eye_page.update_camera(img_pil))
                except Exception as e:
                    print(f"Eye detection error: {e}")
        
        threading.Thread(target=eye_thread, daemon=True).start()

    def start_object_detection(self):
        """Start object detection and people counting"""
        if not self.cap:
            try:
                self.cap = cv2.VideoCapture(0)
                if not self.cap.isOpened():
                    print("Error: Could not open camera.")
                    return
            except Exception as e:
                print(f"Camera error: {e}")
                return
        
        self.camera_active = True
        self.object_detection_active = True
        
        def detection_thread():
            while self.app.object_detection_active and self.camera_active:
                try:
                    ret, frame = self.cap.read()
                    if not ret:
                        continue
                    
                    # Run object detection
                    height, width = frame.shape[:2]
                    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
                    self.net.setInput(blob)
                    detections = self.net.forward(self.output_layers)
                    
                    # Process detections
                    boxes = []
                    confidences = []
                    class_ids = []
                    self.people_count = 0
                    
                    for output in detections:
                        for detection in output:
                            scores = detection[5:]
                            class_id = np.argmax(scores)
                            confidence = scores[class_id]
                            
                            # Improved detection with higher confidence threshold
                            if confidence > 0.6 and class_id == 0:  # Class 0 is 'person' in COCO
                                center_x = int(detection[0] * width)
                                center_y = int(detection[1] * height)
                                w = int(detection[2] * width)
                                h = int(detection[3] * height)
                                x = int(center_x - w/2)
                                y = int(center_y - h/2)
                                
                                boxes.append([x, y, w, h])
                                confidences.append(float(confidence))
                                class_ids.append(class_id)
                                self.people_count += 1
                    
                    # Apply non-max suppression with tighter thresholds
                    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.6, 0.3)
                    
                    # Draw bounding boxes and labels
                    if len(indices) > 0:
                        for i in indices.flatten():
                            x, y, w, h = boxes[i]
                            label = f"Person: {confidences[i]:.2f}"
                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Show people count
                    cv2.putText(frame, f"People: {self.people_count}", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Check if people count exceeds threshold
                    if self.people_count > PEOPLE_THRESHOLD:
                        self.trigger_sos("Crowd Detected", f"{self.people_count} people detected")
                    
                    # Update camera feed in UI
                    if self.app.current_page == "monitor":
                        frame = cv2.resize(frame, (640, 480))
                        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_pil = Image.fromarray(img)
                        self.app.after(0, lambda: self.app.monitor_page.update_camera(img_pil))
                except Exception as e:
                    print(f"Object detection error: {e}")
        
        threading.Thread(target=detection_thread, daemon=True).start()

    def eye_aspect_ratio(self, landmarks, eye_indices):
        try:
            p1 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
            p5 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])
            p2 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
            p4 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
            p0 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
            p3 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])

            vert1 = np.linalg.norm(p2 - p4)
            vert2 = np.linalg.norm(p1 - p5)
            horz = np.linalg.norm(p0 - p3)
            ear = (vert1 + vert2) / (2.0 * horz)
            return ear
        except:
            return 0.0

    def stop_detection(self):
        self.app.voice_detection_active = False
        self.app.sound_detection_active = False
        self.app.eye_detection_active = False
        self.app.object_detection_active = False
        
        try:
            if hasattr(self, 'sound_stream'):
                self.sound_stream.stop()
                self.sound_stream.close()
        except:
            pass
        
        if self.camera_active:
            self.camera_active = False
            time.sleep(0.5)  # Allow time for thread to exit
            if self.cap:
                self.cap.release()
                self.cap = None
                
    # ===== SAFE MODE FUNCTIONS =====
    def start_safe_mode(self):
        """Start the safe mode monitoring"""
        if self.safe_mode_active:
            return
            
        self.safe_mode_active = True
        self.safe_mode_event.clear()
        self.safe_mode_thread = threading.Thread(target=self.safe_mode_monitor, daemon=True)
        self.safe_mode_thread.start()
        print("Safe mode started")

    def stop_safe_mode(self):
        """Stop the safe mode monitoring"""
        self.safe_mode_active = False
        self.safe_mode_event.set()
        if self.safe_mode_thread:
            self.safe_mode_thread.join(timeout=1.0)
        print("Safe mode stopped")

    def safe_mode_monitor(self):
        """Monitor user safety with periodic check-ins"""
        while not self.safe_mode_event.is_set() and self.safe_mode_active:
            # Wait for the check interval
            if self.safe_mode_event.wait(SAFE_MODE_CHECK_INTERVAL):
                break  # Exit if event is set
            
            # Show safety check dialog in main thread
            self.app.after(0, self.show_safety_check_dialog)
            
            # Record the time of this check
            self.last_safe_check = time.time()

    def show_safety_check_dialog(self):
        """Show the safety check dialog in the main thread"""
        dialog = SafetyCheckDialog(self.app, self)
        self.app.wait_window(dialog)

# ===== SAFE MODE DIALOG =====
class SafetyCheckDialog(ctk.CTkToplevel):
    def __init__(self, parent, safety_system):
        super().__init__(parent)
        self.title("Safety Check")
        self.geometry("400x250")
        self.resizable(False, False)
        self.grab_set()  # Make modal
        self.safety_system = safety_system
        self.user_responded = False
        
        # Set up UI
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Message
        message_frame = ctk.CTkFrame(self)
        message_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        
        ctk.CTkLabel(
            message_frame, 
            text="Safety Check",
            font=ctk.CTkFont(size=20, weight="bold")
        ).pack(pady=(20, 10))
        
        ctk.CTkLabel(
            message_frame, 
            text="Are you safe?",
            font=ctk.CTkFont(size=16)
        ).pack(pady=10)
        
        # Timer
        self.time_left = SAFE_MODE_CHECK_INTERVAL
        self.timer_label = ctk.CTkLabel(
            message_frame, 
            text=f"Time left: {self.time_left}s",
            font=ctk.CTkFont(size=14)
        )
        self.timer_label.pack(pady=5)
        
        # Buttons
        button_frame = ctk.CTkFrame(self)
        button_frame.grid(row=1, column=0, padx=20, pady=20, sticky="ew")
        
        safe_button = ctk.CTkButton(
            button_frame, 
            text="I'm Safe",
            command=self.safe_response,
            width=120
        )
        safe_button.pack(side="left", padx=20, pady=10)
        
        help_button = ctk.CTkButton(
            button_frame, 
            text="I Need Help!",
            fg_color="red",
            hover_color="darkred",
            command=self.help_response,
            width=120
        )
        help_button.pack(side="right", padx=20, pady=10)
        
        # Start the countdown
        self.start_timer()

    def start_timer(self):
        """Start the countdown timer"""
        if self.time_left > 0:
            self.time_left -= 1
            self.timer_label.configure(text=f"Time left: {self.time_left}s")
            self.after(1000, self.start_timer)
        elif not self.user_responded:
            self.timeout_response()

    def safe_response(self):
        """User indicates they are safe"""
        self.user_responded = True
        print("User reported safe")
        self.destroy()

    def help_response(self):
        """User indicates they need help"""
        self.user_responded = True
        print("User requested help")
        self.safety_system.trigger_sos("Safe Mode Alert", "User requested help during safety check")
        self.destroy()

    def timeout_response(self):
        """No response from user"""
        self.user_responded = True
        print("Safety check timeout - triggering alert")
        self.safety_system.trigger_sos("Safe Mode Alert", "No response to safety check")
        self.destroy()

# ===== UI COMPONENTS =====
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Jothi AI Safety System")
        self.geometry("1200x700")
        
        # Load settings
        self.load_settings()
        
        # System setup
        self.safety_system = SafetySystem(self)
        
        # Detection flags
        self.voice_detection_active = False
        self.sound_detection_active = False
        self.eye_detection_active = False
        self.object_detection_active = False
        
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Create sidebar
        self.sidebar = ctk.CTkFrame(self, width=140, corner_radius=0)
        self.sidebar.grid(row=0, column=0, rowspan=5, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)
        
        # Logo
        self.logo_label = ctk.CTkLabel(
            self.sidebar, 
            text="Jothi AI",
            font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=20)
        
        # Navigation buttons
        self.home_btn = ctk.CTkButton(
            self.sidebar, text="Home", command=self.show_home_page)
        self.home_btn.grid(row=1, column=0, padx=20, pady=10)
        
        self.voice_btn = ctk.CTkButton(
            self.sidebar, text="Voice SOS", command=self.show_voice_page)
        self.voice_btn.grid(row=2, column=0, padx=20, pady=10)
        
        self.eye_btn = ctk.CTkButton(
            self.sidebar, text="Eye SOS", command=self.show_eye_page)
        self.eye_btn.grid(row=3, column=0, padx=20, pady=10)
        
        self.monitor_btn = ctk.CTkButton(
            self.sidebar, text="Live Monitor", command=self.show_monitor_page)
        self.monitor_btn.grid(row=4, column=0, padx=20, pady=10)
        
        self.location_btn = ctk.CTkButton(
            self.sidebar, text="Location", command=self.show_location_page)
        self.location_btn.grid(row=5, column=0, padx=20, pady=10)
        
        self.contacts_btn = ctk.CTkButton(
            self.sidebar, text="Contacts", command=self.show_contacts_page)
        self.contacts_btn.grid(row=6, column=0, padx=20, pady=10)
        
        self.message_btn = ctk.CTkButton(
            self.sidebar, 
            text="Message Service", 
            command=self.show_message_page
        )
        self.message_btn.grid(row=7, column=0, padx=20, pady=10)
        
        self.history_btn = ctk.CTkButton(
            self.sidebar, text="History", command=self.show_history_page)
        self.history_btn.grid(row=8, column=0, padx=20, pady=10)
        
        self.settings_btn = ctk.CTkButton(
            self.sidebar, text="Settings", command=self.show_settings_page)
        self.settings_btn.grid(row=9, column=0, padx=20, pady=10)
        
        # Theme switch
        self.theme_label = ctk.CTkLabel(self.sidebar, text="Theme:")
        self.theme_label.grid(row=10, column=0, padx=20, pady=(10, 0))
        
        self.theme_switch = ctk.CTkSwitch(
            self.sidebar, text="Dark Mode", command=self.toggle_theme)
        self.theme_switch.grid(row=11, column=0, padx=20, pady=(0, 10))
        if self.current_theme == "dark":
            self.theme_switch.select()
        else:
            self.theme_switch.deselect()
        
        # Safe Mode button
        self.safe_mode_btn = ctk.CTkButton(
            self.sidebar, 
            text="🔒 Safe Mode",
            command=self.toggle_safe_mode
        )
        self.safe_mode_btn.grid(row=12, column=0, padx=20, pady=10)
        
        # Manual SOS button
        self.sos_btn = ctk.CTkButton(
            self.sidebar, 
            text="🚨 EMERGENCY SOS", 
            fg_color="red",
            hover_color="darkred",
            command=self.manual_sos)
        self.sos_btn.grid(row=13, column=0, padx=20, pady=20)
        
        # Main content area
        self.main_frame = ctk.CTkFrame(self, corner_radius=0)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)
        
        # Create pages
        self.pages = {}
        self.current_page = "home"
        
        self.home_page = HomePage(self.main_frame, self)
        self.voice_page = VoicePage(self.main_frame, self)
        self.eye_page = EyePage(self.main_frame, self)
        self.monitor_page = MonitorPage(self.main_frame, self)
        self.location_page = LocationPage(self.main_frame, self)
        self.contacts_page = ContactsPage(self.main_frame, self)
        self.history_page = HistoryPage(self.main_frame, self)
        self.settings_page = SettingsPage(self.main_frame, self)
        self.message_page = MessageServicePage(self.main_frame, self)
        
        self.pages = {
            "home": self.home_page,
            "voice": self.voice_page,
            "eye": self.eye_page,
            "monitor": self.monitor_page,
            "location": self.location_page,
            "contacts": self.contacts_page,
            "history": self.history_page,
            "settings": self.settings_page,
            "message": self.message_page
        }
        
        self.show_home_page()
        
        # Status bar
        self.status_bar = ctk.CTkLabel(
            self, 
            text=f"Status: Ready | Location: {self.safety_system.current_location}",
            anchor="w")
        self.status_bar.grid(row=1, column=1, sticky="ew", padx=20, pady=(0, 10))
        
        # Start with dark theme if set
        self.apply_theme()
        
        # Set up exit handler
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def load_settings(self):
        try:
            if os.path.exists(SETTINGS_FILE):
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    settings = json.load(f)
                    self.current_theme = settings.get("theme", "dark")
                    self.volume = settings.get("volume", 0.5)
            else:
                self.current_theme = "dark"
                self.volume = 0.5
        except:
            self.current_theme = "dark"
            self.volume = 0.5

    def save_settings(self):
        settings = {
            "theme": self.current_theme,
            "volume": self.volume
        }
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            print(f"Error saving settings: {e}")

    def apply_theme(self):
        if self.current_theme == "dark":
            ctk.set_appearance_mode("dark")
        else:
            ctk.set_appearance_mode("light")
        self.save_settings()

    def toggle_theme(self):
        self.current_theme = "dark" if self.current_theme == "light" else "light"
        self.apply_theme()
        
    def update_status_bar(self):
        safe_mode_status = "🔒 Safe Mode Active" if self.safety_system.safe_mode_active else ""
        self.status_bar.configure(
            text=f"Status: Ready | {safe_mode_status} | Location: {self.safety_system.current_location} | People: {self.safety_system.people_count}"
        )

    def show_page(self, page_name):
        # Hide all pages
        for page in self.pages.values():
            page.grid_forget()
            
        # Show requested page
        self.pages[page_name].grid(row=0, column=0, sticky="nsew")
        self.current_page = page_name
        
        # Stop any detection when switching away from relevant pages
        if page_name not in ["voice", "eye", "monitor"]:
            self.safety_system.stop_detection()
            self.voice_detection_active = False
            self.sound_detection_active = False
            self.eye_detection_active = False
            self.object_detection_active = False

    def show_home_page(self):
        self.show_page("home")

    def show_voice_page(self):
        self.show_page("voice")

    def show_eye_page(self):
        self.show_page("eye")

    def show_monitor_page(self):
        self.show_page("monitor")

    def show_location_page(self):
        self.show_page("location")

    def show_contacts_page(self):
        self.show_page("contacts")
        
    def show_message_page(self):
        self.show_page("message")
        self.message_page.load_contacts()

    def show_history_page(self):
        self.show_page("history")
        self.history_page.load_history()

    def show_settings_page(self):
        self.show_page("settings")

    def show_alert(self, alert):
        alert_window = ctk.CTkToplevel(self)
        alert_window.title("SOS Alert Triggered!")
        alert_window.geometry("500x400")
        alert_window.grab_set()
        
        ctk.CTkLabel(
            alert_window, 
            text="🚨 EMERGENCY ALERT TRIGGERED! 🚨",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="red"
        ).pack(pady=20)
        
        info_frame = ctk.CTkFrame(alert_window)
        info_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        ctk.CTkLabel(
            info_frame, 
            text=f"Time: {alert['timestamp']}",
            font=ctk.CTkFont(size=14)
        ).pack(pady=5, anchor="w")
        
        ctk.CTkLabel(
            info_frame, 
            text=f"Reason: {alert['reason']}",
            font=ctk.CTkFont(size=14)
        ).pack(pady=5, anchor="w")
        
        ctk.CTkLabel(
            info_frame, 
            text=f"Detail: {alert['detail']}",
            font=ctk.CTkFont(size=14)
        ).pack(pady=5, anchor="w")
        
        ctk.CTkLabel(
            info_frame, 
            text=f"People Count: {alert['people_count']}",
            font=ctk.CTkFont(size=14)
        ).pack(pady=5, anchor="w")
        
        ctk.CTkLabel(
            info_frame, 
            text=f"Location: {alert['address']}",
            font=ctk.CTkFont(size=14)
        ).pack(pady=5, anchor="w")
        
        map_btn = ctk.CTkButton(
            info_frame, 
            text="View Location on Map",
            command=lambda: webbrowser.open(alert['map_url'])
        )
        map_btn.pack(pady=10)
        
        ctk.CTkButton(
            alert_window, 
            text="Close", 
            command=alert_window.destroy
        ).pack(pady=20)

    def manual_sos(self):
        self.safety_system.trigger_sos("Manual Trigger", "User pressed SOS button")
        
    def on_closing(self):
        self.safety_system.stop_safe_mode()
        self.safety_system.stop_detection()
        self.destroy()
        
    # ===== SAFE MODE FUNCTIONS =====
    def toggle_safe_mode(self):
        """Toggle safe mode on/off"""
        if self.safety_system.safe_mode_active:
            self.safety_system.stop_safe_mode()
            self.safe_mode_btn.configure(text="🔒 Safe Mode")
        else:
            self.safety_system.start_safe_mode()
            self.safe_mode_btn.configure(text="🔓 Stop Safe Mode")
        self.update_status_bar()

# ===== PAGE CLASSES =====
class HomePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Jothi AI Safety System",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Main content
        content = ctk.CTkFrame(self)
        content.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=1)
        
        ctk.CTkLabel(
            content, 
            text="Your Personal Safety Companion",
            font=ctk.CTkFont(size=18)
        ).grid(row=0, column=0, pady=20)
        
        # Features grid
        features_frame = ctk.CTkFrame(content)
        features_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        
        features = [
            ("Voice SOS", "Detects distress phrases in your voice"),
            ("Eye Blink SOS", "Triggers alert with rapid eye blinking"),
            ("Live Monitor", "Real-time people counting and object detection"),
            ("Location Tracking", "Precise location monitoring"),
            ("Emergency Contacts", "Instant alert to trusted contacts"),
            ("Message Service", "Send custom messages with location"),
            ("Safe Mode", "Periodic safety checks with auto-alert")
        ]
        
        for i, (title, desc) in enumerate(features):
            feature_frame = ctk.CTkFrame(features_frame)
            feature_frame.grid(row=i//2, column=i%2, padx=10, pady=10, sticky="nsew")
            
            ctk.CTkLabel(
                feature_frame, 
                text=title,
                font=ctk.CTkFont(size=16, weight="bold")
            ).pack(pady=(10, 5))
            
            ctk.CTkLabel(
                feature_frame, 
                text=desc,
                font=ctk.CTkFont(size=14),
                wraplength=200
            ).pack(pady=5)

class VoicePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Voice SOS Detection",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Controls
        controls_frame = ctk.CTkFrame(self)
        controls_frame.grid(row=1, column=0, sticky="n", padx=20, pady=20)
        
        self.status_label = ctk.CTkLabel(
            controls_frame, 
            text="Status: Inactive",
            font=ctk.CTkFont(size=16)
        )
        self.status_label.pack(pady=20)
        
        self.toggle_btn = ctk.CTkButton(
            controls_frame, 
            text="Start Detection",
            command=self.toggle_detection)
        self.toggle_btn.pack(pady=10)
        
        # Detected phrases
        phrase_frame = ctk.CTkFrame(self)
        phrase_frame.grid(row=2, column=0, sticky="nsew", padx=20, pady=20)
        
        ctk.CTkLabel(
            phrase_frame, 
            text="Detected Distress Phrases:",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(10, 5))
        
        self.phrase_list = ctk.CTkTextbox(phrase_frame, height=150)
        self.phrase_list.pack(fill="both", expand=True, padx=10, pady=10)
        self.phrase_list.insert("1.0", "\n".join(SUSPICIOUS_PHRASES))
        self.phrase_list.configure(state="disabled")
        
        # Add new phrase
        new_phrase_frame = ctk.CTkFrame(self)
        new_phrase_frame.grid(row=3, column=0, sticky="ew", padx=20, pady=10)
        
        self.new_phrase_entry = ctk.CTkEntry(
            new_phrase_frame, 
            placeholder_text="Add new phrase..."
        )
        self.new_phrase_entry.pack(side="left", padx=10, pady=10, fill="x", expand=True)
        
        ctk.CTkButton(
            new_phrase_frame, 
            text="Add",
            command=self.add_phrase
        ).pack(side="right", padx=10, pady=10)

    def toggle_detection(self):
        if self.app.voice_detection_active:
            self.app.voice_detection_active = False
            self.toggle_btn.configure(text="Start Detection")
            self.status_label.configure(text="Status: Inactive")
        else:
            self.app.voice_detection_active = True
            self.toggle_btn.configure(text="Stop Detection")
            self.status_label.configure(text="Status: Active - Listening...")
            self.app.safety_system.start_voice_detection()

    def add_phrase(self):
        new_phrase = self.new_phrase_entry.get().strip().lower()
        if new_phrase and new_phrase not in SUSPICIOUS_PHRASES:
            SUSPICIOUS_PHRASES.append(new_phrase)
            self.phrase_list.configure(state="normal")
            self.phrase_list.insert("end", f"\n{new_phrase}")
            self.phrase_list.configure(state="disabled")
            self.new_phrase_entry.delete(0, "end")

class EyePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Eye Blink SOS Detection",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Camera feed
        self.camera_frame = ctk.CTkFrame(self)
        self.camera_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        self.camera_frame.grid_columnconfigure(0, weight=1)
        self.camera_frame.grid_rowconfigure(0, weight=1)
        
        self.camera_label = ctk.CTkLabel(self.camera_frame, text="Camera Feed")
        self.camera_label.grid(row=0, column=0, padx=10, pady=10)
        
        # Controls
        controls_frame = ctk.CTkFrame(self)
        controls_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=20)
        
        self.status_label = ctk.CTkLabel(
            controls_frame, 
            text="Status: Camera Off",
            font=ctk.CTkFont(size=16)
        )
        self.status_label.pack(side="left", padx=20, pady=10)
        
        self.toggle_btn = ctk.CTkButton(
            controls_frame, 
            text="Start Detection",
            command=self.toggle_detection)
        self.toggle_btn.pack(side="right", padx=20, pady=10)

    def update_camera(self, pil_image):
        try:
            img_tk = ImageTk.PhotoImage(image=pil_image)
            self.camera_label.configure(image=img_tk)
            self.camera_label.image = img_tk  # Keep reference
        except Exception as e:
            print(f"Camera update error: {e}")

    def toggle_detection(self):
        if self.app.eye_detection_active:
            self.app.eye_detection_active = False
            self.toggle_btn.configure(text="Start Detection")
            self.status_label.configure(text="Status: Camera Off")
            self.camera_label.configure(image=None)
            self.camera_label.configure(text="Camera Feed")
        else:
            self.app.eye_detection_active = True
            self.toggle_btn.configure(text="Stop Detection")
            self.status_label.configure(text="Status: Active - Monitoring...")
            self.app.safety_system.start_eye_detection()

class MonitorPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Live Security Monitor",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Camera feed
        self.camera_frame = ctk.CTkFrame(self)
        self.camera_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        self.camera_frame.grid_columnconfigure(0, weight=1)
        self.camera_frame.grid_rowconfigure(0, weight=1)
        
        self.camera_label = ctk.CTkLabel(self.camera_frame, text="Camera Feed")
        self.camera_label.grid(row=0, column=0, padx=10, pady=10)
        
        # People count display
        count_frame = ctk.CTkFrame(self)
        count_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=10)
        
        self.count_label = ctk.CTkLabel(
            count_frame, 
            text="People Detected: 0",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.count_label.pack(pady=5)
        
        # Controls
        controls_frame = ctk.CTkFrame(self)
        controls_frame.grid(row=3, column=0, sticky="ew", padx=20, pady=20)
        
        self.status_label = ctk.CTkLabel(
            controls_frame, 
            text="Status: Camera Off",
            font=ctk.CTkFont(size=16)
        )
        self.status_label.pack(side="left", padx=20, pady=10)
        
        self.toggle_btn = ctk.CTkButton(
            controls_frame, 
            text="Start Monitoring",
            command=self.toggle_detection)
        self.toggle_btn.pack(side="right", padx=20, pady=10)

    def update_camera(self, pil_image):
        try:
            img_tk = ImageTk.PhotoImage(image=pil_image)
            self.camera_label.configure(image=img_tk)
            self.camera_label.image = img_tk  # Keep reference
            
            # Update people count display
            self.count_label.configure(text=f"People Detected: {self.app.safety_system.people_count}")
        except Exception as e:
            print(f"Camera update error: {e}")

    def toggle_detection(self):
        if self.app.object_detection_active:
            self.app.object_detection_active = False
            self.toggle_btn.configure(text="Start Monitoring")
            self.status_label.configure(text="Status: Camera Off")
            self.camera_label.configure(image=None)
            self.camera_label.configure(text="Camera Feed")
            self.count_label.configure(text="People Detected: 0")
        else:
            self.app.object_detection_active = True
            self.toggle_btn.configure(text="Stop Monitoring")
            self.status_label.configure(text="Status: Active - Detecting...")
            self.app.safety_system.start_object_detection()

class LocationPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Real-time Location Tracking",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Location info
        info_frame = ctk.CTkFrame(self)
        info_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=20)
        
        self.location_label = ctk.CTkLabel(
            info_frame, 
            text=f"Coordinates: {self.app.safety_system.current_location}",
            font=ctk.CTkFont(size=16)
        )
        self.location_label.pack(side="top", padx=20, pady=10)
        
        self.address_label = ctk.CTkLabel(
            info_frame, 
            text=f"Address: {self.app.safety_system.current_address}",
            font=ctk.CTkFont(size=14)
        )
        self.address_label.pack(side="top", padx=20, pady=5)
        
        # Map button
        self.map_btn = ctk.CTkButton(
            info_frame, 
            text="View on Map",
            command=self.open_map)
        self.map_btn.pack(side="top", padx=20, pady=10)
        
        # Update location every 30 seconds
        self.update_location()

    def update_location(self):
        self.location_label.configure(
            text=f"Coordinates: {self.app.safety_system.current_location}")
        self.address_label.configure(
            text=f"Address: {self.app.safety_system.current_address}")
        self.after(30000, self.update_location)  # Update every 30 seconds

    def open_map(self):
        webbrowser.open(self.app.safety_system.current_map_url)

class ContactsPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Emergency Contacts",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Contacts list
        list_frame = ctk.CTkFrame(self)
        list_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        
        self.contacts_list = ctk.CTkScrollableFrame(list_frame)
        self.contacts_list.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Add contact form
        add_frame = ctk.CTkFrame(self)
        add_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=20)
        
        ctk.CTkLabel(add_frame, text="Name:").grid(row=0, column=0, padx=10, pady=10)
        self.name_entry = ctk.CTkEntry(add_frame)
        self.name_entry.grid(row=0, column=1, padx=10, pady=10)
        
        ctk.CTkLabel(add_frame, text="Phone:").grid(row=0, column=2, padx=10, pady=10)
        self.phone_entry = ctk.CTkEntry(add_frame)
        self.phone_entry.grid(row=0, column=3, padx=10, pady=10)
        
        ctk.CTkButton(
            add_frame, 
            text="Add Contact",
            command=self.add_contact
        ).grid(row=0, column=4, padx=10, pady=10)
        
        # Load contacts
        self.load_contacts()

    def load_contacts(self):
        # Clear existing widgets
        for widget in self.contacts_list.winfo_children():
            widget.destroy()
        
        # Add contacts
        for i, contact in enumerate(self.app.safety_system.emergency_contacts):
            contact_frame = ctk.CTkFrame(self.contacts_list)
            contact_frame.pack(fill="x", pady=5)
            
            ctk.CTkLabel(
                contact_frame, 
                text=f"{contact['name']}: {contact['phone']}",
                font=ctk.CTkFont(size=14)
            ).pack(side="left", padx=10, pady=5)
            
            ctk.CTkButton(
                contact_frame, 
                text="Remove",
                width=80,
                command=lambda idx=i: self.remove_contact(idx)
            ).pack(side="right", padx=10, pady=5)

    def add_contact(self):
        name = self.name_entry.get().strip()
        phone = self.phone_entry.get().strip()
        
        if name and phone:
            self.app.safety_system.add_contact(name, phone)
            self.load_contacts()
            self.name_entry.delete(0, "end")
            self.phone_entry.delete(0, "end")

    def remove_contact(self, index):
        self.app.safety_system.remove_contact(index)
        self.load_contacts()

class MessageServicePage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Message Service",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Message composition
        compose_frame = ctk.CTkFrame(self)
        compose_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        
        ctk.CTkLabel(
            compose_frame, 
            text="Compose Message:",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(10, 5), anchor="w")
        
        # Predefined messages
        self.message_var = ctk.StringVar(value="I need assistance at my current location")
        message_options = [
            "I need assistance at my current location",
            "I'm in danger, please help",
            "Emergency! Send help to my location",
            "I'm feeling unsafe, please check on me",
            "Custom message..."
        ]
        
        ctk.CTkComboBox(
            compose_frame,
            values=message_options,
            variable=self.message_var,
            command=self.message_selected
        ).pack(fill="x", padx=10, pady=5)
        
        self.custom_entry = ctk.CTkEntry(
            compose_frame, 
            placeholder_text="Type your custom message here...",
            state="disabled"
        )
        self.custom_entry.pack(fill="x", padx=10, pady=5, expand=True)
        
        # Contact selection
        contacts_frame = ctk.CTkFrame(self)
        contacts_frame.grid(row=2, column=0, sticky="nsew", padx=20, pady=20)
        
        ctk.CTkLabel(
            contacts_frame, 
            text="Select Recipients:",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(10, 5), anchor="w")
        
        self.contacts_list = ctk.CTkScrollableFrame(contacts_frame, height=150)
        self.contacts_list.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Load contacts
        self.load_contacts()
        
        # Send button
        self.send_btn = ctk.CTkButton(
            self, 
            text="Send Message with Location",
            command=self.send_message
        )
        self.send_btn.grid(row=3, column=0, padx=20, pady=20)
        
        # Status label
        self.status_label = ctk.CTkLabel(self, text="")
        self.status_label.grid(row=4, column=0, padx=20, pady=(0, 20))

    def message_selected(self, choice):
        if choice == "Custom message...":
            self.custom_entry.configure(state="normal")
            self.custom_entry.delete(0, "end")
            self.custom_entry.focus()
        else:
            self.custom_entry.configure(state="disabled")
            self.custom_entry.delete(0, "end")

    def load_contacts(self):
        # Clear existing widgets
        for widget in self.contacts_list.winfo_children():
            widget.destroy()
        
        # Add contacts with checkboxes
        for i, contact in enumerate(self.app.safety_system.emergency_contacts):
            contact_frame = ctk.CTkFrame(self.contacts_list)
            contact_frame.pack(fill="x", pady=5)
            
            var = ctk.BooleanVar(value=True)
            checkbox = ctk.CTkCheckBox(
                contact_frame, 
                text=f"{contact['name']} ({contact['phone']})",
                variable=var
            )
            checkbox.pack(side="left", padx=10, pady=5)
            
            # Store reference to checkbox variable
            contact_frame.var = var

    def get_selected_contacts(self):
        selected = []
        for frame in self.contacts_list.winfo_children():
            if frame.var.get():  # Checkbox is selected
                # Extract contact info from checkbox text
                text = frame.winfo_children()[0].cget("text")
                name, phone = text.split(" (")
                phone = phone.rstrip(")")
                selected.append({"name": name, "phone": phone})
        return selected

    def send_message(self):
        # Get message content
        if self.message_var.get() == "Custom message...":
            message = self.custom_entry.get().strip()
        else:
            message = self.message_var.get()
        
        if not message:
            self.status_label.configure(text="Error: Message cannot be empty", text_color="red")
            return
        
        # Get selected contacts
        selected_contacts = self.get_selected_contacts()
        if not selected_contacts:
            self.status_label.configure(text="Error: Select at least one recipient", text_color="red")
            return
        
        # Send message
        success = self.app.safety_system.send_custom_message(message, selected_contacts)
        
        if success:
            self.status_label.configure(text="Message sent successfully!", text_color="green")
            # Clear after success
            self.after(3000, lambda: self.status_label.configure(text=""))
        else:
            self.status_label.configure(text="Failed to send message", text_color="red")

class HistoryPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Alert History",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # History list
        self.history_frame = ctk.CTkScrollableFrame(self)
        self.history_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        
        # Controls
        controls_frame = ctk.CTkFrame(self)
        controls_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=20)
        
        ctk.CTkButton(
            controls_frame, 
            text="Refresh",
            command=self.load_history
        ).pack(side="left", padx=20, pady=10)
        
        ctk.CTkButton(
            controls_frame, 
            text="Clear History",
            fg_color="red",
            hover_color="darkred",
            command=self.clear_history
        ).pack(side="right", padx=20, pady=10)

    def load_history(self):
        # Clear existing widgets
        for widget in self.history_frame.winfo_children():
            widget.destroy()
        
        try:
            if os.path.exists(JSON_FILE):
                with open(JSON_FILE, "r", encoding="utf-8") as f:
                    alerts = json.load(f)
            else:
                alerts = []
                
            if not alerts:
                ctk.CTkLabel(
                    self.history_frame, 
                    text="No alerts in history",
                    font=ctk.CTkFont(size=16)
                ).pack(pady=20)
                return
                
            for alert in reversed(alerts):
                alert_frame = ctk.CTkFrame(self.history_frame, corner_radius=5)
                alert_frame.pack(fill="x", pady=5, padx=10)
                
                # Alert info
                info_frame = ctk.CTkFrame(alert_frame)
                info_frame.pack(fill="x", padx=10, pady=5)
                
                # Differentiate between SOS alerts and custom messages
                if alert['reason'] == "Custom Message":
                    icon = "✉️"
                    color = "#3498db"  # Blue for messages
                else:
                    icon = "🚨"
                    color = "#e74c3c"  # Red for alerts
                
                ctk.CTkLabel(
                    info_frame, 
                    text=f"{icon} {alert['timestamp']} - {alert['reason']}",
                    font=ctk.CTkFont(size=14, weight="bold"),
                    text_color=color
                ).pack(anchor="w")
                
                ctk.CTkLabel(
                    info_frame, 
                    text=alert['detail'],
                    font=ctk.CTkFont(size=12)
                ).pack(anchor="w")
                
                ctk.CTkLabel(
                    info_frame, 
                    text=f"People: {alert['people_count']}",
                    font=ctk.CTkFont(size=12)
                ).pack(anchor="w")
                
                ctk.CTkLabel(
                    info_frame, 
                    text=alert['address'],
                    font=ctk.CTkFont(size=12)
                ).pack(anchor="w")
                
                # Action buttons
                btn_frame = ctk.CTkFrame(alert_frame)
                btn_frame.pack(fill="x", padx=10, pady=5)
                
                ctk.CTkButton(
                    btn_frame, 
                    text="View Map",
                    width=100,
                    command=lambda url=alert['map_url']: webbrowser.open(url)
                ).pack(side="left", padx=5)
                
                if alert['reason'] != "Custom Message":
                    ctk.CTkButton(
                        btn_frame, 
                        text="Resend Alert",
                        width=100,
                        command=lambda a=alert: self.resend_alert(a)
                    ).pack(side="left", padx=5)
                
                ctk.CTkButton(
                    btn_frame, 
                    text="Delete",
                    width=100,
                    fg_color="red",
                    hover_color="darkred",
                    command=lambda a=alert: self.delete_alert(a)
                ).pack(side="right", padx=5)
                
        except Exception as e:
            print(f"Error loading history: {e}")

    def resend_alert(self, alert):
        self.app.safety_system.send_sms_alerts(alert)
        status_label = ctk.CTkLabel(
            self.history_frame, 
            text="Alert resent to emergency contacts!",
            text_color="green"
        )
        status_label.pack(pady=10)
        self.after(3000, status_label.destroy)

    def delete_alert(self, alert):
        try:
            if os.path.exists(JSON_FILE):
                with open(JSON_FILE, "r", encoding="utf-8") as f:
                    alerts = json.load(f)
            else:
                alerts = []
                
            # Remove the alert
            alerts = [a for a in alerts if a != alert]
            
            with open(JSON_FILE, "w", encoding="utf-8") as f:
                json.dump(alerts, f, indent=2)
                
            self.load_history()
        except Exception as e:
            print(f"Error deleting alert: {e}")

    def clear_history(self):
        try:
            with open(JSON_FILE, "w", encoding="utf-8") as f:
                json.dump([], f)
                
            with open(CSV_FILE, "w", encoding="utf-8") as f:
                f.write("timestamp,reason,detail,location,map_url,people_count,address\n")
                
            self.load_history()
        except Exception as e:
            print(f"Error clearing history: {e}")

class SettingsPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, height=80)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
        header.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(
            header, 
            text="Application Settings",
            font=ctk.CTkFont(size=24, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=10)
        
        # Settings form
        form_frame = ctk.CTkFrame(self)
        form_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        
        # Volume control
        volume_frame = ctk.CTkFrame(form_frame)
        volume_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            volume_frame, 
            text="Volume:",
            font=ctk.CTkFont(size=16)
        ).pack(side="left", padx=10, pady=10)
        
        self.volume_slider = ctk.CTkSlider(
            volume_frame, 
            from_=0, 
            to=1, 
            number_of_steps=10,
            command=self.update_volume
        )
        self.volume_slider.pack(side="right", padx=10, pady=10, fill="x", expand=True)
        self.volume_slider.set(self.app.volume)
        
        # Twilio settings
        twilio_frame = ctk.CTkFrame(form_frame)
        twilio_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            twilio_frame, 
            text="Twilio Settings:",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=10, pady=5)
        
        # SID
        sid_frame = ctk.CTkFrame(twilio_frame)
        sid_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(sid_frame, text="Account SID:").pack(side="left", padx=5)
        self.sid_entry = ctk.CTkEntry(sid_frame)
        self.sid_entry.pack(side="right", padx=5, fill="x", expand=True)
        self.sid_entry.insert(0, TWILIO_ACCOUNT_SID)
        
        # Auth Token
        token_frame = ctk.CTkFrame(twilio_frame)
        token_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(token_frame, text="Auth Token:").pack(side="left", padx=5)
        self.token_entry = ctk.CTkEntry(token_frame, show="*")
        self.token_entry.pack(side="right", padx=5, fill="x", expand=True)
        self.token_entry.insert(0, TWILIO_AUTH_TOKEN)
        
        # Sending Number
        number_frame = ctk.CTkFrame(twilio_frame)
        number_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(number_frame, text="Sending Number:").pack(side="left", padx=5)
        self.number_entry = ctk.CTkEntry(number_frame)
        self.number_entry.pack(side="right", padx=5, fill="x", expand=True)
        self.number_entry.insert(0, TWILIO_SENDING_NUMBER)
        
        # Save button
        ctk.CTkButton(
            form_frame, 
            text="Save Settings",
            command=self.save_settings
        ).pack(pady=20)
        
        self.save_status = ctk.CTkLabel(form_frame, text="")
        self.save_status.pack(pady=10)

    def update_volume(self, value):
        self.app.volume = value

    def save_settings(self):
        global TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_SENDING_NUMBER
        
        TWILIO_ACCOUNT_SID = self.sid_entry.get()
        TWILIO_AUTH_TOKEN = self.token_entry.get()
        TWILIO_SENDING_NUMBER = self.number_entry.get()
        
        # Reinitialize Twilio client
        try:
            self.app.safety_system.twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            self.save_status.configure(text="Settings saved successfully!", text_color="green")
        except Exception as e:
            self.save_status.configure(text=f"Twilio error: {str(e)}", text_color="red")

# ===== MAIN APPLICATION =====
if __name__ == "__main__":
    app = App()
    app.mainloop()
