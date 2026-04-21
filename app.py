import numpy as np
import cv2
import time
import sys
import os
import random
import pyautogui 
import requests  
import threading 
from flask import Flask, render_template, Response
from flask_cors import CORS 


# --- Import MediaPipe ---
import mediapipe as mp

# --- DeepFace Import ---
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except Exception as e:
    DEEPFACE_AVAILABLE = False
    print(f"WARNING: DeepFace/TensorFlow failed to load: {e}")

app = Flask(__name__)
CORS(app) 
pyautogui.FAILSAFE = True

# --- MediaPipe Configuration ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Utility: Morse Code ---
MORSE_CODE_DICT = { '.-':'A', '-...':'B', '-.-.':'C', '-..':'D', '.':'E', 
                    '..-.':'F', '--.':'G', '....':'H', '..':'I', '.---':'J', 
                    '-.-':'K', '.-..':'L', '--':'M', '-.':'N', '---':'O', 
                    '.--.':'P', '--.-':'Q', '.-.':'R', '...':'S', '-':'T', 
                    '..-':'U', '...-':'V', '.--':'W', '-..-':'X', '-.--':'Y', 
                    '--..':'Z', '-----':'0', '.----':'1', '..---':'2', 
                    '...--':'3', '....-':'4', '.....':'5', '-....':'6', 
                    '--...':'7', '---..':'8', '----.':'9' }

class VideoCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        if not self.video.isOpened():
             self.video = None 
        
        # --- Shared State ---
        self.mode = "BASIC"
        self.blink_start_time = 0 
        self.total_blinks = 0
        
        # New State for MediaPipe Logic
        self.eyes_closed = False
        self.EAR_THRESHOLD = 0.26 
        
        # --- Mode-Specific Variables ---
        self.drowsy_start = 0
        self.focus_start = 0
        self.distraction_time = 0
        self.is_distracted = False
        self.distract_start = 0
        self.liveness_target = 0
        self.liveness_count = 0
        self.liveness_start = 0
        self.liveness_state = "IDLE"
        self.health_start = time.time()
        self.health_break_active = False
        self.morse_buffer = ""
        self.decoded_text = ""
        self.last_action_time = 0
        self.iot_trigger_count = 0
        self.iot_last_trigger = 0
        self.blink_history = [] 

        # --- Deep Learning (Async State) ---
        self.deep_analyze_timer = 0
        self.cached_age = "??"
        self.cached_emotion = "Align Face..."
        self.deep_processing = False 

    def __del__(self):
        if self.video: self.video.release()

    def set_mode(self, new_mode):
        self.mode = new_mode
        self.total_blinks = 0
        self.blink_history = []
        
        if new_mode == "LIVENESS":
            self.liveness_target = random.randint(2, 4)
            self.liveness_count = 0
            self.liveness_start = time.time()
            self.liveness_state = "ACTIVE"
        elif new_mode == "FOCUS":
            self.focus_start = time.time()
            self.distraction_time = 0
        elif new_mode == "HEALTH":
            self.health_start = time.time()
        elif new_mode == "MORSE":
            self.morse_buffer = ""
            self.decoded_text = ""
        elif new_mode == "AGE_EMOTION":
            self.cached_age = "??"
            self.cached_emotion = "Align Face..."
            self.deep_processing = False
            
        print(f"Switched to mode: {new_mode}")

    def calculate_ear(self, landmarks, indices, w, h):
        p1 = landmarks[indices[0]]
        p4 = landmarks[indices[3]]
        dist_h = np.linalg.norm(np.array([p1.x*w, p1.y*h]) - np.array([p4.x*w, p4.y*h]))
        p2 = landmarks[indices[1]]
        p6 = landmarks[indices[5]]
        dist_v1 = np.linalg.norm(np.array([p2.x*w, p2.y*h]) - np.array([p6.x*w, p6.y*h]))
        p3 = landmarks[indices[2]]
        p5 = landmarks[indices[4]]
        dist_v2 = np.linalg.norm(np.array([p3.x*w, p3.y*h]) - np.array([p5.x*w, p5.y*h]))
        return (dist_v1 + dist_v2) / (2.0 * dist_h)

    def _async_deep_analyze(self, face_img):
        """Run DeepFace in a separate thread to prevent video freezing."""
        print("Starting DeepFace analysis in background...")
        try:
            # Run analysis
            results = DeepFace.analyze(face_img, actions=['age', 'emotion'], enforce_detection=False, silent=True)
            if results:
                self.cached_age = str(results[0]['age'])
                self.cached_emotion = str(results[0]['dominant_emotion'])
                print(f"Analysis Complete: Age {self.cached_age}, Emotion {self.cached_emotion}")
        except Exception as e:
            print(f"DeepFace Async Error: {e}")
            self.cached_emotion = "Error"
        finally:
            self.deep_processing = False

    def get_frame(self):
        if not self.video: return None
        ret, frame = self.video.read()
        if not ret: return None

        frame = cv2.flip(frame, 1) 
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        current_time = time.time()

        # --- MEDIAPIPE PROCESSING ---
        results = face_mesh.process(rgb_frame)
        
        face_detected = False
        blink_just_detected = False
        ear = 0.0

        if results.multi_face_landmarks:
            face_detected = True
            mesh_points = results.multi_face_landmarks[0].landmark
            
            # Calculate Face Bounds
            x_min, x_max = w, 0
            y_min, y_max = h, 0
            for pt in mesh_points:
                x, y = int(pt.x * w), int(pt.y * h)
                if x < x_min: x_min = x
                if x > x_max: x_max = x
                if y < y_min: y_min = y
                if y > y_max: y_max = y
            
            # --- CRITICAL FIX: Clamp coordinates to be within image bounds ---
            # If the face is partially off-screen, these can be negative or > w/h
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(w, x_max)
            y_max = min(h, y_max)
            
            if self.mode in ["BASIC", "DRIVER", "LIVENESS", "AGE_EMOTION"]:
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            left_indices = [33, 160, 158, 133, 153, 144]
            right_indices = [362, 385, 387, 263, 373, 380]
            left_ear = self.calculate_ear(mesh_points, left_indices, w, h)
            right_ear = self.calculate_ear(mesh_points, right_indices, w, h)
            ear = (left_ear + right_ear) / 2.0

            if ear < self.EAR_THRESHOLD:
                if not self.eyes_closed:
                    self.eyes_closed = True
                    self.blink_start_time = current_time
            else:
                if self.eyes_closed:
                    self.eyes_closed = False
                    self.total_blinks += 1
                    blink_just_detected = True
                    self.blink_start_time = 0
            
            if self.mode == "BASIC":
                cv2.putText(frame, f"EAR: {ear:.2f}", (500, 30), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 1)

        # --- MODE SPECIFIC LOGIC ---
        cv2.putText(frame, f"MODE: {self.mode}", (20, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)

        if self.mode == "BASIC":
            cv2.putText(frame, f"Blinks: {self.total_blinks}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        elif self.mode == "DRIVER":
            is_drowsy = self.eyes_closed and (self.blink_start_time > 0) and ((current_time - self.blink_start_time) > 1.5)
            if is_drowsy:
                cv2.putText(frame, "!!! DROWSINESS ALERT !!!", (50, 200), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)
                cv2.rectangle(frame, (0,0), (640,480), (0,0,255), 10)
            else:
                cv2.putText(frame, "Status: Awake", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        elif self.mode == "FOCUS":
            is_drowsy = self.eyes_closed and (self.blink_start_time > 0) and ((current_time - self.blink_start_time) > 2.0)
            is_currently_distracted = (not face_detected) or is_drowsy
            if is_currently_distracted:
                if not self.is_distracted:
                    self.is_distracted = True
                    self.distract_start = current_time
                cv2.putText(frame, "DISTRACTED!", (20, 150), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
            else:
                if self.is_distracted:
                    self.distraction_time += (current_time - self.distract_start)
                    self.is_distracted = False
            total_time = current_time - self.focus_start
            actual_focus_time = total_time - self.distraction_time
            if self.is_distracted: actual_focus_time -= (current_time - self.distract_start)
            score = int((actual_focus_time / total_time) * 100) if total_time > 1 else 100
            cv2.putText(frame, f"Focus Score: {score}%", (20, 80), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 0) if score > 80 else (0,0,255), 2)

        elif self.mode == "LIVENESS":
            elapsed = current_time - self.liveness_start
            if self.liveness_state == "ACTIVE":
                cv2.putText(frame, f"Challenge: BLINK {self.liveness_target} TIMES", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, f"Count: {self.liveness_count}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                if blink_just_detected: self.liveness_count += 1
                if self.liveness_count >= self.liveness_target: self.liveness_state = "SUCCESS"
                if elapsed > 10: self.liveness_state = "FAILED"
            elif self.liveness_state == "SUCCESS":
                cv2.putText(frame, "ACCESS GRANTED", (50, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 0), 3)
            elif self.liveness_state == "FAILED":
                cv2.putText(frame, "ACCESS DENIED", (50, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)

        elif self.mode == "HEALTH":
            session_time = current_time - self.health_start
            if session_time > 20 and not self.health_break_active:
                self.health_break_active = True
                self.health_start = current_time 
            if self.health_break_active:
                cv2.rectangle(frame, (0,0), (640,480), (255,0,0), 5)
                cv2.putText(frame, "TAKE A BREAK!", (150, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)
                if session_time > 20: 
                    self.health_break_active = False
                    self.health_start = current_time
            else:
                cv2.putText(frame, f"Next Break: {20 - int(session_time)}s", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        elif self.mode == "MORSE":
            if blink_just_detected: pass 
            if self.eyes_closed: pass
            else:
                if blink_just_detected: self.morse_buffer += "." 
            decoded_char = MORSE_CODE_DICT.get(self.morse_buffer, "")
            cv2.putText(frame, f"Buffer: {self.morse_buffer}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, "Short Blink = Dot (.)", (20, 450), cv2.FONT_HERSHEY_PLAIN, 1, (200,200,200), 1)

        elif self.mode in ["DINO", "MOUSE"]:
            status_text = "DINO MODE: Blink=Jump" if self.mode == "DINO" else "MOUSE: Blink=Click"
            cv2.putText(frame, status_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if blink_just_detected:
                if (current_time - self.last_action_time) > 0.2: 
                    if self.mode == "DINO": pyautogui.press('space')
                    else: pyautogui.click()
                    self.last_action_time = current_time
                    cv2.putText(frame, "ACTION!", (300, 240), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 255, 0), 4)

        elif self.mode == "SMART_HOME":
            cv2.putText(frame, "Double Blink = Toggle Light", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if blink_just_detected:
                if (current_time - self.iot_last_trigger) < 0.6: self.iot_trigger_count += 1
                else: self.iot_trigger_count = 1
                self.iot_last_trigger = current_time
            if self.iot_trigger_count == 2:
                cv2.putText(frame, "LIGHT TOGGLED", (200, 240), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 3)
                print("IOT REQUEST SENT") 
                self.iot_trigger_count = 0 

        elif self.mode == "GRAPH":
            if blink_just_detected: self.blink_history.append(current_time)
            self.blink_history = [t for t in self.blink_history if (current_time - t) < 60]
            bpm = len(self.blink_history)
            cv2.putText(frame, f"Blinks Per Minute: {bpm}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
            bar_width = int(bpm * 5)
            cv2.rectangle(frame, (50, 400), (50 + bar_width, 430), (255, 0, 255), -1)

        # 11. AGE & EMOTION (Async)
        elif self.mode == "AGE_EMOTION":
            if DEEPFACE_AVAILABLE:
                cv2.putText(frame, f"Age: {self.cached_age}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Emotion: {self.cached_emotion.upper()}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                
                # Check timer
                if face_detected and not self.deep_processing and (current_time - self.deep_analyze_timer) > 2.0:
                    self.deep_analyze_timer = current_time
                    self.deep_processing = True
                    self.cached_emotion = "Analyzing..." # Visual feedback
                    
                    # Create ROI copy
                    face_roi = rgb_frame[y_min:y_max, x_min:x_max].copy()
                    
                    if face_roi.size > 0:
                        t = threading.Thread(target=self._async_deep_analyze, args=(face_roi,))
                        t.start()
            else:
                cv2.putText(frame, "MODULE MISSING/ERROR", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()

cam = VideoCamera()

def gen(camera):
    if camera is None: return 
    while True:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.01) 
            continue
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen(cam), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/set_mode/<mode>', methods=['POST'])
def set_mode_route(mode):
    if cam: cam.set_mode(mode)
    return "OK", 200

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True, threaded=True)