11-Mode Blink Studio (Python & MediaPipe)

This project is an advanced computer vision web application that uses your webcam to detect eye blinks in real-time. It uses Google MediaPipe for millisecond-accurate blink detection (resolving issues with fast blinks) and DeepFace for AI age/emotion analysis.

Features (The 11 Modes)

Basic Counter: Simple blink counting using Eye Aspect Ratio (EAR).

Driver Safety: Detects drowsiness (eyes closed > 1.5s) and triggers a visual alarm.

Focus Tracker: Calculates an attention score based on how often you look away or close your eyes.

Liveness Check: Security challenge that verifies humanity by asking you to blink a specific number of times.

Health Coach: Implements the 20-20-20 rule to prevent eye strain (Demo: 20-second cycles).

Morse Code: Decodes blinks into text (Short blink = Dot, Long blink = Dash).

Dino Game: Controls the Chrome Dino game (Blink = Jump/Spacebar).

Mouse Click: Controls your computer mouse (Blink = Left Click).

Smart Home: Simulates an IoT light toggle (Double Blink = Trigger).

Data Graph: Displays a live "Blinks Per Minute" chart on the video feed.

Age & Emotion AI: Uses Deep Learning to estimate age and facial expression (Happy, Sad, Neutral, etc.).

Prerequisites

Python 3.10 or 3.11.

Visual Studio Code.

Webcam.

(Note: Haar Cascade XML files are no longer required as we upgraded to MediaPipe Mesh Detection.)

Setup Instructions

1. Install Dependencies

Open your VS Code Terminal and run:

Windows:

py -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt


Mac/Linux:

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt


Note: The first time you use Mode 11, it will download large AI models (approx 500MB). Please be patient.

2. Run the Application

Start the server:

python app.py


Then open http://127.0.0.1:5000 in your web browser.

Usage Guide for Special Modes

🦕 Dino Game Mode

Open Chrome and go to chrome://dino.

Select Mode 7 (Dino Game) in the Blink Studio.

Click back onto the Dino game window to give it focus.

Blink to Jump!

🖱️ Mouse Click Mode

Select Mode 8 (Mouse Click).

Blink to trigger a Left Click.

Safety Note: Move your mouse quickly to any corner of the screen to abort control.

🏠 Smart Home Mode

Select Mode 9 (Smart Home).

Perform a Double Blink (two blinks within 0.6 seconds).

🤖 Mode 11 (Age & Emotion)

Select Mode 11.

Wait for "Scanning..." to change to a result.

Note: AI analysis runs once every 3 seconds to keep the video smooth.

If you see "MODULE MISSING", ensure you installed deepface via requirements.