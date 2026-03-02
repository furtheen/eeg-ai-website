EEG AI Module – Industrial Automation

Description:
This software module performs AI-based classification of EEG band power
features and generates control commands for ESP32-based industrial automation.

Folder Structure:
- models/ : Trained AI model and label encoder
- app/    : Main AI execution file
- requirements.txt : Python dependencies

How to Run:
1. Install Python 3.9 or above
2. Open Command Prompt inside EEG_AI_Module
3. Install dependencies:
   pip install -r requirements.txt
4. Connect ESP32 via USB
5. Open app/run_ai_control.py
6. Update COM port number
7. Run:
   python app/run_ai_control.py

Input:
EEG Band Power Values:
[delta, theta, alpha, beta]

Output:
Control Commands:
START / STOP / SLOW / EMERGENCY

Note:
Replace simulated EEG values with real values from BioAmp EXG Pill.
