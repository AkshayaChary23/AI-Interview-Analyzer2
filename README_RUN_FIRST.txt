AI Interview Analyzer - Run Instructions

1) Install Python 3.12
2) Open this folder in VS Code
3) Open terminal in this folder
4) Run:

py -3.12 -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py

Notes:
- Use Chrome browser
- Allow webcam and microphone
- Best Python version: 3.12
- This version keeps transcript input stable inside Streamlit while webcam + mic permissions are active
