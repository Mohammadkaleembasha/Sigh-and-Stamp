from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
import uuid
from werkzeug.utils import secure_filename

# Local detection function
from signatureandstamp import run_detection

UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
RUNS_FOLDER = os.path.join(os.getcwd(), 'runs')
ALLOWED_EXTENSIONS = { 'pdf' }

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RUNS_FOLDER, exist_ok=True)

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        unique_prefix = str(uuid.uuid4())[:8]
        saved_name = f"{unique_prefix}_{filename}"
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], saved_name)
        file.save(save_path)

        result = run_detection(save_path, workdir=RUNS_FOLDER)
        # Normalize paths for template static serving via /runs/<path:filename>
        for page in result['pages']:
            page['image_rel'] = os.path.relpath(page['image'], RUNS_FOLDER).replace('\\', '/')
            page['annotated_rel'] = os.path.relpath(page['annotated'], RUNS_FOLDER).replace('\\', '/')
        return render_template('results.html', result=result)
    return redirect(url_for('index'))

@app.route('/runs/<path:filename>')
def serve_runs(filename):
    return send_from_directory(RUNS_FOLDER, filename)

if __name__ == '__main__':
    # How to run locally:
    # 1) Install deps (ideally in a venv):
    #    pip install flask ultralytics pdf2image opencv-python-headless torch torchvision torchaudio
    # 2) Windows needs Poppler for pdf2image. Install from:
    #    https://github.com/oschwartz10612/poppler-windows/releases/ (add bin folder to PATH)
    # 3) Make sure your model weights exist at B:\S&Sdetect\PREDEFINED_MODEL\best.pt
    # 4) Start server: python app.py
    # 5) Open http://127.0.0.1:5000/ and upload a PDF
    app.run(host='0.0.0.0', port=5000, debug=True)


