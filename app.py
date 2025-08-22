from flask import Flask, render_template, request, redirect, url_for, session, jsonify,flash
from flask import send_from_directory
from flask import Blueprint
from flask_cors import CORS
import mysql.connector
import os
import base64
import cv2
import numpy as np
from datetime import datetime
import pickle
import hashlib
from werkzeug.security import generate_password_hash, check_password_hash
import traceback
import bcrypt,pickle
from donate import init_donation_module 
from ai_chatbot import chatbot
# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
from ai_chatbot import SeniorAssistantChatbot
from flask_mail import Mail
from extensions import mail
from forgot_password import forgot_bp

app = Flask(__name__)
CORS(app)
init_donation_module(app)

app.config.update(
    MAIL_SERVER='smtp.gmail.com',
    MAIL_PORT=587,
    MAIL_USE_TLS=True,
    MAIL_USERNAME='kalyankumar.muli64@gmail.com',
    MAIL_PASSWORD='eeoj mwkv frnv gpxj'
)
# Initialize shared Mail instance after config is set
mail.init_app(app)

# Register blueprints
app.register_blueprint(forgot_bp,url_prefix='/forgot')
app.secret_key = '74bddaf8c7546ec4a7ad1fa95bea79af0a050aa6a78428d51dfd8ed53957'

for rule in app.url_map.iter_rules():
    print(rule, "->", rule.endpoint)


# Database config (environment-driven)
MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "Ch@1t@ny@1234")

# Reward configuration
ACCEPT_REWARD_COINS = int(os.environ.get("ACCEPT_REWARD_COINS", "10"))

db_config = {
    "host": MYSQL_HOST,
    "user": MYSQL_USER,
    "password": MYSQL_PASSWORD,
    "database": "senior_registration_db"
}

student_db_config = {
    "host": MYSQL_HOST,
    "user": MYSQL_USER,
    "password": MYSQL_PASSWORD,
    "database": "student_registration_db"
}

def get_student_db_connection():
    return mysql.connector.connect(**student_db_config)


# Load face detection models (lazy; avoid loading at import time)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROTOTXT_PATH = os.path.join(BASE_DIR, "deploy.prototxt")
CAFFE_MODEL_PATH = os.path.join(BASE_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
OPENFACE_MODEL_PATH = os.path.join(BASE_DIR, "openface_nn4.small2.v1.t7")

face_detector = None
face_recognizer = None

def _download_file(url: str, dest_path: str, retries: int = 3) -> bool:
    import urllib.request
    from shutil import move
    import tempfile
    import time
    for attempt in range(1, retries + 1):
        tmp_path = os.path.join(tempfile.gettempdir(), f"{os.path.basename(dest_path)}.{os.getpid()}.{int(time.time()*1000)}.tmp")
        try:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            with urllib.request.urlopen(url) as response:
                expected = response.headers.get('Content-Length')
                expected_len = int(expected) if expected and expected.isdigit() else None
                with open(tmp_path, 'wb') as out_file:
                    total = 0
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        out_file.write(chunk)
                        total += len(chunk)
                if expected_len is not None and total != expected_len:
                    raise IOError(f"Size mismatch: got {total}, expected {expected_len}")
            # atomic move into destination folder (handles OneDrive locks better)
            try:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
            except Exception:
                pass
            move(tmp_path, dest_path)
            return True
        except Exception as e:
            print(f"Model download failed (attempt {attempt}/{retries}): {url} -> {dest_path}: {e}")
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            # brief backoff to avoid AV/OneDrive locks
            time.sleep(0.8 * attempt)
    return False

def ensure_models():
    need = []
    if not os.path.exists(PROTOTXT_PATH):
        need.append(("https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt", PROTOTXT_PATH))
    if not os.path.exists(CAFFE_MODEL_PATH):
        need.append(("https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel", CAFFE_MODEL_PATH))
    if not os.path.exists(OPENFACE_MODEL_PATH):
        need.append(("https://storage.cmusatyalab.org/openface-models/nn4.small2.v1.t7", OPENFACE_MODEL_PATH))
    ok = True
    for url, path in need:
        print(f"Downloading model: {os.path.basename(path)}")
        if not _download_file(url, path):
            # retry once more with the same URL after deleting any partial file
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
            if not _download_file(url, path):
                ok = False
    return ok

def _net_is_empty(net) -> bool:
    try:
        return bool(net.empty())
    except Exception:
        # If API differs, conservatively assume not empty if object exists
        return False

def load_models_if_needed():
    global face_detector, face_recognizer
    if face_detector is not None and face_recognizer is not None:
        return True
    # Attempt to ensure models exist
    ensure_models()
    try:
        # Load Caffe face detector
        if os.path.exists(PROTOTXT_PATH) and os.path.exists(CAFFE_MODEL_PATH):
            try:
                face_detector = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFE_MODEL_PATH)
                if _net_is_empty(face_detector):
                    raise RuntimeError('Caffe detector loaded empty')
            except Exception:
                # re-download both files once
                try:
                    if os.path.exists(PROTOTXT_PATH):
                        os.remove(PROTOTXT_PATH)
                except Exception:
                    pass
                try:
                    if os.path.exists(CAFFE_MODEL_PATH):
                        os.remove(CAFFE_MODEL_PATH)
                except Exception:
                    pass
                ensure_models()
                face_detector = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFE_MODEL_PATH)

        # Load Torch face recognizer
        if os.path.exists(OPENFACE_MODEL_PATH):
            try:
                face_recognizer = cv2.dnn.readNetFromTorch(OPENFACE_MODEL_PATH)
                if _net_is_empty(face_recognizer):
                    raise RuntimeError('OpenFace recognizer loaded empty')
            except Exception:
                try:
                    if os.path.exists(OPENFACE_MODEL_PATH):
                        os.remove(OPENFACE_MODEL_PATH)
                except Exception:
                    pass
                if _download_file("https://storage.cmusatyalab.org/openface-models/nn4.small2.v1.t7", OPENFACE_MODEL_PATH):
                    face_recognizer = cv2.dnn.readNetFromTorch(OPENFACE_MODEL_PATH)
        return face_detector is not None and not _net_is_empty(face_detector) and face_recognizer is not None and not _net_is_empty(face_recognizer)
    except Exception as e:
        print(f"Model load error: {e}")
        face_detector = None
        face_recognizer = None
        return False

def get_student_db_connection():
    return mysql.connector.connect(**student_db_config)
def get_senior_db_connection():
    return mysql.connector.connect(**db_config)
def setup_database():
    try:
        conn = mysql.connector.connect(host=MYSQL_HOST, user=MYSQL_USER, password=MYSQL_PASSWORD)
        cursor = conn.cursor()

        # -------------------------
        # Senior Database
        # -------------------------
       # Senior Registration Database
        cursor.execute("CREATE DATABASE IF NOT EXISTS senior_registration_db")
        cursor.execute("USE senior_registration_db")

# Seniors Table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS seniors (
            id INT AUTO_INCREMENT PRIMARY KEY,
            full_name VARCHAR(255) NOT NULL,
            email VARCHAR(255) UNIQUE NOT NULL,
            age INT NOT NULL CHECK (age >= 60),
            gender ENUM('Male','Female','Other','Prefer not to say') NOT NULL,
            -- Optional: keep password here if you want; otherwise drop this column.
            password VARCHAR(255) NULL,
            govt_id_proof LONGBLOB,
            face_image LONGBLOB,
            face_encoding LONGBLOB,
            accepted_terms TINYINT(1) NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB
    """)

        # -------------------------
        # Student Database
        # -------------------------
        cursor.execute("CREATE DATABASE IF NOT EXISTS student_registration_db")
        cursor.execute("USE student_registration_db")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INT AUTO_INCREMENT PRIMARY KEY,
                full_name VARCHAR(255) NOT NULL,
                username VARCHAR(255) UNIQUE NOT NULL,
                email VARCHAR(255) UNIQUE NOT NULL,
                hashed_password VARCHAR(255) NOT NULL,
                age INT NOT NULL,
                gender VARCHAR(50) NOT NULL,
                college_name VARCHAR(255) NOT NULL,
                college_id_proof LONGBLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        print("Both databases set up successfully")

    except mysql.connector.Error as err:
        print(f"Database Error: {err}")
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()


setup_database()

def detect_faces(image):
    if not load_models_if_needed():
        raise RuntimeError("Face models unavailable. Ensure network access or place model files in the app directory.")
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, 
                                (300, 300), (104.0, 177.0, 123.0))
    face_detector.setInput(blob)
    detections = face_detector.forward()
    
    faces = []
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)
            
            face = image[startY:endY, startX:endX]
            faces.append((startX, startY, endX, endY, face))
    
    return faces

def get_face_embedding(face):
    if not load_models_if_needed():
        raise RuntimeError("Face models unavailable. Ensure network access or place model files in the app directory.")
    face_blob = cv2.dnn.blobFromImage(face, 1.0 / 255, 
                                     (96, 96), (0, 0, 0), swapRB=True, crop=False)
    face_recognizer.setInput(face_blob)
    embedding = face_recognizer.forward()
    return embedding.flatten()

def process_face_image(face_image):
    try:
        # Convert base64 to numpy array
        face_bytes = base64.b64decode(face_image.split(',')[1])
        nparr = np.frombuffer(face_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Detect faces
        faces = detect_faces(img)
        if len(faces) == 0:
            return None, None
            
        # Get the first face found
        (startX, startY, endX, endY, face) = faces[0]
        
        # Get face embedding
        face_embedding = get_face_embedding(face)
        face_embedding = face_embedding.astype(np.float16)  # reduce size
        return pickle.dumps(face_embedding), face_bytes
    except Exception as e:
        print(f"Error processing face: {e}")
        return None, None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

# Services page
@app.route('/services')
def services():
    return render_template('services.html')

# Help / Contact page
@app.route('/help')
def help_page():
    return render_template('help.html')


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    bot_response = chatbot.generate_response(user_message)
    return jsonify({'response': bot_response})

@app.route('/submit_banking_assistance', methods=['POST'])
def submit_banking_assistance():
    try:
        data = request.json
        senior_name = data.get('name')
        senior_phone = data.get('phone')
        senior_address = data.get('address')
        assistance_type = data.get('type')
        preferred_time = data.get('time')
        details = data.get('details')
        senior_id = session.get('user_id') or data.get('seniorId')
        
        if not all([senior_name, senior_phone, senior_address]):
            return jsonify({"success": False, "message": "Missing required fields"}), 400
        
        # Create task in student backend database
        conn = student_backend_get_db_connection()
        cursor = conn.cursor()
        
        task_id = str(uuid.uuid4())
        senior_info = f"senior_id:{senior_id or ''}; Senior: {senior_name}, Phone: {senior_phone}, Address: {senior_address}"
        
        cursor.execute('''
            INSERT INTO tasks (id, title, status, senior_info, details, scheduled_time, location)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        ''', (
            task_id,
            f"Banking Assistance - {assistance_type}",
            'new',
            senior_info,
            details or "Banking assistance requested",
            preferred_time,
            senior_address
        ))
        
        conn.commit()
        print(f"Banking assistance task created successfully: {task_id}")
        cursor.close()
        conn.close()
        
        return jsonify({
            "success": True, 
            "message": "Banking assistance request submitted successfully",
            "task_id": task_id
        })
        
    except Exception as e:
        print(f"Banking assistance submission error: {str(e)}")
        return jsonify({"success": False, "message": f"Submission failed: {str(e)}"}), 500


def _normalize_datetime(dt_str):
    try:
        if not dt_str:
            return None
        val = dt_str.replace('T', ' ')
        # Add seconds if missing
        if len(val) == 16:
            val = val + ':00'
        return val
    except Exception:
        return None


def _create_generic_task(title, senior_name, senior_phone, senior_address, details, preferred_time, location=None, senior_id=None):
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    task_id = str(uuid.uuid4())
    senior_prefix = f"senior_id:{senior_id}; " if senior_id else ""
    senior_info = f"{senior_prefix}Senior: {senior_name}, Phone: {senior_phone}, Address: {senior_address}"
    cursor.execute('''
        INSERT INTO tasks (id, title, status, senior_info, details, scheduled_time, location)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    ''', (
        task_id,
        title,
        'new',
        senior_info,
        details or '',
        _normalize_datetime(preferred_time),
        location or senior_address
    ))
    conn.commit()
    cursor.close()
    conn.close()
    return task_id


@app.route('/submit_hospital_assistance', methods=['POST'])
def submit_hospital_assistance():
    try:
        data = request.json or {}
        senior_name = data.get('name')
        senior_phone = data.get('phone')
        senior_address = data.get('address')
        assistance_type = data.get('type')  # from hospital-type
        preferred_time = data.get('time')
        details = data.get('details')
        senior_id = session.get('user_id') or data.get('seniorId')
        
        if not all([senior_name, senior_phone, senior_address]):
            return jsonify({"success": False, "message": "Missing required fields"}), 400
        
        title = f"Hospital Visit - {assistance_type}" if assistance_type else "Hospital Visit"
        # prepend senior_id token into details for traceability
        details = (details or '')
        task_id = _create_generic_task(title, senior_name, senior_phone, senior_address, details, preferred_time, senior_id=senior_id)
        return jsonify({"success": True, "message": "Hospital assistance submitted", "task_id": task_id})
    except Exception as e:
        print(f"Hospital assistance submission error: {str(e)}")
        return jsonify({"success": False, "message": f"Submission failed: {str(e)}"}), 500


@app.route('/submit_ride_assistance', methods=['POST'])
def submit_ride_assistance():
    try:
        data = request.json or {}
        senior_name = data.get('name')
        senior_phone = data.get('phone')
        senior_address = data.get('address')
        ride_type = data.get('type')  # from ride-type
        preferred_time = data.get('time')
        details = data.get('details')
        senior_id = session.get('user_id') or data.get('seniorId')
        if not all([senior_name, senior_phone, senior_address]):
            return jsonify({"success": False, "message": "Missing required fields"}), 400
        title = f"Need a Ride - {ride_type}" if ride_type else "Need a Ride"
        details = (details or '')
        task_id = _create_generic_task(title, senior_name, senior_phone, senior_address, details, preferred_time, senior_id=senior_id)
        return jsonify({"success": True, "message": "Ride assistance submitted", "task_id": task_id})
    except Exception as e:
        print(f"Ride assistance submission error: {str(e)}")
        return jsonify({"success": False, "message": f"Submission failed: {str(e)}"}), 500


@app.route('/submit_grocery_assistance', methods=['POST'])
def submit_grocery_assistance():
    try:
        data = request.json or {}
        senior_name = data.get('name')
        senior_phone = data.get('phone')
        senior_address = data.get('address')
        assistance_type = data.get('type')  # from grocery-type
        preferred_time = data.get('time')
        details = data.get('details')
        senior_id = session.get('user_id') or data.get('seniorId')
        if not all([senior_name, senior_phone, senior_address]):
            return jsonify({"success": False, "message": "Missing required fields"}), 400
        title = f"Grocery Help - {assistance_type}" if assistance_type else "Grocery Help"
        details = (details or '')
        task_id = _create_generic_task(title, senior_name, senior_phone, senior_address, details, preferred_time, senior_id=senior_id)
        return jsonify({"success": True, "message": "Grocery assistance submitted", "task_id": task_id})
    except Exception as e:
        print(f"Grocery assistance submission error: {str(e)}")
        return jsonify({"success": False, "message": f"Submission failed: {str(e)}"}), 500


def senior_hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def senior_verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))

@app.route("/senior_register", methods=["GET", "POST"])
def senior_register():
    if request.method == "POST":
        try:
            # -----------------------------
            # Get form data
            # -----------------------------
            full_name = request.form.get("fullName")
            email = request.form.get("email")
            age = request.form.get("age")
            gender = request.form.get("gender")
            password = request.form.get("password")
            accepted_terms = request.form.get("accepted_terms") == "1"
            
            # Get files
            govt_id_proof = request.files.get("idProof")
            face_image_data = request.form.get("faceImage")
            
            # -----------------------------
            # Validation
            # -----------------------------
            if not all([full_name, email, age, gender, password, govt_id_proof, face_image_data]):
                return jsonify({"success": False, "message": "All fields are required"}), 400

            try:
                age = int(age)
                if age < 60:
                    return jsonify({"success": False, "message": "You must be 60 or above"}), 400
            except ValueError:
                return jsonify({"success": False, "message": "Age must be a number"}), 400

            if not accepted_terms:
                return jsonify({"success": False, "message": "You must accept the Terms & Conditions"}), 400

            # -----------------------------
            # Hash password
            # -----------------------------
            hashed_pw = senior_hash_password(password)

            # -----------------------------
            # Process face image (base64)
            # -----------------------------
            face_encoding_np, face_bytes = process_face_image(face_image_data)
            if face_encoding_np is None:
                return jsonify({"success": False, "message": "Face detection failed - please try again"}), 400

            # -----------------------------
            # Process ID proof and compress images
            # -----------------------------
            id_proof_bytes = govt_id_proof.read()
            
            # Compress ID proof image if possible
            try:
                nparr = np.frombuffer(id_proof_bytes, np.uint8)
                img_id = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img_id is not None:
                    max_dim = 1024
                    h, w = img_id.shape[:2]
                    scale = min(max_dim / w, max_dim / h, 1.0)
                    if scale < 1.0:
                        img_id = cv2.resize(img_id, (int(w * scale), int(h * scale)))
                    _, id_proof_bytes = cv2.imencode('.jpg', img_id, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    id_proof_bytes = id_proof_bytes.tobytes()
            except Exception as e:
                print("ID proof not an image, storing raw bytes:", e)

            # Compress face image
            try:
                nparr = np.frombuffer(face_bytes, np.uint8)
                img_face = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                _, face_bytes = cv2.imencode('.jpg', img_face, [cv2.IMWRITE_JPEG_QUALITY, 80])
                face_bytes = face_bytes.tobytes()
            except Exception as e:
                print("Face image compression failed, storing original bytes:", e)

            # -----------------------------
            # Database connection
            # -----------------------------
            conn = get_senior_db_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT DATABASE();")
            db_name = cursor.fetchone()[0]
            print("Connected to database:", db_name)

            # -----------------------------
            # Insert into seniors table
            # -----------------------------
            sql = """
                INSERT INTO seniors
                (full_name, email, age, gender, password, govt_id_proof, face_image, face_encoding, accepted_terms)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            params = (full_name, email, age, gender, hashed_pw, id_proof_bytes, face_bytes, face_encoding_np, 1)

            print("SQL Query:", sql)
            print("Params sizes (bytes):", len(id_proof_bytes), len(face_bytes), len(face_encoding_np))

            cursor.execute(sql, params)
            conn.commit()
            print("Registration successful!")

            # After successful insertion
            return jsonify({"success": True, "redirect": url_for("o_login")})


        except mysql.connector.Error as e:
            traceback.print_exc()
            flash(f"MySQL Error: {str(e)}", "error")
            return redirect(url_for("senior_register"))

        except Exception as e:
            print(f"Unexpected error: {str(e)}")
            return jsonify({"success": False, "message": "Registration failed. Please try again."}), 500

        finally:
            if 'cursor' in locals(): 
                cursor.close()
            if 'conn' in locals() and conn.is_connected():
                conn.close()

    return render_template("o_register.html")



def tracker_exec(cursor, sql, params):
    """Tiny SQL logger to the console; masks password-like fields."""
    def mask(v, k=None):
        if k and ("pass" in k.lower() or "password" in k.lower()):
            return "***MASKED***"
        return v
    if isinstance(params, dict):
        safe = {k: mask(v, k) for k, v in params.items()}
    elif isinstance(params, (list, tuple)):
        # We don't know param names; just mask strings that look like hashes
        safe = tuple("***MASKED***" if (isinstance(v, str) and len(v) >= 20) else v for v in params)
    else:
        safe = params
    print("\n[SQL]", sql, "\n[PARAMS]", safe, "\n")
    cursor.execute(sql, params)

@app.route('/face_login', methods=['POST'])
def face_login():
    if 'faceImage' not in request.json:
        return jsonify({"success": False, "message": "No face image provided"}), 400
    
    face_image = request.json['faceImage']
    
    try:
        # Process the login face image
        face_encoding, _ = process_face_image(face_image)
        if not face_encoding:
            return jsonify({"success": False, "message": "Face detection failed"}), 400
        
        # Get all stored face encodings from seniors table
        conn = get_senior_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT id, full_name, email, face_encoding FROM seniors WHERE face_encoding IS NOT NULL")
        seniors = cursor.fetchall()
        
        # Convert login face encoding
        login_embedding = pickle.loads(face_encoding)
        
        for senior in seniors:
            if senior['face_encoding']:  # Make sure face_encoding exists
                stored_embedding = pickle.loads(senior['face_encoding'])
                
                # Compare faces
                distance = np.linalg.norm(login_embedding - stored_embedding)
                if distance < 0.6:  # Threshold for face matching
                    # Store user in session
                    session['user_id'] = senior['id']
                    session['username'] = senior['email']  # Using email as username
                    session['full_name'] = senior['full_name']
                    
                    return jsonify({
                        "success": True,
                        "message": "Login successful",
                        "redirect": url_for('senior_dashboard')  # Changed to senior_dashboard
                    })
        
        return jsonify({"success": False, "message": "No matching face found"}), 401
    
    except Exception as e:
        print(f"Face Login Error: {str(e)}")
        return jsonify({"success": False, "message": f"Login failed: {str(e)}"}), 500
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
  
            conn.close()
@app.route('/password_login', methods=['POST'])
def password_login():
    if not request.json or 'username' not in request.json or 'password' not in request.json:
        return jsonify({"success": False, "message": "Username and password required"}), 400
    
    username = request.json['username']
    password = request.json['password']
    
    try:
        conn = get_senior_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Look up senior by email (since that's what you have in seniors table)
        cursor.execute("SELECT * FROM seniors WHERE email = %s", (username,))
        senior = cursor.fetchone()
        
        if not senior:
            return jsonify({"success": False, "message": "Invalid credentials"}), 401
        
        # Verify password using your custom senior_verify_password function
        if senior_verify_password(password, senior['password']):
            # Store user in session
            session['user_id'] = senior['id']
            session['username'] = senior['email']  # Using email as username
            session['full_name'] = senior['full_name']
            
            return jsonify({
                "success": True,
                "message": "Login successful",
                "redirect": url_for('senior_dashboard')  # Changed to senior_dashboard
            })
        else:
            return jsonify({"success": False, "message": "Invalid credentials"}), 401
    
    except Exception as e:
        print(f"Password Login Error: {str(e)}")
        return jsonify({"success": False, "message": f"Login failed: {str(e)}"}), 500
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

@app.route('/student_dashboard')
def student_dashboard():
    if 'username' not in session:
        return redirect(url_for('s_login'))
    
    return render_template('student_dashboard.html', 
                         username=session.get('username'),
                         full_name=session.get('full_name'))

@app.route('/o_login', methods=['GET', 'POST'])
def o_login():
    if request.method == 'POST':
        # Handle organizer login logic here
        return redirect(url_for('organizer_dashboard'))
    return render_template('o_login.html')

import base64
from werkzeug.security import generate_password_hash

@app.route('/student_register', methods=['GET', 'POST'])
def student_register():
    if request.method == 'POST':
        try:
            data = request.get_json()
            if not data:
                return jsonify({"success": False, "message": "No data received"}), 400

            # Extract form data
            full_name = data.get('fullName')
            username = data.get('username')
            email = data.get('email')
            password = data.get('password')
            confirm_password = data.get('confirmPassword')
            age = data.get('age')
            gender = data.get('gender')
            college_name = data.get('collegeName')
            college_id_proof = data.get('collegeIdProof')  # base64 encoded image

            # Validate required fields
            if not all([full_name, username, email, password, confirm_password, age, gender, college_name, college_id_proof]):
                return jsonify({"success": False, "message": "All fields are required"}), 400

            if password != confirm_password:
                return jsonify({"success": False, "message": "Passwords do not match"}), 400

            # Decode college ID proof from base64 to bytes
            try:
                college_id_proof_bytes = base64.b64decode(college_id_proof.split(',')[1])
            except Exception:
                return jsonify({"success": False, "message": "Invalid ID proof format"}), 400

            # Hash the password
            hashed_password = generate_password_hash(password, method='pbkdf2:sha256')



            # Store in database
            conn = get_student_db_connection()
            cursor = conn.cursor()

            # Insert into students table (college_id_proof as LONGBLOB)
            cursor.execute("""
                INSERT INTO students (full_name, username, email, hashed_password, age, gender, college_name, college_id_proof)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (full_name, username, email, hashed_password, age, gender, college_name, college_id_proof_bytes))

            conn.commit()

            return jsonify({
                "success": True,
                "message": "Student registration successful. Please log in.",
                "redirect": url_for('s_login')
            })

        except mysql.connector.Error as err:
            traceback.print_exc()
            return f"MySQL Error: {err.msg}"



        except Exception as e:
            print(f"Registration Error: {str(e)}")
            return jsonify({"success": False, "message": f"Registration failed: {str(e)}"}), 500
        finally:
            if 'conn' in locals() and conn.is_connected():
                cursor.close()
                conn.close()

    # GET request → Show registration page
    return render_template('s_register.html')

def hash_password(plain: str) -> str:
    return generate_password_hash(plain, method='pbkdf2:sha256', salt_length=16)

# use this when verifying passwords
def verify_password(plain: str, hashed: str) -> bool:
    return check_password_hash(hashed, plain)

@app.route('/s_login', methods=['GET', 'POST'])
def s_login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        # Check credentials from DB
        conn = get_student_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students WHERE username=%s OR email=%s", (username, username))
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if user and verify_password(password, user['hashed_password']):  
            session['username'] = user['username']
            session['full_name'] = user['full_name']
            return redirect(url_for('student_dashboard'))
        else:
            flash('Invalid username or password', 'error')
            return render_template('s_login.html')

    if 'username' in session:
        return redirect(url_for('student_dashboard'))
    return render_template('s_login.html')



@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('s_login'))

@app.route('/senior_dashboard')
def senior_dashboard():
    # Provide session-derived identifiers to the template if available
    senior_id = session.get('user_id')
    senior_user_key = f"senior{senior_id}" if senior_id else None
    return render_template('senior_dashboard.html', senior_id=senior_id, senior_user_key=senior_user_key)


@app.route('/organizer_dashboard')
def organizer_dashboard():
    if 'username' not in session:
        return redirect(url_for('o_login'))
    return render_template('organizer_dashboard.html',
                           username=session.get('username'))


@app.route('/debug_db')
def debug_db():
    senior_conn = None
    senior_cursor = None
    user_conn = None
    user_cursor = None
    try:
        # Seniors from senior_registration_db
        senior_conn = get_senior_db_connection()
        senior_cursor = senior_conn.cursor(dictionary=True)
        senior_cursor.execute("SELECT id, full_name, age, gender, created_at FROM seniors")
        seniors = senior_cursor.fetchall()

        # Users from student_time_bank (senior backend schema)
        user_conn = senior_backend_get_db_connection()
        user_cursor = user_conn.cursor(dictionary=True)
        user_cursor.execute("SELECT id, name, user_type, created_at FROM users")
        users = user_cursor.fetchall()
        
        return jsonify({
            "success": True,
            "seniors": seniors,
            "users": users
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})
    finally:
        try:
            if senior_cursor:
                senior_cursor.close()
        finally:
            try:
                if senior_conn and senior_conn.is_connected():
                    senior_conn.close()
            except Exception:
                pass
        try:
            if user_cursor:
                user_cursor.close()
        finally:
            try:
                if user_conn and user_conn.is_connected():
                    user_conn.close()
            except Exception:
                pass



# -----------------------------
# Student Backend (Blueprint)
# -----------------------------

student_api = Blueprint('student_api', __name__)

# Simple API key for demo auth (set API_KEY env var to override)
import uuid
from werkzeug.utils import secure_filename

STUDENT_API_KEY = os.environ.get('API_KEY', 'devkey')

@student_api.before_request
def student_check_api_key():
    # Allow GET and OPTIONS without API key. Require X-API-KEY for state-changing requests under this blueprint.
    if request.method in ('POST', 'PUT', 'DELETE'):
        # allow static file serving and uploads without key for this blueprint
        if request.path.startswith('/student_backend/uploads') or request.path in ('/student_backend/', '/student_backend/student_dashboard.html'):
            return None
        key = request.headers.get('X-API-KEY')
        if key != STUDENT_API_KEY:
            return jsonify({'error': 'Unauthorized - missing or invalid X-API-KEY header'}), 401

# Configuration
STUDENT_UPLOAD_FOLDER = 'uploads'
STUDENT_PROFILE_PIC_FOLDER = os.path.join(STUDENT_UPLOAD_FOLDER, 'profile_pics')
STUDENT_CERT_FOLDER = os.path.join(STUDENT_UPLOAD_FOLDER, 'certifications')
STUDENT_TASK_MEDIA_FOLDER = os.path.join(STUDENT_UPLOAD_FOLDER, 'task_media')

STUDENT_ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'pdf', 'mp4'}

app.config['STUDENT_UPLOAD_FOLDER'] = STUDENT_UPLOAD_FOLDER
app.config['STUDENT_PROFILE_PIC_FOLDER'] = STUDENT_PROFILE_PIC_FOLDER
app.config['STUDENT_CERT_FOLDER'] = STUDENT_CERT_FOLDER
app.config['STUDENT_TASK_MEDIA_FOLDER'] = STUDENT_TASK_MEDIA_FOLDER

# Ensure upload folders exist
os.makedirs(STUDENT_PROFILE_PIC_FOLDER, exist_ok=True)
os.makedirs(STUDENT_CERT_FOLDER, exist_ok=True)
os.makedirs(STUDENT_TASK_MEDIA_FOLDER, exist_ok=True)

# MySQL Configuration (student backend schema)
student_backend_db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'Ch@1t@ny@1234',
    'database': 'senior_time_bank'
}

def student_backend_get_db_connection():
    return mysql.connector.connect(**student_backend_db_config)

def student_allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in STUDENT_ALLOWED_EXTENSIONS

def student_backend_create_tables():
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS students (
                      id VARCHAR(50) PRIMARY KEY,
                      name VARCHAR(100),
                      grade VARCHAR(50),
                      school VARCHAR(100),
                      email VARCHAR(100),
                      phone VARCHAR(20),
                      profile_image VARCHAR(255),
                      coins INT DEFAULT 0,
                      rating FLOAT DEFAULT 0,
                      completed_tasks INT DEFAULT 0,
                      hours_volunteered FLOAT DEFAULT 0)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS tasks (
                      id VARCHAR(50) PRIMARY KEY,
                      student_id VARCHAR(50),
                      title VARCHAR(100),
                      status ENUM('new', 'upcoming', 'completed', 'rejected', 'cancelled'),
                      senior_info TEXT,
                      location TEXT,
                      details TEXT,
                      scheduled_time DATETIME,
                      completed_date DATETIME,
                      time_spent FLOAT,
                      coins_earned INT,
                      feedback TEXT,
                      rating INT,
                      FOREIGN KEY (student_id) REFERENCES students(id))''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS certifications (
                      id VARCHAR(50) PRIMARY KEY,
                      student_id VARCHAR(50),
                      name VARCHAR(100),
                      organization VARCHAR(100),
                      issue_date DATE,
                      expiry_date DATE,
                      cert_number VARCHAR(100),
                      file_path VARCHAR(255),
                      FOREIGN KEY (student_id) REFERENCES students(id))''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS location_history (
                      id VARCHAR(50) PRIMARY KEY,
                      student_id VARCHAR(50),
                      latitude FLOAT,
                      longitude FLOAT,
                      accuracy FLOAT,
                      timestamp DATETIME,
                      task_id VARCHAR(50),
                      FOREIGN KEY (student_id) REFERENCES students(id),
                      FOREIGN KEY (task_id) REFERENCES tasks(id))''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS interests (
                      student_id VARCHAR(50),
                      interest VARCHAR(50),
                      PRIMARY KEY (student_id, interest),
                      FOREIGN KEY (student_id) REFERENCES students(id))''')
    cursor.close()
    conn.close()


STUDENT_DB_AVAILABLE = False

def student_backend_init_db():
    global STUDENT_DB_AVAILABLE
    try:
        tmp_conn = mysql.connector.connect(
            host=student_backend_db_config['host'],
            user=student_backend_db_config['user'],
            password=student_backend_db_config['password'],
            connection_timeout=5
        )
        tmp_conn.autocommit = True
        tmp_cursor = tmp_conn.cursor()
        tmp_cursor.execute(f"CREATE DATABASE IF NOT EXISTS {student_backend_db_config['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        tmp_cursor.close()
        tmp_conn.close()
        student_backend_create_tables()
        STUDENT_DB_AVAILABLE = True
        try:
            conn = student_backend_get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''INSERT IGNORE INTO students (id, name) VALUES (%s, %s)''', ('student123', 'Demo Student'))
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as seed_err:
            print('Warning: could not seed default student:', seed_err)
    except mysql.connector.Error as e:
        STUDENT_DB_AVAILABLE = False
        print('MySQL initialization failed for student backend:', e)

def sb_db_get_student(student_id):
    if not STUDENT_DB_AVAILABLE:
        return None
    conn = student_backend_get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('SELECT * FROM students WHERE id = %s', (student_id,))
    student = cursor.fetchone()
    cursor.close()
    conn.close()
    return student

def sb_db_upsert_student(student_id, data):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''INSERT INTO students (id, name, grade, school, email, phone)
                      VALUES (%s, %s, %s, %s, %s, %s)
                      ON DUPLICATE KEY UPDATE
                      name = VALUES(name),
                      grade = VALUES(grade),
                      school = VALUES(school),
                      email = VALUES(email),
                      phone = VALUES(phone)''',
                   (student_id, data.get('name'), data.get('grade'),
                    data.get('school'), data.get('email'), data.get('phone')))
    conn.commit()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('SELECT * FROM students WHERE id = %s', (student_id,))
    row = cursor.fetchone()
    cursor.close()
    conn.close()
    return row

def sb_db_update_profile_image(student_id, image_path):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('UPDATE students SET profile_image = %s WHERE id = %s', (image_path, student_id))
    conn.commit()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('SELECT * FROM students WHERE id = %s', (student_id,))
    student = cursor.fetchone()
    cursor.close()
    conn.close()
    return student

def sb_db_get_certifications(student_id):
    if not STUDENT_DB_AVAILABLE:
        return []
    conn = student_backend_get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('SELECT * FROM certifications WHERE student_id = %s', (student_id,))
    certs = cursor.fetchall()
    cursor.close()
    conn.close()
    return certs

def sb_db_add_certification(student_id, data):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''INSERT INTO certifications 
                      (id, student_id, name, organization, issue_date, expiry_date, cert_number)
                      VALUES (%s, %s, %s, %s, %s, %s, %s)''',
                   (str(datetime.now().timestamp()), student_id, data['name'], data['organization'],
                    data['issue_date'], data.get('expiry_date'), data.get('cert_number', '')))
    conn.commit()
    cursor.close()
    conn.close()
    return {'status': 'success'}

def sb_db_get_tasks(student_id):
    if not STUDENT_DB_AVAILABLE:
        print("Database not available")
        return {'new': [], 'upcoming': [], 'completed': []}
    conn = student_backend_get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('SELECT * FROM tasks WHERE student_id IS NULL AND status = "new"')
    new_tasks = cursor.fetchall()
    print(f"Found {len(new_tasks)} new tasks")
    cursor.execute('SELECT * FROM tasks WHERE student_id = %s AND status = "upcoming"', (student_id,))
    upcoming_tasks = cursor.fetchall()
    cursor.execute('SELECT * FROM tasks WHERE student_id = %s AND status = "completed"', (student_id,))
    completed_tasks = cursor.fetchall()
    cursor.close()
    conn.close()
    return {'new': new_tasks, 'upcoming': upcoming_tasks, 'completed': completed_tasks}

def sb_db_accept_task(task_id, student_id):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    # Assign task to student
    cursor.execute('UPDATE tasks SET student_id = %s, status = "upcoming" WHERE id = %s', (student_id, task_id))
    # Award accept reward coins immediately (optional UX incentive)
    cursor.execute('UPDATE students SET coins = coins + %s WHERE id = %s', (ACCEPT_REWARD_COINS, student_id))
    # Fetch updated balance
    cursor.execute('SELECT coins FROM students WHERE id = %s', (student_id,))
    row = cursor.fetchone()
    new_balance = int(row[0]) if row and row[0] is not None else None
    conn.commit()
    cursor.close()
    conn.close()
    return {'status': 'success', 'coins_awarded': ACCEPT_REWARD_COINS, 'new_balance': new_balance}

def sb_db_update_task_status(task_id, student_id, status):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('UPDATE tasks SET status = %s WHERE id = %s AND student_id = %s', (status, task_id, student_id))
    conn.commit()
    cursor.close()
    conn.close()
    return {'status': 'success'}

def sb_db_submit_task_feedback(task_id, data):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''UPDATE tasks SET 
                      status = "completed",
                      completed_date = %s,
                      time_spent = %s,
                      feedback = %s,
                      rating = %s
                      WHERE id = %s AND student_id = %s''',
                   (datetime.now(), data['timeSpent'], data['feedback'],
                    data.get('rating', 5), task_id, data['studentId']))
    cursor.execute('''UPDATE students SET 
                      completed_tasks = completed_tasks + 1,
                      hours_volunteered = hours_volunteered + %s,
                      coins = coins + %s
                      WHERE id = %s''',
                   (data['timeSpent'], int(float(data['timeSpent']) * 100), data['studentId']))
    conn.commit()
    cursor.close()
    conn.close()
    return {'status': 'success'}

def sb_db_save_location(data):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    lat = data.get('lat', data.get('latitude'))
    lng = data.get('lng', data.get('longitude'))
    acc = data.get('accuracy')
    cursor.execute('''INSERT INTO location_history 
                      (id, student_id, latitude, longitude, accuracy, timestamp) 
                      VALUES (%s, %s, %s, %s, %s, %s)''',
                   (str(datetime.now().timestamp()), data['studentId'],
                    lat, lng, acc, datetime.now()))
    conn.commit()
    cursor.close()
    conn.close()
    return {'status': 'success'}

def sb_db_get_location_history(student_id):
    if not STUDENT_DB_AVAILABLE:
        return []
    conn = student_backend_get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('SELECT * FROM location_history WHERE student_id = %s ORDER BY timestamp DESC', (student_id,))
    history = cursor.fetchall()
    cursor.close()
    conn.close()
    return history

def sb_db_get_interests(student_id):
    if not STUDENT_DB_AVAILABLE:
        return []
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT interest FROM interests WHERE student_id = %s', (student_id,))
    interests = [row[0] for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return interests

def sb_db_set_interests(student_id, interests):
    if not STUDENT_DB_AVAILABLE:
        raise RuntimeError('Database unavailable')
    conn = student_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM interests WHERE student_id = %s', (student_id,))
    for interest in interests:
        cursor.execute('INSERT INTO interests (student_id, interest) VALUES (%s, %s)', (student_id, interest))
    conn.commit()
    cursor.close()
    conn.close()
    return {'status': 'success'}

# API Routes (student backend)
@student_api.route('/api/tasks', methods=['POST'])
def sb_create_task_from_senior():
    data = request.get_json() or {}
    required_fields = ['type', 'preferred_date', 'preferred_time']
    if not all(field in data and data[field] for field in required_fields):
        return jsonify({'error': 'Missing required fields'}), 400
    try:
        conn = student_backend_get_db_connection()
        cursor = conn.cursor()
        task_id = str(uuid.uuid4())
        scheduled = f"{data.get('preferred_date','')} {data.get('preferred_time','')}" if data.get('preferred_date') else None
        cursor.execute('''
            INSERT INTO tasks (id, title, status, senior_info, details, scheduled_time, location)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        ''', (
            task_id,
            data.get('type') or data.get('title'),
            'new',
            data.get('senior_info', ''),
            data.get('details', ''),
            scheduled,
            data.get('location', '')
        ))
        conn.commit()
        cursor.close()
        conn.close()
        return jsonify({'message': 'Task created successfully', 'task_id': task_id}), 201
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@student_api.route('/api/students/<student_id>', methods=['GET', 'PUT'])
def sb_student_profile(student_id):
    if request.method == 'GET':
        student = sb_db_get_student(student_id)
        if student is None:
            return jsonify({'error': 'Student not found or DB unavailable'}), 404
        return jsonify(student)
    else:
        if not STUDENT_DB_AVAILABLE:
            return jsonify({'error': 'Database unavailable. Fix DB connection to store profile.'}), 500
        data = request.get_json()
        try:
            updated_student = sb_db_upsert_student(student_id, data)
            return jsonify(updated_student)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

@student_api.route('/api/students/<student_id>/picture', methods=['POST'])
def sb_upload_profile_picture(student_id):
    if not STUDENT_DB_AVAILABLE:
        return jsonify({'error': 'Database unavailable. Fix DB connection to store profile picture path.'}), 500
    if 'profile_pic' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['profile_pic']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file and student_allowed_file(file.filename):
        filename = secure_filename(f"{student_id}_{datetime.now().timestamp()}.{file.filename.rsplit('.', 1)[1].lower()}")
        filepath = os.path.join(app.config['STUDENT_PROFILE_PIC_FOLDER'], filename)
        file.save(filepath)
        public_path = f"/student_backend/uploads/profile_pics/{filename}"
        try:
            updated_student = sb_db_update_profile_image(student_id, public_path)
            return jsonify(updated_student)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    return jsonify({'error': 'File type not allowed'}), 400

@student_api.route('/api/location', methods=['POST'])
def sb_share_location():
    if not STUDENT_DB_AVAILABLE:
        return jsonify({'error': 'Database unavailable. Fix DB connection to save location.'}), 500
    data = request.get_json()
    try:
        result = sb_db_save_location(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@student_api.route('/api/location/<student_id>', methods=['GET'])
def sb_get_location_history(student_id):
    history = sb_db_get_location_history(student_id)
    return jsonify(history)

@student_api.route('/api/tasks/<student_id>', methods=['GET'])
def sb_get_student_tasks(student_id):
    tasks = sb_db_get_tasks(student_id)
    return jsonify(tasks)

@student_api.route('/api/tasks/<task_id>/accept', methods=['POST'])
def sb_accept_task(task_id):
    data = request.get_json() or {}
    student_id = data.get('studentId') or request.args.get('studentId')
    if not student_id:
        return jsonify({'error': 'studentId required'}), 400
    try:
        result = sb_db_accept_task(task_id, student_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@student_api.route('/api/tasks/<task_id>/<action>', methods=['POST'])
def sb_task_action(task_id, action):
    data = request.get_json() or {}
    student_id = data.get('studentId') or request.args.get('studentId')
    if not student_id:
        return jsonify({'error': 'studentId required'}), 400
    if action not in ('reject', 'cancel'):
        return jsonify({'error': 'invalid action'}), 400
    status = 'rejected' if action == 'reject' else 'cancelled'
    try:
        result = sb_db_update_task_status(task_id, student_id, status)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API Routes (student backend)
@student_api.route('/api/tasks/<task_id>/confirm', methods=['POST'])
def sb_student_confirm_task(task_id):
    data = request.get_json() or {}
    student_id = data.get('studentId') or request.args.get('studentId')
    if not student_id:
        return jsonify({'error': 'studentId required'}), 400
    try:
        result = sb_db_update_task_status(task_id, student_id, 'completed')
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@student_api.route('/api/tasks/<task_id>/feedback', methods=['POST'])
def sb_submit_task_feedback(task_id):
    data = request.get_json() or {}
    if not data.get('studentId') or 'timeSpent' not in data or 'feedback' not in data:
        return jsonify({'error': 'studentId, timeSpent and feedback are required'}), 400
    try:
        result = sb_db_submit_task_feedback(task_id, data)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@student_api.route('/api/tasks/<task_id>/media', methods=['POST'])
def sb_upload_task_media(task_id):
    if 'photo' not in request.files and 'video' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
    try:
        if 'photo' in request.files and request.files['photo'].filename != '':
            photo = request.files['photo']
            if photo and student_allowed_file(photo.filename):
                filename = secure_filename(f"{task_id}photo{datetime.now().timestamp()}.{photo.filename.rsplit('.', 1)[1].lower()}")
                filepath = os.path.join(app.config['STUDENT_TASK_MEDIA_FOLDER'], filename)
                photo.save(filepath)
        if 'video' in request.files and request.files['video'].filename != '':
            video = request.files['video']
            if video and student_allowed_file(video.filename):
                filename = secure_filename(f"{task_id}video{datetime.now().timestamp()}.{video.filename.rsplit('.', 1)[1].lower()}")
                filepath = os.path.join(app.config['STUDENT_TASK_MEDIA_FOLDER'], filename)
                video.save(filepath)
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@student_api.route('/api/certifications/<student_id>', methods=['GET'])
def sb_get_student_certifications(student_id):
    certs = sb_db_get_certifications(student_id)
    return jsonify(certs)

@student_api.route('/api/certifications/<student_id>', methods=['POST'])
def sb_add_certification(student_id):
    data = request.get_json()
    result = sb_db_add_certification(student_id, data)
    return jsonify(result)

@student_api.route('/api/certifications/<student_id>/upload', methods=['POST'])
def sb_upload_certification_file(student_id):
    if 'cert_file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['cert_file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file and student_allowed_file(file.filename):
        filename = secure_filename(f"{student_id}_{datetime.now().timestamp()}.{file.filename.rsplit('.', 1)[1].lower()}")
        filepath = os.path.join(app.config['STUDENT_CERT_FOLDER'], filename)
        file.save(filepath)
        return jsonify({'file_path': f"/student_backend/uploads/certifications/{filename}"})
    return jsonify({'error': 'File type not allowed'}), 400

@student_api.route('/', methods=['GET'])
def sb_serve_index():
    return render_template('student_dashboard.html')

@student_api.route('/student_dashboard.html', methods=['GET'])
def sb_serve_dashboard():
    return render_template('student_dashboard.html')

@student_api.route('/senior', methods=['GET'])
def sb_serve_senior():
    return render_template('senior_dashboard.html')

@student_api.route('/uploads/<path:filename>')
def sb_uploaded_file(filename):
    return send_from_directory(app.config['STUDENT_UPLOAD_FOLDER'], filename)

app.register_blueprint(student_api, url_prefix='/student_backend')


# -----------------------------
# Senior Backend (Blueprint)
# -----------------------------

senior_api = Blueprint('senior_api', __name__)

SENIOR_API_KEY = os.environ.get('API_KEY', 'devkey')

@senior_api.before_request
def senior_check_api_key():
    if request.method in ('POST', 'PUT', 'DELETE'):
        # allow some routes without API key
        whitelist = {
            '/senior_backend/',
            '/senior_backend/senior_dashboard.html',
            '/senior_backend/api/tasks',
            '/senior_backend/api/location',
            '/senior_backend/api/senior_profile',
        }
        if request.path.startswith('/senior_backend/uploads') or any(request.path.startswith(p) for p in whitelist):
            return None
        key = request.headers.get('X-API-KEY')
        if key != SENIOR_API_KEY:
            return jsonify({'error': 'Unauthorized - missing or invalid X-API-KEY header'}), 401

def senior_backend_get_db_connection():
    return mysql.connector.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database="senior_time_bank"
    )

def senior_backend_init_db():
    conn = senior_backend_get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id VARCHAR(36) PRIMARY KEY,
        name VARCHAR(100) NOT NULL,
        age INT,
        phone VARCHAR(20),
        address VARCHAR(255),
        user_type ENUM('senior','student') NOT NULL,
        created_at DATETIME NOT NULL
    )
    ''')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS tasks (
        id VARCHAR(50) PRIMARY KEY,
        student_id VARCHAR(50),
        title VARCHAR(100),
        status ENUM('new', 'upcoming', 'completed', 'rejected', 'cancelled') DEFAULT 'new',
        senior_info TEXT,
        location TEXT,
        details TEXT,
        scheduled_time DATETIME,
        completed_date DATETIME,
        time_spent FLOAT,
        coins_earned INT,
        feedback TEXT,
        rating INT
    )
    ''')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS notifications (
        id VARCHAR(36) PRIMARY KEY,
        user_id VARCHAR(36) NOT NULL,
        message TEXT NOT NULL,
        is_read TINYINT(1) DEFAULT 0,
        created_at DATETIME NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )
    ''')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS contact_messages (
        id VARCHAR(36) PRIMARY KEY,
        senior_id VARCHAR(36),
        name VARCHAR(100),
        phone VARCHAR(20),
        message TEXT,
        created_at DATETIME NOT NULL
    )
    ''')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS senior_location_history (
        id VARCHAR(50) PRIMARY KEY,
        senior_id VARCHAR(36) NOT NULL,
        latitude FLOAT,
        longitude FLOAT,
        accuracy FLOAT,
        timestamp DATETIME NOT NULL,
        FOREIGN KEY (senior_id) REFERENCES users(id)
    )
    ''')
    # Seed initial data
    cursor.execute('''
    INSERT IGNORE INTO users (id, name, age, phone, address, user_type, created_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ''', ('senior1', 'Ramesh Kumar', 72, '9876543210',
          '123 Senior Lane, Hyderabad', 'senior', datetime.now()))
    cursor.execute('''
    INSERT IGNORE INTO users (id, name, age, phone, address, user_type, created_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ''', ('student1', 'Rahul Sharma', 22, '8765432109',
          '456 College Road, Hyderabad', 'student', datetime.now()))
    cursor.execute('''
    INSERT IGNORE INTO users (id, name, age, phone, address, user_type, created_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ''', ('student2', 'Priya Patel', 21, '7654321098',
          '789 University Ave, Hyderabad', 'student', datetime.now()))
    conn.commit()
    cursor.close()
    conn.close()

@senior_api.route('/api/tasks', methods=['POST'])
def senior_create_task():
    data = request.json
    required_fields = ['senior_id', 'type', 'preferred_date', 'preferred_time']
    if not all(field in data for field in required_fields):
        return jsonify({'error': 'Missing required fields'}), 400
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        task_id = str(uuid.uuid4())
        cursor.execute('''
        INSERT INTO tasks (id, title, status, senior_info, details, scheduled_time)
        VALUES (%s, %s, %s, %s, %s, %s)
        ''', (
            task_id,
            data.get('type') or data.get('title'),
            'new',
            data.get('senior_info', ''),
            data.get('details', ''),
            f"{data.get('preferred_date','')} {data.get('preferred_time','')}" if data.get('preferred_date') else None
        ))
        cursor.execute('SELECT id FROM users WHERE user_type="student"')
        students = cursor.fetchall()
        for s in students:
            cursor.execute('''
            INSERT INTO notifications (id, user_id, message, created_at)
            VALUES (%s, %s, %s, %s)
            ''', (
                str(uuid.uuid4()),
                s['id'],
                f"New task available: {data['type']}",
                datetime.now()
            ))
        conn.commit()
        return jsonify({'message': 'Task created successfully', 'task_id': task_id}), 201
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            if cursor:
                cursor.close()
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

@senior_api.route('/', methods=['GET'])
def senior_serve_index():
    return render_template('senior_dashboard.html', senior_id=session.get('user_id'))

@senior_api.route('/senior_dashboard.html', methods=['GET'])
def senior_serve_dashboard():
    return render_template('senior_dashboard.html', senior_id=session.get('user_id'))

@senior_api.route('/uploads/<path:filename>')
def senior_uploaded_file(filename):
    return send_from_directory(os.path.join(os.getcwd(), 'uploads'), filename)

@senior_api.route('/api/users/<user_id>/notifications', methods=['GET'])
def senior_get_user_notifications(user_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('''
        SELECT * FROM notifications
        WHERE user_id = %s
        ORDER BY created_at DESC
        LIMIT 10
        ''', (user_id,))
        notifications = cursor.fetchall()
        return jsonify(notifications), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            if cursor:
                cursor.close()
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

@senior_api.route('/api/senior/<senior_id>/tasks', methods=['GET'])
def senior_get_senior_tasks(senior_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('''
        SELECT * FROM tasks 
        WHERE senior_info LIKE %s
        ORDER BY scheduled_time DESC
        ''', (f'%{senior_id}%',))
        tasks = cursor.fetchall()
        formatted_tasks = {
            'new': [],
            'upcoming': [],
            'completed': [],
            'rejected': [],
            'cancelled': []
        }
        for task in tasks:
            if task['status'] in formatted_tasks:
                formatted_tasks[task['status']].append(task)
        return jsonify(formatted_tasks), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            if cursor:
                cursor.close()
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

@senior_api.route('/api/students', methods=['GET'])
def senior_get_all_students():
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('''
        SELECT * FROM users 
        WHERE user_type = 'student'
        ''')
        students = cursor.fetchall()
        return jsonify(students), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            if cursor:
                cursor.close()
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

@senior_api.route('/api/senior/<senior_id>', methods=['GET', 'PUT'])
def senior_profile_api(senior_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        if request.method == 'GET':
            cursor.execute('''
            SELECT * FROM users 
            WHERE id = %s AND user_type = 'senior'
            ''', (senior_id,))
            senior = cursor.fetchone()
            if not senior:
                return jsonify({'error': 'Senior not found'}), 404
            return jsonify(senior), 200
        else:
            data = request.json
            cursor.execute('''
            UPDATE users 
            SET name = %s, age = %s, phone = %s, address = %s 
            WHERE id = %s AND user_type = 'senior'
            ''', (data.get('name'), data.get('age'), data.get('phone'), 
                  data.get('address'), senior_id))
            conn.commit()
            cursor.execute('''
            SELECT * FROM users 
            WHERE id = %s AND user_type = 'senior'
            ''', (senior_id,))
            updated_senior = cursor.fetchone()
            return jsonify(updated_senior), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            cursor.close()
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

# Senior confirms their own request → move task from 'new' to 'upcoming'
@senior_api.route('/api/tasks/<task_id>/confirm', methods=['POST'])
def senior_confirm_task(task_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor()
        cursor.execute('UPDATE tasks SET status = %s WHERE id = %s', ('upcoming', task_id))
        conn.commit()
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            if cursor:
                cursor.close()
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

@senior_api.route('/api/tasks/<task_id>', methods=['GET', 'PUT', 'DELETE'])
def senior_manage_task(task_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        if request.method == 'GET':
            cursor.execute('''
            SELECT * FROM tasks 
            WHERE id = %s
            ''', (task_id,))
            task = cursor.fetchone()
            if not task:
                return jsonify({'error': 'Task not found'}), 404
            return jsonify(task), 200
        elif request.method == 'PUT':
            data = request.json
            cursor.execute('''
            UPDATE tasks 
            SET title = %s, details = %s, scheduled_time = %s, location = %s 
            WHERE id = %s
            ''', (data.get('title'), data.get('details'), 
                  data.get('scheduled_time'), data.get('location'), task_id))
            conn.commit()
            cursor.execute('''
            SELECT * FROM tasks 
            WHERE id = %s
            ''', (task_id,))
            updated_task = cursor.fetchone()
            return jsonify(updated_task), 200
        else:
            cursor.execute('''
            SELECT * FROM tasks 
            WHERE id = %s
            ''', (task_id,))
            task = cursor.fetchone()
            if not task:
                return jsonify({'error': 'Task not found'}), 404
            if task['status'] not in ['new']:
                return jsonify({'error': 'Cannot delete task that is already assigned or completed'}), 400
            cursor.execute('''
            DELETE FROM tasks 
            WHERE id = %s
            ''', (task_id,))
            conn.commit()
            return jsonify({'message': 'Task deleted successfully'}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        cursor.close()
        conn.close()

@senior_api.route('/api/student/<student_id>/details', methods=['GET'])
def senior_get_student_details(student_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('''
        SELECT * FROM users 
        WHERE id = %s AND user_type = 'student'
        ''', (student_id,))
        student = cursor.fetchone()
        if not student:
            return jsonify({'error': 'Student not found'}), 404
        cursor.execute('''
        SELECT * FROM tasks 
        WHERE student_id = %s AND status = 'completed'
        ''', (student_id,))
        completed_tasks = cursor.fetchall()
        total_rating = 0
        count = 0
        for task in completed_tasks:
            if task['rating']:
                total_rating += task['rating']
                count += 1
        avg_rating = total_rating / count if count > 0 else 0
        result = {
            'profile': student,
            'completed_tasks': completed_tasks,
            'avg_rating': avg_rating,
            'total_tasks_completed': count
        }
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        cursor.close()
        conn.close()

# Senior location endpoints (must be defined before blueprint registration)
@senior_api.route('/api/location', methods=['POST'])
def senior_share_location():
    try:
        data = request.get_json() or {}
        senior_id = data.get('seniorId') or session.get('user_id')
        if not senior_id:
            return jsonify({'error': 'seniorId required'}), 400
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''INSERT INTO senior_location_history (id, senior_id, latitude, longitude, accuracy, timestamp)
                          VALUES (%s, %s, %s, %s, %s, %s)''',
                       (str(datetime.now().timestamp()), senior_id, data.get('latitude'), data.get('longitude'), data.get('accuracy'), datetime.now()))
        conn.commit()
        cursor.close()
        conn.close()
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@senior_api.route('/api/location/<senior_id>', methods=['GET'])
def senior_get_location_history(senior_id):
    try:
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT * FROM senior_location_history WHERE senior_id = %s ORDER BY timestamp DESC', (senior_id,))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return jsonify(rows)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Contact message submission (from Contact page)
@app.route('/send_contact_message', methods=['POST'])
def send_contact_message():
    try:
        name = request.form.get('name')
        phone = request.form.get('phone')
        message = request.form.get('message')
        senior_id = session.get('user_id')
        conn = senior_backend_get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''INSERT INTO contact_messages (id, senior_id, name, phone, message, created_at)
                          VALUES (%s, %s, %s, %s, %s, %s)''',
                       (str(uuid.uuid4()), str(senior_id) if senior_id else None, name, phone, message, datetime.now()))
        conn.commit()
        cursor.close(); conn.close()
        return render_template('senior_dashboard.html', senior_id=senior_id)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

app.register_blueprint(senior_api, url_prefix='/senior_backend')

# Generic 404 handler: return JSON for API paths; plain text for pages
@app.errorhandler(404)
def not_found_error(e):
    path = request.path or ''
    if path.startswith('/student_backend/api') or path.startswith('/senior_backend/api'):
        return jsonify({'error': 'Not Found', 'path': path}), 404
    return '404 Not Found', 404

if __name__ == '__main__':
    # Ensure models exist (best-effort) without failing startup
    ensure_models()

    # Initialize merged backends' databases
    try:
        student_backend_init_db()
    except Exception as e:
        print('Student backend DB init warning:', e)
    try:
        senior_backend_init_db()
    except Exception as e:
        print('Senior backend DB init warning:', e)

    # Expose on all interfaces
    app.run(host='0.0.0.0', debug=True, port=5000)