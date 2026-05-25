from flask import Flask, render_template, Response, request, redirect, url_for, jsonify, flash, session, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import numpy as np
import pandas as pd
import os
import csv
import time
import datetime
import sqlite3
from PIL import Image
import pyttsx3
import threading
import glob
from datetime import datetime as dt

app = Flask(__name__)
app.secret_key = "face_recognition_attendance_system"

# SQLAlchemy Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    role = db.Column(db.String(20), nullable=False)
    created_at = db.Column(db.DateTime, default=dt.utcnow)

    subjects = db.relationship('Subject', backref='creator', lazy=True)
    enrollments = db.relationship('Enrollment', backref='user', lazy=True)
    resources = db.relationship('Resource', backref='creator', lazy=True)

class Subject(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    subject_code = db.Column(db.String(20), unique=True, nullable=False)
    subject_name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    created_by = db.Column(db.Integer, db.ForeignKey('user.id'))
    created_at = db.Column(db.DateTime, default=dt.utcnow)

    enrollments = db.relationship('Enrollment', backref='subject', lazy=True)
    resources = db.relationship('Resource', backref='subject', lazy=True)

class Enrollment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    subject_id = db.Column(db.Integer, db.ForeignKey('subject.id'), nullable=False)
    enrollment_date = db.Column(db.DateTime, default=dt.utcnow)

    __table_args__ = (db.UniqueConstraint('user_id', 'subject_id', name='unique_enrollment'),)

class Resource(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    file_path = db.Column(db.String(255))
    subject_id = db.Column(db.Integer, db.ForeignKey('subject.id'), nullable=False)
    created_by = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=dt.utcnow)

# Initialize Database
def init_db():
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='admin').first():
            admin_password = generate_password_hash('admin123')
            admin_user = User(username='admin', password=admin_password, email='admin@example.com', role='admin')
            db.session.add(admin_user)
            db.session.commit()

# Global Variables
haarcasecade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
trainimagelabel_path = "./TrainingImageLabel/Trainner.yml"
trainimage_path = "./TrainingImage"
studentdetail_path = "./StudentDetails/studentdetails.csv"
attendance_path = "./Attendance"
resources_path = "./Resources"

# Create Directories
for path in [trainimage_path, "./StudentDetails", "./TrainingImageLabel", attendance_path, resources_path]:
    if not os.path.exists(path):
        os.makedirs(path)

# Create CSV File for Student Details
if not os.path.exists(studentdetail_path):
    with open(studentdetail_path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Enrollment", "Name", "UserId"])

# Helper Functions
def is_admin():
    return session.get('role') == 'admin'

def is_authenticated():
    return 'user_id' in session

def login_required(view):
    def wrapped_view(*args, **kwargs):
        if not is_authenticated():
            flash("Please login to access this page")
            return redirect(url_for('login'))
        return view(*args, **kwargs)
    wrapped_view.__name__ = view.__name__
    return wrapped_view

def admin_required(view):
    def wrapped_view(*args, **kwargs):
        if not is_authenticated():
            flash("Please login to access this page")
            return redirect(url_for('login'))
        if not is_admin():
            flash("Admin privileges required")
            return redirect(url_for('dashboard'))
        return view(*args, **kwargs)
    wrapped_view.__name__ = view.__name__
    return wrapped_view

def text_to_speech(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

def speak_flash(text):
    flash(text)
    threading.Thread(target=text_to_speech, args=(text,)).start()

def take_images(enrollment, name, user_id=None):
    if not enrollment or not name:
        return False, "Please provide both enrollment number and name!"
    try:
        cam = cv2.VideoCapture(0)
        detector = cv2.CascadeClassifier(haarcasecade_path)
        directory = f"{enrollment}_{name}"
        path = os.path.join(trainimage_path, directory)
        if os.path.exists(path):
            return False, "Student data already exists!"
        os.makedirs(path)
        sampleNum = 0
        while True:
            ret, img = cam.read()
            if not ret:
                break
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                sampleNum += 1
                img_path = os.path.join(path, f"{name}_{enrollment}_{sampleNum}.jpg")
                cv2.imwrite(img_path, gray[y:y+h, x:x+w])
            if sampleNum > 50:
                break
        cam.release()
        row = [enrollment, name, user_id if user_id else ""]
        with open(studentdetail_path, 'a+', newline='') as csvFile:
            writer = csv.writer(csvFile)
            writer.writerow(row)
        return True, f"Images saved successfully for Enrollment: {enrollment} Name: {name}"
    except Exception as e:
        return False, str(e)

def train_model():
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        detector = cv2.CascadeClassifier(haarcasecade_path)
        faces, ids = [], []
        for student_dir in os.listdir(trainimage_path):
            student_path = os.path.join(trainimage_path, student_dir)
            if os.path.isdir(student_path):
                for img_file in os.listdir(student_path):
                    img_path = os.path.join(student_path, img_file)
                    pil_img = Image.open(img_path).convert('L')
                    img_np = np.array(pil_img, 'uint8')
                    id = int(os.path.split(img_path)[-1].split("_")[1])
                    faces.append(img_np)
                    ids.append(id)
        if not faces:
            return False, "No faces found to train!"
        recognizer.train(faces, np.array(ids))
        recognizer.save(trainimagelabel_path)
        return True, "Model trained successfully!"
    except Exception as e:
        return False, str(e)

class VideoCamera(object):
    def __init__(self):
        self.video = cv2.VideoCapture(0)
    def __del__(self):
        self.video.release()
    def get_frame(self):
        ret, frame = self.video.read()
        if ret:
            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()
        return None
    def get_attendance_frame(self, subject):
        ret, img = self.video.read()
        if not ret:
            return None
        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(trainimagelabel_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = cv2.CascadeClassifier(haarcasecade_path).detectMultiScale(gray, 1.2, 5)
            df = pd.read_csv(studentdetail_path)
            attendance_data = {"Enrollment": [], "Name": [], "UserId": []}
            for (x, y, w, h) in faces:
                id, conf = recognizer.predict(gray[y:y+h, x:x+w])
                if conf < 70:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    student_info = df.loc[df['Enrollment'] == id]
                    if not student_info.empty:
                        name = student_info['Name'].values[0]
                        user_id = student_info['UserId'].values[0] if 'UserId' in student_info.columns else ""
                        if id not in attendance_data["Enrollment"]:
                            attendance_data["Enrollment"].append(id)
                            attendance_data["Name"].append(name)
                            attendance_data["UserId"].append(user_id)
                        cv2.putText(img, f"{name} ({id})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                else:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(img, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if attendance_data["Enrollment"]:
                self.save_attendance(subject, attendance_data)
            ret, jpeg = cv2.imencode('.jpg', img)
            return jpeg.tobytes()
        except Exception as e:
            print(f"Error in get_attendance_frame: {e}")
            ret, jpeg = cv2.imencode('.jpg', img)
            return jpeg.tobytes()
    def save_attendance(self, subject, attendance_data):
        try:
            df = pd.DataFrame(attendance_data)
            subject_path = os.path.join(attendance_path, subject)
            if not os.path.exists(subject_path):
                os.makedirs(subject_path)
            ts = time.time()
            date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
            timestamp = datetime.datetime.fromtimestamp(ts).strftime('%H-%M-%S')
            df[date] = 1
            filename = f"{subject}_{date}_{timestamp}.csv"
            file_path = os.path.join(subject_path, filename)
            df.to_csv(file_path, index=False)
        except Exception as e:
            print(f"Error saving attendance: {e}")

video_camera = None

def gen(camera):
    while True:
        frame = camera.get_frame()
        if frame:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

def gen_attendance(camera, subject):
    for _ in range(200):
        frame = camera.get_attendance_frame(subject)
        if frame:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
    yield (b'--frame\r\nContent-Type: text/html\r\n\r\n<script>window.location.href="/dashboard";</script>\r\n\r\n')

# Routes
@app.route('/')
def index():
    return render_template('landing.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        email = request.form.get('email')
        role = request.form.get('role', 'user')
        if not all([username, password, email]):
            flash("All fields are required")
            return redirect(url_for('register'))
        existing_user = User.query.filter((User.username == username) | (User.email == email)).first()
        if existing_user:
            flash("Username or email already exists")
            return redirect(url_for('register'))
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, password=hashed_password, email=email, role=role)
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful! Please login.")
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if not all([username, password]):
            flash("Username and password are required")
            return redirect(url_for('login'))
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['role'] = user.role
            flash(f"Welcome, {username}!")
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid username or password")
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out.")
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    return redirect(url_for('admin_dashboard') if is_admin() else url_for('user_dashboard'))

@app.route('/admin_dashboard')
@admin_required
def admin_dashboard():
    user_count = User.query.filter_by(role='user').count()
    subject_count = Subject.query.count()
    resource_count = Resource.query.count()
    student_count = len(pd.read_csv(studentdetail_path)) if os.path.exists(studentdetail_path) else 0
    return render_template('admin_dashboard.html', user_count=user_count, subject_count=subject_count,
                          resource_count=resource_count, student_count=student_count)

@app.route('/user_dashboard')
@login_required
def user_dashboard():
    user_id = session.get('user_id')
    enrollments = db.session.query(Subject.subject_code, Subject.subject_name, Subject.description, Enrollment.enrollment_date)\
                            .join(Enrollment, Subject.id == Enrollment.subject_id)\
                            .filter(Enrollment.user_id == user_id).all()
    attendance_stats = []
    for enrollment in enrollments:
        subject_code = enrollment.subject_code
        subject_path = os.path.join(attendance_path, subject_code)
        attendance_percentage = "N/A"
        try:
            df = pd.read_csv(studentdetail_path)
            user_row = df[df['UserId'] == str(user_id)]
            if not user_row.empty:
                enrollment_number = user_row['Enrollment'].values[0]
                if os.path.exists(subject_path):
                    csv_files = glob.glob(os.path.join(subject_path, f"{subject_code}_*.csv"))
                    if csv_files:
                        dataframes = [pd.read_csv(file) for file in csv_files]
                        combined_df = pd.concat(dataframes, ignore_index=True)
                        user_attendance = combined_df[combined_df['Enrollment'] == enrollment_number]
                        if not user_attendance.empty:
                            date_columns = [col for col in user_attendance.columns if col not in ['Enrollment', 'Name', 'UserId']]
                            if date_columns:
                                attendance_percentage = f"{user_attendance[date_columns].values[0].mean() * 100:.2f}%"
        except Exception as e:
            print(f"Error calculating attendance: {e}")
        attendance_stats.append({'subject_code': subject_code, 'subject_name': enrollment.subject_name,
                                 'attendance': attendance_percentage})
    return render_template('user_dashboard.html', enrollments=enrollments, attendance_stats=attendance_stats)

@app.route('/video_feed')
def video_feed():
    global video_camera
    if not video_camera:
        video_camera = VideoCamera()
    return Response(gen(video_camera), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register_face', methods=['GET', 'POST'])
@login_required
def register_face():
    if request.method == 'POST':
        enrollment = request.form.get('enrollment')
        name = request.form.get('name')
        user_id = session.get('user_id')
        success, message = take_images(enrollment, name, user_id)
        if success:
            speak_flash(message)
            return redirect(url_for('train_model_route'))
        else:
            flash(message)
            return redirect(url_for('register_face'))
    return render_template('register_face.html')

@app.route('/train_model_route', methods=['GET', 'POST'])
@login_required
def train_model_route():
    if request.method == 'POST':
        success, message = train_model()
        flash(message)
        return redirect(url_for('dashboard'))
    return render_template('train_model.html')

@app.route('/attendance', methods=['GET', 'POST'])
@login_required
def attendance_page():
    if request.method == 'POST':
        subject = request.form.get('subject')
        if subject:
            session['current_subject'] = subject
            return redirect(url_for('take_attendance', subject=subject))
        flash("Please enter a subject name!")
    subjects = Subject.query.with_entities(Subject.subject_code, Subject.subject_name).all()
    return render_template('attendance.html', subjects=subjects)


@app.route('/take_attendance/<subject>')
@login_required
def take_attendance(subject):
    global video_camera
    if not video_camera:
        video_camera = VideoCamera()
    return render_template('take_attendance.html', subject=subject)

@app.route('/attendance_feed/<subject>')
@login_required
def attendance_feed(subject):
    global video_camera
    if not video_camera:
        video_camera = VideoCamera()
    return Response(gen_attendance(video_camera, subject), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/view_attendance', methods=['GET', 'POST'])
@login_required
def view_attendance():
    if request.method == 'POST':
        subject = request.form.get('subject')
        if subject:
            subject_path = os.path.join(attendance_path, subject)
            if not os.path.exists(subject_path):
                flash(f"No attendance records found for {subject}")
                return redirect(url_for('view_attendance'))
            csv_files = glob.glob(os.path.join(subject_path, f"{subject}_*.csv"))
            if not csv_files:
                flash(f"No attendance records found for {subject}")
                return redirect(url_for('view_attendance'))
            dataframes = [pd.read_csv(file) for file in csv_files]
            combined_df = pd.concat(dataframes, ignore_index=True).drop_duplicates()
            combined_df.fillna(0, inplace=True)
            date_columns = [col for col in combined_df.columns if col not in ['Enrollment', 'Name', 'UserId']]
            if date_columns:
                combined_df['Attendance'] = combined_df[date_columns].mean(axis=1) * 100
                combined_df['Attendance'] = combined_df['Attendance'].round(2).astype(str) + '%'
            report_path = os.path.join(subject_path, "attendance_report.csv")
            combined_df.to_csv(report_path, index=False)
            return render_template('attendance_report.html', subject=subject, columns=combined_df.columns.tolist(),
                                  data=combined_df.values.tolist())
    subjects = Subject.query.with_entities(Subject.subject_code, Subject.subject_name).all()
    return render_template('view_attendance.html', subjects=subjects)

@app.route('/students')
@login_required
def students():
    try:
        df = pd.read_csv(studentdetail_path)
        if not is_admin():
            user_id = session.get('user_id')
            df = df[df['UserId'] == str(user_id)]
        return render_template('students.html', columns=df.columns.tolist(), data=df.values.tolist())
    except Exception as e:
        flash(f"Error reading student data: {e}")
        return redirect(url_for('dashboard'))

@app.route('/add_student', methods=['GET', 'POST'])
@admin_required
def add_student():
    if request.method == 'POST':
        enrollment = request.form.get('enrollment')
        name = request.form.get('name')
        user_id = request.form.get('user_id', '')
        if not enrollment or not name:
            flash("Enrollment number and name are required")
            return redirect(url_for('add_student'))
        if user_id and not User.query.get(user_id):
            flash("User ID does not exist")
            return redirect(url_for('add_student'))
        success, message = take_images(enrollment, name, user_id)
        if success:
            speak_flash(message)
            return redirect(url_for('admin_dashboard'))
        else:
            flash(message)
            return redirect(url_for('add_student'))
    users = User.query.filter_by(role='user').all()
    return render_template('add_student.html', users=users)

@app.route('/manage_subjects', methods=['GET', 'POST'])
@admin_required
def manage_subjects():
    if request.method == 'POST':
        subject_code = request.form.get('subject_code')
        subject_name = request.form.get('subject_name')
        description = request.form.get('description', '')
        if not subject_code or not subject_name:
            flash("Subject code and name are required")
            return redirect(url_for('manage_subjects'))
        if Subject.query.filter_by(subject_code=subject_code).first():
            flash("Subject code already exists")
            return redirect(url_for('manage_subjects'))
        new_subject = Subject(subject_code=subject_code, subject_name=subject_name, description=description,
                              created_by=session.get('user_id'))
        db.session.add(new_subject)
        db.session.commit()
        flash(f"Subject '{subject_name}' added successfully")
        return redirect(url_for('manage_subjects'))
    subjects = db.session.query(Subject.id, Subject.subject_code, Subject.subject_name, Subject.description,
                                User.username.label('created_by'), Subject.created_at)\
                         .outerjoin(User, Subject.created_by == User.id).order_by(Subject.created_at.desc()).all()
    return render_template('manage_subjects.html', subjects=subjects)

@app.route('/delete_subject/<int:subject_id>', methods=['POST'])
@admin_required
def delete_subject(subject_id):
    subject = Subject.query.get(subject_id)
    if not subject:
        flash("Subject not found")
        return redirect(url_for('manage_subjects'))
    db.session.delete(subject)
    db.session.commit()
    flash(f"Subject '{subject.subject_code}' deleted successfully")
    return redirect(url_for('manage_subjects'))

@app.route('/enroll_subject', methods=['GET', 'POST'])
@login_required
def enroll_subject():
    user_id = session.get('user_id')
    if request.method == 'POST':
        subject_id = request.form.get('subject_id')
        if not subject_id:
            flash("Subject selection is required")
            return redirect(url_for('enroll_subject'))
        if Enrollment.query.filter_by(user_id=user_id, subject_id=subject_id).first():
            flash("You are already enrolled in this subject")
            return redirect(url_for('enroll_subject'))
        new_enrollment = Enrollment(user_id=user_id, subject_id=subject_id)
        db.session.add(new_enrollment)
        db.session.commit()
        subject = Subject.query.get(subject_id)
        flash(f"Successfully enrolled in {subject.subject_name}")
        return redirect(url_for('user_dashboard'))
    available_subjects = Subject.query.filter(~Subject.id.in_(
        db.session.query(Enrollment.subject_id).filter_by(user_id=user_id)
    )).all()
    return render_template('enroll_subject.html', subjects=available_subjects)

@app.route('/resources', methods=['GET'])
@login_required
def resources():
    user_id = session.get('user_id')
    if is_admin():
        resources = db.session.query(Resource.id, Resource.title, Resource.description, Resource.file_path,
                                     Subject.subject_name, User.username.label('created_by'))\
                              .select_from(Resource)\
                              .join(Subject, Resource.subject_id == Subject.id)\
                              .join(User, Resource.created_by == User.id)\
                              .order_by(Resource.created_at.desc()).all()
        subjects = Subject.query.order_by(Subject.subject_name).all()
    else:
        resources = db.session.query(Resource.id, Resource.title, Resource.description, Resource.file_path,
                                     Subject.subject_name, User.username.label('created_by'))\
                              .select_from(Resource)\
                              .join(Subject, Resource.subject_id == Subject.id)\
                              .join(User, Resource.created_by == User.id)\
                              .join(Enrollment, Subject.id == Enrollment.subject_id)\
                              .filter(Enrollment.user_id == user_id)\
                              .order_by(Resource.created_at.desc()).all()
        subjects = db.session.query(Subject)\
                             .join(Enrollment, Subject.id == Enrollment.subject_id)\
                             .filter(Enrollment.user_id == user_id)\
                             .order_by(Subject.subject_name).all()
    return render_template('resources.html', resources=resources, subjects=subjects, is_admin=is_admin())

@app.route('/add_resource', methods=['GET', 'POST'])
@login_required
def add_resource():
    from werkzeug.utils import secure_filename
    if request.method == 'POST':
        title = request.form.get('title')
        description = request.form.get('description', '')
        subject_id = request.form.get('subject_id')
        if not title or not subject_id:
            flash("Title and subject are required")
            return redirect(url_for('add_resource'))
        file = request.files.get('resource_file')
        file_path = None
        if file and file.filename:
            if not os.path.exists(resources_path):
                os.makedirs(resources_path)
            filename = secure_filename(file.filename)
            timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
            unique_filename = f"{timestamp}_{filename}"
            file_path = os.path.join(resources_path, unique_filename)
            file.save(file_path)
        new_resource = Resource(title=title, description=description, file_path=file_path, subject_id=subject_id,
                               created_by=session.get('user_id'))
        db.session.add(new_resource)
        db.session.commit()
        flash("Resource added successfully")
        return redirect(url_for('resources'))
    if is_admin():
        subjects = Subject.query.order_by(Subject.subject_name).all()
    else:
        user_id = session.get('user_id')
        subjects = db.session.query(Subject).join(Enrollment).filter(Enrollment.user_id == user_id)\
                             .order_by(Subject.subject_name).all()
    return render_template('add_resource.html', subjects=subjects)

@app.route('/delete_resource/<int:resource_id>', methods=['POST'])
@login_required
def delete_resource(resource_id):
    if is_admin():
        resource = Resource.query.get(resource_id)
    else:
        resource = Resource.query.filter_by(id=resource_id, created_by=session.get('user_id')).first()
    if not resource:
        flash("Resource not found or you don't have permission to delete it")
        return redirect(url_for('resources'))
    if resource.file_path and os.path.exists(resource.file_path):
        os.remove(resource.file_path)
    db.session.delete(resource)
    db.session.commit()
    flash("Resource deleted successfully")
    return redirect(url_for('resources'))

@app.route('/view_resource/<int:resource_id>')
@login_required
def view_resource(resource_id):
    resource = db.session.query(Resource.id, Resource.title, Resource.description, Resource.file_path,
                                Subject.subject_name, User.username.label('created_by'), Resource.created_at)\
                         .join(Subject).join(User, Resource.created_by == User.id)\
                         .filter(Resource.id == resource_id).first()
    if not resource or not resource.file_path or not os.path.exists(resource.file_path):
        flash("Resource file not found")
        return redirect(url_for('resources'))
    file_ext = os.path.splitext(resource.file_path)[1].lower()
    return render_template('view_resource.html', resource=resource, file_extension=file_ext)

@app.route('/download_resource/<int:resource_id>')
@login_required
def download_resource(resource_id):
    resource = Resource.query.get(resource_id)
    if not resource or not resource.file_path or not os.path.exists(resource.file_path):
        flash("Resource file not found")
        return redirect(url_for('resources'))
    return send_file(resource.file_path, as_attachment=True)

@app.route('/manage_users')
@admin_required
def manage_users():
    users = User.query.order_by(User.created_at.desc()).all()
    return render_template('manage_users.html', users=users)

@app.route('/delete_user/<int:user_id>', methods=['POST'])
@admin_required
def delete_user(user_id):
    if user_id == session.get('user_id'):
        flash("You cannot delete your own account")
        return redirect(url_for('manage_users'))
    user = User.query.get(user_id)
    if not user:
        flash("User not found")
        return redirect(url_for('manage_users'))
    for resource in user.resources:
        if resource.file_path and os.path.exists(resource.file_path):
            os.remove(resource.file_path)
    db.session.delete(user)
    db.session.commit()
    flash("User deleted successfully")
    return redirect(url_for('manage_users'))

@app.route('/user_attendance')
@login_required
def user_attendance():
    user_id = session.get('user_id')
    df = pd.read_csv(studentdetail_path)
    user_row = df[df['UserId'] == str(user_id)]
    if user_row.empty:
        flash("Face recognition enrollment not found. Please register your face first.")
        return redirect(url_for('register_face'))
    enrollment_number = user_row['Enrollment'].values[0]
    student_name = user_row['Name'].values[0]
    subjects = db.session.query(Subject).join(Enrollment).filter(Enrollment.user_id == user_id).all()
    attendance_data = []
    for subject in subjects:
        subject_code = subject.subject_code
        subject_path = os.path.join(attendance_path, subject_code)
        if os.path.exists(subject_path):
            csv_files = glob.glob(os.path.join(subject_path, f"{subject_code}_*.csv"))
            if csv_files:
                attendance_records, attendance_dates = [], []
                for file in csv_files:
                    file_df = pd.read_csv(file)
                    student_record = file_df[file_df['Enrollment'] == enrollment_number]
                    if not student_record.empty:
                        date_columns = [col for col in student_record.columns if col not in ['Enrollment', 'Name', 'UserId']]
                        for date_col in date_columns:
                            attendance_records.append("Present" if student_record[date_col].values[0] == 1 else "Absent")
                            attendance_dates.append(date_col)
                total_classes = len(attendance_records)
                present_count = attendance_records.count("Present")
                attendance_percentage = f"{(present_count / total_classes) * 100:.2f}%" if total_classes > 0 else "N/A"
                attendance_data.append({
                    'subject_code': subject_code, 'subject_name': subject.subject_name,
                    'total_classes': total_classes, 'present_count': present_count,
                    'attendance_percentage': attendance_percentage, 'records': list(zip(attendance_dates, attendance_records))
                })
            else:
                attendance_data.append({
                    'subject_code': subject_code, 'subject_name': subject.subject_name,
                    'total_classes': 0, 'present_count': 0, 'attendance_percentage': "N/A", 'records': []
                })
        else:
            attendance_data.append({
                'subject_code': subject_code, 'subject_name': subject.subject_name,
                'total_classes': 0, 'present_count': 0, 'attendance_percentage': "N/A", 'records': []
            })
    return render_template('user_attendance.html', student_name=student_name, enrollment_number=enrollment_number,
                          attendance_data=attendance_data)

@app.route('/total_attendance', methods=['GET', 'POST'])
@admin_required
def total_attendance():
    if request.method == 'POST':
        subject = request.form.get('subject')
        if not subject:
            flash("Please select a subject")
            return redirect(url_for('total_attendance'))
        subject_path = os.path.join(attendance_path, subject)
        if not os.path.exists(subject_path):
            flash(f"No attendance records found for {subject}")
            return redirect(url_for('total_attendance'))
        students_df = pd.read_csv(studentdetail_path)
        csv_files = glob.glob(os.path.join(subject_path, f"{subject}_*.csv"))
        if not csv_files:
            flash(f"No attendance records found for {subject}")
            return redirect(url_for('total_attendance'))
        attendance_data = []
        for _, student_row in students_df.iterrows():
            enrollment = student_row['Enrollment']
            name = student_row['Name']
            total_classes = len(csv_files)
            present_count = 0
            for file in csv_files:
                df = pd.read_csv(file)
                student_record = df[df['Enrollment'] == enrollment]
                if not student_record.empty:
                    date_columns = [col for col in student_record.columns if col not in ['Enrollment', 'Name', 'UserId']]
                    for date_col in date_columns:
                        if student_record[date_col].values[0] == 1:
                            present_count += 1
            attendance_percentage = f"{(present_count / total_classes) * 100:.2f}%" if total_classes > 0 else "0.00%"
            attendance_data.append({
                'enrollment': enrollment, 'name': name, 'total_classes': total_classes,
                'present_count': present_count, 'attendance_percentage': attendance_percentage
            })
        subject_obj = Subject.query.filter_by(subject_code=subject).first()
        subject_name = subject_obj.subject_name if subject_obj else subject
        return render_template('attendance_report_total.html', subject_code=subject, subject_name=subject_name,
                              attendance_data=attendance_data)
    subjects = Subject.query.with_entities(Subject.subject_code, Subject.subject_name).all()
    return render_template('total_attendance.html', subjects=subjects)

# Initialize Database
init_db()

if __name__ == '__main__':
    app.run(debug=True)