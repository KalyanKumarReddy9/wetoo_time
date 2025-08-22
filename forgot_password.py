from flask import Blueprint, render_template, request, redirect, url_for, session, flash, jsonify
from flask_mail import Message
import random, string
from datetime import datetime, timedelta
import mysql.connector
import os
import bcrypt
from flask import current_app

from extensions import mail   
from werkzeug.security import generate_password_hash, check_password_hash

MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "Ch@1t@ny@1234")

def get_student_db_connection():
    return mysql.connector.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database="student_registration_db"
    )

def get_senior_db_connection():
    return mysql.connector.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database="senior_registration_db"
    )

# Hashing functions
def senior_hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def student_hash_password(plain: str) -> str:
    return generate_password_hash(plain, method='pbkdf2:sha256', salt_length=16)

forgot_bp = Blueprint('forgot_bp', __name__)

def generate_otp(length=6):
    return ''.join(random.choices(string.digits, k=length))

@forgot_bp.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'GET':
        return render_template('forgot.html')
    
    email = request.form.get('email')
    user_type = request.form.get('user_type', 'student')
    try:
        if user_type == 'senior':
            conn = get_senior_db_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM seniors WHERE email=%s", (email,))
            user = cursor.fetchone()
        else:
            conn = get_student_db_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM students WHERE email=%s", (email,))
            user = cursor.fetchone()
            
        if not user:
            flash('Email not found in our records', 'error')
            return redirect(url_for('forgot_bp.forgot_password'))
        
        # Generate OTP
        otp = generate_otp()
        session['otp'] = otp
        session['otp_expiry'] = (datetime.now() + timedelta(minutes=10)).isoformat()
        session['email'] = email
        session['user_type'] = user_type
        
        # Send OTP via email
        try:
            msg = Message(
                "Password Reset OTP - WE TOO #TIMEBANK",
                sender=current_app.config['MAIL_USERNAME'],   
                recipients=[email],
                body=f"Your OTP for password reset is: {otp}\n\nThis OTP is valid for 10 minutes."
            )
    
            mail.send(msg)
            flash('OTP has been sent to your email', 'success')
            return jsonify({"success": True, "redirect": url_for('forgot_bp.verify_otp')})
        except Exception as e:
            import traceback
            print(f"Error sending email: {e}")
            traceback.print_exc()
            flash('Failed to send OTP. Please try again.', 'error')
            return jsonify({"success": False, "message": "Failed to send OTP. Please try again."}),500
      
    except Exception as e:
        print(f"Database error: {e}")
        flash('An error occurred. Please try again.', 'error')
        return jsonify({"success": False, "message": "Database error occurred. Please try again."}), 500
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()
    
@forgot_bp.route('/verify_otp', methods=['POST'])
def verify_otp():
    if 'email' not in session or 'otp' not in session:
        return jsonify({'success': False, 'error': 'Session expired. Please start again.'})
    
    if datetime.now() > datetime.fromisoformat(session['otp_expiry']):
        return jsonify({'success': False, 'error': 'OTP has expired. Please request a new one.'})
    
    user_otp = request.form.get('otp')
    
    if user_otp == session.get('otp'):
        session['otp_verified'] = True
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'error': 'Invalid OTP. Try again.'})

@forgot_bp.route('/reset_password', methods=['POST'])
def reset_password():
    if 'email' not in session or 'otp_verified' not in session:
        return jsonify({'success': False, 'error': 'Session expired. Please start again.'})

    new_password = request.form.get('newPassword')
    confirm_password = request.form.get('confirmPassword')
    
    if not new_password or not confirm_password:
        return jsonify({'success': False, 'error': 'Please fill both password fields'})
    
    if new_password != confirm_password:
        return jsonify({'success': False, 'error': 'Passwords do not match'})
    
    if len(new_password) < 8:
        return jsonify({'success': False, 'error': 'Password must be at least 8 characters'})
    
    email = session['email']
    user_type = session['user_type']
    
    try:
        if user_type == 'senior':
            hashed_password = senior_hash_password(new_password)
            conn = get_senior_db_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE seniors SET password=%s WHERE email=%s", (hashed_password, email))
            conn.commit()
            redirect_url = url_for('o_login')
        else:
            hashed_password = student_hash_password(new_password)
            conn = get_student_db_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE students SET hashed_password=%s WHERE email=%s", (hashed_password, email))
            conn.commit()
            redirect_url = url_for('s_login')
        
        session.clear()
        return jsonify({'success': True, 'redirect': redirect_url})
    except Exception as e:
        print(f"Password reset error: {e}")
        return jsonify({'success': False, 'error': 'Failed to update password. Please try again.'})
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()
@forgot_bp.route('/resend_otp', methods=['POST'])
def resend_otp():
    if 'email' not in session:
        return jsonify({'success': False, 'error': 'Session expired. Please start again.'})
    
    # Generate new OTP
    otp = str(random.randint(100000, 999999))
    session['otp'] = otp
    session['otp_expiry'] = (datetime.now() + timedelta(minutes=10)).isoformat()    
    return jsonify({'success': True, 'message': 'New OTP sent to your email.'})