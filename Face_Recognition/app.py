from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_mail import Mail, Message
import numpy as np
import base64, json, cv2, os, pickle, sqlite3
from datetime import datetime
from config import MAIL_CONFIG, SECRET_KEY

app = Flask(__name__)
app.secret_key = SECRET_KEY
for key, val in MAIL_CONFIG.items():
    app.config[key] = val
mail = Mail(app)

DB_FILE    = 'face_login.db'
TRAINER    = 'face_trainer.yml'
LABEL_FILE = 'label_map.pkl'

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer   = cv2.face.LBPHFaceRecognizer_create()


# ════════════════════════════════════════════════════════════
#  DATABASE
# ════════════════════════════════════════════════════════════

def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT NOT NULL,
            email         TEXT NOT NULL UNIQUE,
            registered_at TEXT DEFAULT (datetime('now','localtime'))
        );
        CREATE TABLE IF NOT EXISTS face_encodings (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER NOT NULL,
            face_data TEXT    NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS login_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER,
            user_name TEXT,
            action    TEXT NOT NULL,
            timestamp TEXT DEFAULT (datetime('now','localtime')),
            status    TEXT DEFAULT 'success'
        );
        CREATE TABLE IF NOT EXISTS admins (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        );
        INSERT OR IGNORE INTO admins (username, password) VALUES ('admin', 'admin123');
    """)
    conn.commit()
    conn.close()
    print("Database ready (SQLite)")


# ════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════

def send_alert(to_email, name, action):
    """Send Gmail alert on login or logout."""
    try:
        now        = datetime.now().strftime('%d %B %Y  %I:%M:%S %p')
        action_txt = 'LOGGED IN' if action == 'login' else 'LOGGED OUT'
        color      = '#276749'   if action == 'login' else '#9b2c2c'
        bg_color   = '#f0fff4'   if action == 'login' else '#fff5f5'

        subject = f"[Face Login System] {action_txt} - {name} at {now}"

        html_body = (
            "<div style='font-family:Arial,sans-serif;max-width:520px;margin:auto;"
            "border:1px solid #e2e8f0;border-radius:12px;overflow:hidden'>"
            "<div style='background:#4c51bf;padding:24px;text-align:center'>"
            "<h2 style='color:#fff;margin:0;font-size:22px'>Face Login System</h2>"
            "<p style='color:#c7d2fe;margin:6px 0 0;font-size:14px'>Security Notification</p>"
            "</div>"
            "<div style='padding:28px'>"
            f"<p style='font-size:16px;color:#2d3748;margin-bottom:12px'>Hello <strong>{name}</strong>,</p>"
            f"<div style='background:{bg_color};border-radius:10px;padding:16px;border-left:5px solid {color};margin-bottom:16px'>"
            f"<p style='font-size:18px;font-weight:bold;color:{color};margin:0 0 10px'>{action_txt} Successfully</p>"
            "<table style='font-size:14px;color:#4a5568;width:100%'>"
            f"<tr><td style='padding:4px 8px 4px 0'><strong>Name</strong></td><td>{name}</td></tr>"
            f"<tr><td style='padding:4px 8px 4px 0'><strong>Action</strong></td><td>{action_txt}</td></tr>"
            f"<tr><td style='padding:4px 8px 4px 0'><strong>Email</strong></td><td>{to_email}</td></tr>"
            f"<tr><td style='padding:4px 8px 4px 0'><strong>Time</strong></td><td>{now}</td></tr>"
            "</table></div>"
            "<p style='color:#e53e3e;font-size:13px;margin:0'>"
            "If this was NOT you, please contact the admin immediately.</p>"
            "</div>"
            "<div style='background:#f7fafc;padding:14px;text-align:center;border-top:1px solid #e2e8f0'>"
            "<p style='color:#a0aec0;font-size:12px;margin:0'>Face ID Recognition System - BCA Final Year Project 2025-26</p>"
            "</div></div>"
        )

        plain = (
            f"Hello {name},\n\n"
            f"Your account was {action_txt}.\n"
            f"Time   : {now}\n"
            f"Action : {action_txt}\n\n"
            f"If this was NOT you, contact the admin.\n\n"
            f"Regards,\nFace ID Recognition System"
        )

        msg = Message(subject=subject, recipients=[to_email], html=html_body, body=plain)
        mail.send(msg)
        print(f"[EMAIL OK] {action_txt} alert sent to {to_email}")

    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        print("[EMAIL ERROR] Check config.py - MAIL_USERNAME and MAIL_PASSWORD")


@app.route('/test_email')
def test_email():
    """Visit http://127.0.0.1:5000/test_email to test Gmail."""
    try:
        msg = Message(
            subject    = "Test - Face Login System Email Working",
            recipients = [app.config['MAIL_USERNAME']],
            body       = "Your Gmail is set up correctly! Login/logout alerts will now be delivered."
        )
        mail.send(msg)
        return "<div style='font-family:Arial;padding:30px'><h2 style='color:green'>Email sent successfully!</h2><p>Check your inbox at " + app.config['MAIL_USERNAME'] + "</p></div>"
    except Exception as e:
        return f"<div style='font-family:Arial;padding:30px'><h2 style='color:red'>Email failed!</h2><p><strong>Error:</strong> {str(e)}</p><p>Steps to fix:<br>1. Check MAIL_USERNAME in config.py<br>2. Check MAIL_PASSWORD is correct App Password (no spaces)<br>3. Make sure 2-Step Verification is ON in Google Account</p></div>"


def decode_image(b64):
    if ',' in b64:
        b64 = b64.split(',')[1]
    arr = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def extract_face(img):
    gray  = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return cv2.resize(gray[y:y+h, x:x+w], (200, 200))


def load_labels():
    return pickle.load(open(LABEL_FILE, 'rb')) if os.path.exists(LABEL_FILE) else {}


def train():
    conn  = get_db()
    rows  = conn.execute("SELECT user_id, face_data FROM face_encodings").fetchall()
    users = {r['id']: dict(r) for r in conn.execute("SELECT id, name, email FROM users").fetchall()}
    conn.close()
    if not rows:
        return False
    faces, labels, lmap = [], [], {}
    for r in rows:
        faces.append(np.array(json.loads(r['face_data']), dtype=np.uint8).reshape(200, 200))
        labels.append(r['user_id'])
        if r['user_id'] in users:
            lmap[r['user_id']] = users[r['user_id']]
    recognizer.train(faces, np.array(labels))
    recognizer.save(TRAINER)
    pickle.dump(lmap, open(LABEL_FILE, 'wb'))
    return True


# ════════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


# ── Register ──────────────────────────────────────────────
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        return render_template('register.html')
    data  = request.json
    name  = data.get('name', '').strip()
    email = data.get('email', '').strip()
    img   = decode_image(data.get('image', ''))
    if not name or not email:
        return jsonify({'success': False, 'message': 'Name and email are required.'})
    if img is None:
        return jsonify({'success': False, 'message': 'Could not read image.'})
    face = extract_face(img)
    if face is None:
        return jsonify({'success': False, 'message': 'No face detected. Face camera directly with good lighting.'})
    face_data = json.dumps(face.flatten().tolist())
    conn = get_db()
    try:
        cur = conn.execute("INSERT INTO users (name, email) VALUES (?, ?)", (name, email))
        uid = cur.lastrowid
        conn.execute("INSERT INTO face_encodings (user_id, face_data) VALUES (?, ?)", (uid, face_data))
        conn.commit()
        train()
        return jsonify({'success': True, 'message': f'{name} registered successfully!'})
    except sqlite3.IntegrityError:
        return jsonify({'success': False, 'message': 'This email is already registered.'})
    except Exception as e:
        conn.rollback()
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})
    finally:
        conn.close()


# ── Face Login ────────────────────────────────────────────
@app.route('/login', methods=['POST'])
def login():
    # ── Block if already logged in ──────────────────────────
    if 'user_id' in session:
        return jsonify({
            'success': False,
            'already_logged_in': True,
            'message': f"⚠️ {session['user_name']} is already logged in! Please logout first before logging in again.",
            'name': session['user_name']
        })

    img = decode_image(request.json.get('image', ''))
    if img is None:
        return jsonify({'success': False, 'message': 'Could not read image.'})
    face = extract_face(img)
    if face is None:
        return jsonify({'success': False, 'message': 'No face detected. Ensure good lighting.'})
    if not os.path.exists(TRAINER):
        if not train():
            return jsonify({'success': False, 'message': 'No users registered yet. Please register first.'})
    try:
        recognizer.read(TRAINER)
        label, confidence = recognizer.predict(face)
        print(f"DEBUG — Label:{label}  Confidence:{confidence:.2f}")
        if confidence < 80:
            user = load_labels().get(label)
            if user:
                # ── Check if this user already has an active login ──
                conn = get_db()
                last = conn.execute(
                    "SELECT action FROM login_logs WHERE user_id=? ORDER BY timestamp DESC LIMIT 1",
                    (user['id'],)
                ).fetchone()
                # If last action was login (no logout after), block
                if last and last['action'] == 'login':
                    conn.close()
                    return jsonify({
                        'success': False,
                        'already_logged_in': True,
                        'message': f"⚠️ {user['name']} is already logged in! Please logout first.",
                        'name': user['name']
                    })
                conn.execute("INSERT INTO login_logs (user_id, user_name, action) VALUES (?, ?, 'login')",
                             (user['id'], user['name']))
                conn.commit(); conn.close()
                session.update({'user_id': user['id'], 'user_name': user['name'], 'user_email': user['email']})
                send_alert(user['email'], user['name'], 'login')
                return jsonify({'success': True, 'message': f"Welcome, {user['name']}!", 'name': user['name']})
        return jsonify({'success': False, 'message': f'Face not recognized. Try better lighting. (score:{confidence:.0f})'})
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})


# ── Logout ────────────────────────────────────────────────
@app.route('/logout', methods=['POST'])
def logout():
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '⚠️ No one is currently logged in.'})
    # ── Prevent duplicate logout ─────────────────────────────
    conn = get_db()
    last = conn.execute(
        "SELECT action FROM login_logs WHERE user_id=? ORDER BY timestamp DESC LIMIT 1",
        (session['user_id'],)
    ).fetchone()
    if last and last['action'] == 'logout':
        conn.close()
        name = session['user_name']
        session.clear()
        return jsonify({'success': True, 'message': f'Goodbye, {name}!'})
    conn.execute("INSERT INTO login_logs (user_id, user_name, action) VALUES (?, ?, 'logout')",
                 (session['user_id'], session['user_name']))
    conn.commit(); conn.close()
    send_alert(session['user_email'], session['user_name'], 'logout')
    name = session['user_name']
    session.clear()
    return jsonify({'success': True, 'message': f'Goodbye, {name}! Check your email for confirmation.'})


# ── User Dashboard ─────────────────────────────────────────
@app.route('/my_dashboard')
def my_dashboard():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    conn = get_db()
    logs = conn.execute(
        "SELECT action, timestamp, status FROM login_logs WHERE user_id=? ORDER BY timestamp DESC LIMIT 50",
        (session['user_id'],)
    ).fetchall()
    user_info = conn.execute(
        "SELECT name, email, registered_at FROM users WHERE id=?",
        (session['user_id'],)
    ).fetchone()
    conn.close()
    return render_template('user_dashboard.html',
                           logs=logs,
                           user=user_info,
                           user_name=session['user_name'],
                           user_email=session['user_email'])


# ── Admin Login ───────────────────────────────────────────
@app.route('/admin', methods=['GET', 'POST'])
def admin():
    if request.method == 'POST':
        conn = get_db()
        row  = conn.execute("SELECT * FROM admins WHERE username=? AND password=?",
                            (request.form.get('username'), request.form.get('password'))).fetchone()
        conn.close()
        if row:
            session['admin'] = True
            return redirect(url_for('dashboard'))
        return render_template('admin.html', error='Invalid credentials')
    return render_template('admin.html')


# ── Admin Dashboard ───────────────────────────────────────
@app.route('/dashboard')
def dashboard():
    if not session.get('admin'):
        return redirect(url_for('admin'))
    conn  = get_db()
    users = conn.execute("SELECT * FROM users ORDER BY registered_at DESC").fetchall()
    total = conn.execute("SELECT COUNT(*) FROM login_logs WHERE action='login'").fetchone()[0]
    conn.close()
    return render_template('logs.html', users=users, total_logins=total)


# ── All Logs (admin) ──────────────────────────────────────
@app.route('/logs')
def logs():
    if not session.get('admin'):
        return redirect(url_for('admin'))
    conn = get_db()
    rows = conn.execute("SELECT * FROM login_logs ORDER BY timestamp DESC LIMIT 100").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


# ── Delete User (admin) ───────────────────────────────────
@app.route('/reset_user/<int:uid>', methods=['DELETE'])
def reset_user(uid):
    if not session.get('admin'):
        return jsonify({'success': False, 'message': 'Unauthorized'})
    conn = get_db()
    conn.execute("DELETE FROM users WHERE id=?", (uid,))
    conn.commit(); conn.close()
    train()
    return jsonify({'success': True, 'message': 'User deleted.'})


# ════════════════════════════════════════════════════════════
if __name__ == '__main__':
    init_db()
    app.run(debug=True)
