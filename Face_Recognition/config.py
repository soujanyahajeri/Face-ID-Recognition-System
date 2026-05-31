# ════════════════════════════════════════════════════════════
#  HOW TO SET UP GMAIL ALERTS (takes 2 minutes)
# ════════════════════════════════════════════════════════════
#
#  Step 1: Go to https://myaccount.google.com/security
#  Step 2: Enable "2-Step Verification" if not already on
#  Step 3: Search "App Passwords" in the Google Account search bar
#  Step 4: Click App Passwords -> Select app: Mail, device: Windows
#  Step 5: Click Generate -> Copy the 16-character password shown
#  Step 6: Paste it below in MAIL_PASSWORD (no spaces)
#
# ════════════════════════════════════════════════════════════

MAIL_CONFIG = {
    'MAIL_SERVER':        'smtp.gmail.com',
    'MAIL_PORT':          587,
    'MAIL_USE_TLS':       True,
    'MAIL_USERNAME':      'soujanyahajeri@gmail.com',
    'MAIL_PASSWORD':      'kupzpwnjzsxpphqf',
    'MAIL_DEFAULT_SENDER':'soujanyahajeri@gmail.com'
}

SECRET_KEY = 'faceid_secret_2025'
