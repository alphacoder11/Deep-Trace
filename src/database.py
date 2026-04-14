import sqlite3
import os
import json
from datetime import datetime
from PIL import Image
import base64
import io

# Database file
DB_PATH = "feedback.db"

def init_database():
    """Initialize the feedback database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create feedback table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT,
            prediction TEXT,
            confidence REAL,
            user_feedback TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            image_data BLOB,
            status TEXT DEFAULT 'pending',
            correct_label TEXT
        )
    ''')
    
    # Check if correct_label column exists, add it if not
    cursor.execute("PRAGMA table_info(feedback)")
    columns = [column[1] for column in cursor.fetchall()]
    
    if 'correct_label' not in columns:
        cursor.execute("ALTER TABLE feedback ADD COLUMN correct_label TEXT")
        print("Added correct_label column to existing database")
    
    conn.commit()
    conn.close()

def save_feedback(image_path, prediction, confidence, user_feedback, image_data=None):
    """Save user feedback to database and store image in data directory."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Save image to data directory
    saved_image_path = None
    image_blob = None
    
    if image_data:
        # Create directories for storing uploaded images
        os.makedirs('data/uploaded', exist_ok=True)
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
        filename = f"upload_{timestamp}.jpg"
        saved_image_path = f"data/uploaded/{filename}"
        
        # Save image to file
        image_data.save(saved_image_path)
        
        # Also save as blob for database
        img_byte_arr = io.BytesIO()
        image_data.save(img_byte_arr, format='JPEG')
        image_blob = img_byte_arr.getvalue()
    
    cursor.execute('''
        INSERT INTO feedback (image_path, prediction, confidence, user_feedback, image_data, status)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (saved_image_path or image_path, prediction, confidence, user_feedback, image_blob, 'pending'))
    
    conn.commit()
    conn.close()

def get_pending_feedback():
    """Get all pending feedback for admin review."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, image_path, prediction, confidence, user_feedback, timestamp, image_data, status
        FROM feedback 
        WHERE status = 'pending'
        ORDER BY timestamp DESC
    ''')
    
    results = cursor.fetchall()
    conn.close()
    return results

def update_feedback_status(feedback_id, status, correct_label=None):
    """Update feedback status and add correct label if confirmed."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    if correct_label:
        cursor.execute('''
            UPDATE feedback 
            SET status = ?, correct_label = ?
            WHERE id = ?
        ''', (status, correct_label, feedback_id))
    else:
        cursor.execute('''
            UPDATE feedback 
            SET status = ?
            WHERE id = ?
        ''', (status, feedback_id))
    
    conn.commit()
    conn.close()

def get_confirmed_images():
    """Get confirmed images for retraining."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT image_data, correct_label
        FROM feedback 
        WHERE status = 'confirmed' AND image_data IS NOT NULL
    ''')
    
    results = cursor.fetchall()
    conn.close()
    return results

def add_to_dataset(image_data, label):
    """Add confirmed image to both confirmed and main dataset folders."""
    # Create directories if they don't exist
    os.makedirs('data/confirmed/real', exist_ok=True)
    os.makedirs('data/confirmed/fake', exist_ok=True)
    os.makedirs('data/real', exist_ok=True)
    os.makedirs('data/fake', exist_ok=True)
    
    # Generate unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"confirmed_{timestamp}.jpg"
    
    # Save to confirmed folder
    if label.lower() == 'real':
        confirmed_path = f'data/confirmed/real/{filename}'
        main_path = f'data/real/{filename}'
    else:
        confirmed_path = f'data/confirmed/fake/{filename}'
        main_path = f'data/fake/{filename}'
    
    # Save image to both locations
    image_data.save(confirmed_path)
    image_data.save(main_path)
    
    print(f"Image saved to: {confirmed_path} and {main_path}")
    return confirmed_path, main_path

# Initialize database on import
init_database()
