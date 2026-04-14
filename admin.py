# Run with: streamlit run admin.py

import os
import sys
import streamlit as st
from PIL import Image
import io
import sqlite3
from datetime import datetime
import base64

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# Page config
st.set_page_config(
    page_title="Admin Panel - DeepTrace",
    page_icon="admin",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS styling
st.markdown("""
<style>
.main { background-color: #0e1117; }
.title-block {
    text-align: center;
    padding: 2rem 0 1rem;
}
.title-block h1 {
    font-size: 2.8rem;
    color: #ff6b6b;
    letter-spacing: 2px;
    margin-bottom: 0;
}
.title-block p {
    color: #8899aa;
    font-size: 1.05rem;
    margin-top: 0.3rem;
}
.card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
}
.section-header {
    color: #00d4ff;
    font-size: 1.1rem;
    font-weight: 600;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px;
    margin-bottom: 12px;
}
.badge-real {
    background: #0d3b1e;
    color: #2ecc71;
    border: 1px solid #2ecc71;
    border-radius: 8px;
    padding: 0.4rem 1rem;
    font-size: 1rem;
    font-weight: 700;
    text-align: center;
}
.badge-fake {
    background: #3b0d0d;
    color: #e74c3c;
    border: 1px solid #e74c3c;
    border-radius: 8px;
    padding: 0.4rem 1rem;
    font-size: 1rem;
    font-weight: 700;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
<div class="title-block">
    <h1>admin</h1>
    <p>DeepTrace Admin Panel - Review User Feedback</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", ["Pending Reviews", "Confirmed Images", "Statistics"])

# Retrain button in sidebar
st.sidebar.divider()
st.sidebar.markdown("**Model Management:**")

# Check if we have new confirmed images that haven't been used for training
confirmed_real = len([f for f in os.listdir('data/real') if f.startswith('confirmed_') and f.endswith('.jpg')]) if os.path.exists('data/real') else 0
confirmed_fake = len([f for f in os.listdir('data/fake') if f.startswith('confirmed_') and f.endswith('.jpg')]) if os.path.exists('data/fake') else 0

if confirmed_real > 0 or confirmed_fake > 0:
    st.sidebar.markdown(f"""
    <div style="background-color: #1a5f3f; padding: 10px; border-radius: 8px; margin-bottom: 10px;">
        <p style="color: white; margin: 0;">
        <strong>New Confirmed Images:</strong><br>
        Real: {confirmed_real} | Fake: {confirmed_fake}<br>
        <small>Ready for training!</small>
        </p>
    </div>
    """, unsafe_allow_html=True)

if st.sidebar.button("🚀 Train Model with Confirmed Images", type="primary", help="Train model with user-confirmed images"):
    with st.spinner("Training model with confirmed images... This may take several minutes."):
        try:
            import subprocess
            import sys
            
            # Run simple training with confirmed images
            result = subprocess.run([
                sys.executable, "simple_train.py"
            ], capture_output=True, text=True, cwd=".")
            
            if result.returncode == 0:
                st.sidebar.success("Model trained successfully!")
                st.info("✅ Model has been trained with confirmed images from user feedback!")
                
                # Generate new evaluation graphs
                with st.spinner("Generating evaluation graphs..."):
                    eval_result = subprocess.run([
                        sys.executable, "src/evaluate.py"
                    ], capture_output=True, text=True, cwd=".")
                    
                    if eval_result.returncode == 0:
                        st.success("📊 New evaluation graphs generated!")
                    else:
                        st.warning("Graph generation failed, but model training succeeded.")
                        
            else:
                st.sidebar.error("Training failed!")
                st.error(f"Error: {result.stderr}")
                
        except Exception as e:
            st.sidebar.error(f"Training error: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("**Advanced Options:**")

if st.sidebar.button("🔄 Full Retrain (All Data)", help="Retrain with all available data"):
    with st.spinner("Full retraining... This may take several minutes."):
        try:
            import subprocess
            import sys
            
            # Run full retraining script
            result = subprocess.run([
                sys.executable, "src/retrain.py"
            ], capture_output=True, text=True, cwd=".")
            
            if result.returncode == 0:
                st.sidebar.success("Full retraining completed!")
                st.info("Model has been retrained with all available data.")
            else:
                st.sidebar.error("Full retraining failed!")
                st.error(f"Error: {result.stderr}")
                
        except Exception as e:
            st.sidebar.error(f"Retraining error: {e}")

def get_pending_feedback():
    """Get all pending feedback from database."""
    try:
        from database import get_pending_feedback
        return get_pending_feedback()
    except Exception as e:
        st.error(f"Database error: {e}")
        return []

def update_feedback_status(feedback_id, status, correct_label=None):
    """Update feedback status in database."""
    try:
        from database import update_feedback_status, add_to_dataset
        update_feedback_status(feedback_id, status, correct_label)
        
        # If confirmed, add to dataset
        if status == "confirmed" and correct_label:
            # Get image data
            conn = sqlite3.connect("feedback.db")
            cursor = conn.cursor()
            cursor.execute("SELECT image_data FROM feedback WHERE id = ?", (feedback_id,))
            result = cursor.fetchone()
            conn.close()
            
            if result and result[0]:
                # Convert blob back to image
                image_data = Image.open(io.BytesIO(result[0]))
                confirmed_path, main_path = add_to_dataset(image_data, correct_label)
                st.success(f"Image saved to confirmed folder: {confirmed_path}")
                st.success(f"Image added to main dataset: {main_path}")
        
        return True
    except Exception as e:
        st.error(f"Error updating feedback: {e}")
        return False

def get_statistics():
    """Get statistics about feedback."""
    try:
        conn = sqlite3.connect("feedback.db")
        cursor = conn.cursor()
        
        # Total feedback
        cursor.execute("SELECT COUNT(*) FROM feedback")
        total = cursor.fetchone()[0]
        
        # Pending
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE status = 'pending'")
        pending = cursor.fetchone()[0]
        
        # Confirmed
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE status = 'confirmed'")
        confirmed = cursor.fetchone()[0]
        
        # Rejected
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE status = 'rejected'")
        rejected = cursor.fetchone()[0]
        
        # Correct vs Wrong predictions
        cursor.execute("SELECT user_feedback, COUNT(*) FROM feedback GROUP BY user_feedback")
        feedback_counts = dict(cursor.fetchall())
        
        conn.close()
        
        return {
            'total': total,
            'pending': pending,
            'confirmed': confirmed,
            'rejected': rejected,
            'correct': feedback_counts.get('correct', 0),
            'wrong': feedback_counts.get('wrong', 0)
        }
    except Exception as e:
        st.error(f"Error getting statistics: {e}")
        return {}

if page == "Pending Reviews":
    st.markdown('<div class="section-header">Pending Reviews</div>', unsafe_allow_html=True)
    
    pending_feedback = get_pending_feedback()
    
    if not pending_feedback:
        st.info("No pending reviews.")
    else:
        st.write(f"Found {len(pending_feedback)} items pending review:")
        
        for i, feedback in enumerate(pending_feedback):
            with st.container():
                st.markdown(f'<div class="card">', unsafe_allow_html=True)
                
                # Display image and info side by side
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    if feedback[6]:  # image_data
                        try:
                            image = Image.open(io.BytesIO(feedback[6]))
                            st.image(image, caption="Uploaded Image", width=300)
                        except Exception as e:
                            st.error(f"Could not display image: {e}")
                
                with col2:
                    st.markdown(f"**Feedback ID:** {feedback[0]}")
                    st.markdown(f"**Timestamp:** {feedback[5]}")
                    st.markdown(f"**Model Prediction:** {feedback[2]}")
                    st.markdown(f"**Confidence:** {feedback[3]:.1f}%")
                    st.markdown(f"**User Feedback:** {feedback[4].upper()}")
                    
                    # Admin decision buttons
                    st.markdown("**Admin Decision:**")
                    
                    col_a, col_b, col_c = st.columns(3)
                    
                    with col_a:
                        if st.button("Confirm Real", key=f"confirm_real_{feedback[0]}"):
                            if update_feedback_status(feedback[0], "confirmed", "REAL"):
                                st.success("Marked as REAL and added to dataset!")
                                st.rerun()
                    
                    with col_b:
                        if st.button("Confirm Fake", key=f"confirm_fake_{feedback[0]}"):
                            if update_feedback_status(feedback[0], "confirmed", "FAKE"):
                                st.success("Marked as FAKE and added to dataset!")
                                st.rerun()
                    
                    with col_c:
                        if st.button("Reject", key=f"reject_{feedback[0]}"):
                            if update_feedback_status(feedback[0], "rejected"):
                                st.info("Feedback rejected.")
                                st.rerun()
                
                st.markdown('</div>', unsafe_allow_html=True)
                st.divider()

elif page == "Confirmed Images":
    st.markdown('<div class="section-header">Confirmed Images</div>', unsafe_allow_html=True)
    
    try:
        conn = sqlite3.connect("feedback.db")
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, prediction, correct_label, timestamp, image_data
            FROM feedback 
            WHERE status = 'confirmed'
            ORDER BY timestamp DESC
        ''')
        confirmed = cursor.fetchall()
        conn.close()
        
        if not confirmed:
            st.info("No confirmed images yet.")
        else:
            st.write(f"Found {len(confirmed)} confirmed images:")
            
            for i, item in enumerate(confirmed[:10]):  # Show last 10
                with st.container():
                    st.markdown(f'<div class="card">', unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        if item[4]:  # image_data
                            try:
                                image = Image.open(io.BytesIO(item[4]))
                                st.image(image, caption=f"ID: {item[0]}", width=200)
                            except:
                                pass
                    
                    with col2:
                        st.markdown(f"**ID:** {item[0]}")
                        st.markdown(f"**Model Prediction:** {item[1]}")
                        st.markdown(f"**Correct Label:** {item[2]}")
                        st.markdown(f"**Timestamp:** {item[3]}")
                        
                        if item[1] == item[2]:
                            st.markdown('<span class="badge-real">Model was correct</span>', unsafe_allow_html=True)
                        else:
                            st.markdown('<span class="badge-fake">Model was wrong</span>', unsafe_allow_html=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.divider()
    
    except Exception as e:
        st.error(f"Error loading confirmed images: {e}")

elif page == "Statistics":
    st.markdown('<div class="section-header">Feedback Statistics</div>', unsafe_allow_html=True)
    
    stats = get_statistics()
    
    if stats:
        # Summary cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Feedback", stats['total'])
        
        with col2:
            st.metric("Pending Review", stats['pending'])
        
        with col3:
            st.metric("Confirmed", stats['confirmed'])
        
        with col4:
            st.metric("Rejected", stats['rejected'])
        
        st.divider()
        
        # Feedback breakdown
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**User Feedback Breakdown:**")
            st.write(f"Correct predictions: {stats['correct']}")
            st.write(f"Wrong predictions: {stats['wrong']}")
            
            if stats['correct'] + stats['wrong'] > 0:
                accuracy = (stats['correct'] / (stats['correct'] + stats['wrong'])) * 100
                st.markdown(f"**Model Accuracy (based on feedback):** {accuracy:.1f}%")
        
        with col2:
            st.markdown("**Dataset Status:**")
            try:
                # Confirmed datasets
                confirmed_real = len([f for f in os.listdir('data/confirmed/real') if f.endswith('.jpg')]) if os.path.exists('data/confirmed/real') else 0
                confirmed_fake = len([f for f in os.listdir('data/confirmed/fake') if f.endswith('.jpg')]) if os.path.exists('data/confirmed/fake') else 0
                
                # Main datasets
                main_real = len([f for f in os.listdir('data/real') if f.endswith('.jpg')]) if os.path.exists('data/real') else 0
                main_fake = len([f for f in os.listdir('data/fake') if f.endswith('.jpg')]) if os.path.exists('data/fake') else 0
                
                # Uploaded images
                uploaded_count = len([f for f in os.listdir('data/uploaded') if f.endswith('.jpg')]) if os.path.exists('data/uploaded') else 0
                
                st.write(f"**Main Dataset:**")
                st.write(f"Real images: {main_real}")
                st.write(f"Fake images: {main_fake}")
                st.write(f"Total main dataset: {main_real + main_fake}")
                st.divider()
                st.write(f"**Confirmed Images:**")
                st.write(f"Real confirmed: {confirmed_real}")
                st.write(f"Fake confirmed: {confirmed_fake}")
                st.write(f"Total confirmed: {confirmed_real + confirmed_fake}")
                st.divider()
                st.write(f"**Other:**")
                st.write(f"Uploaded (unlabeled): {uploaded_count}")
                st.write(f"Total available images: {main_real + main_fake + uploaded_count}")
            except Exception as e:
                st.error(f"Error checking dataset: {e}")

# Footer
st.divider()
st.markdown("""
<div style="text-align:center; color:#445566; font-size:0.82rem; padding: 1rem 0;">
    DeepTrace Admin Panel &nbsp;|&nbsp; Review and improve model accuracy
</div>
""", unsafe_allow_html=True)
