import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import time
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="PoultryGuard AI",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Dark Theme CSS
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stApp {
        background: linear-gradient(135deg, #0c0c0c 0%, #1a1a2e 50%, #16213e 100%);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid #2d3746;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background: linear-gradient(45deg, #FF4B4B, #FF6B6B);
        color: white;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(255, 75, 75, 0.4);
    }
    h1, h2, h3 {
        color: #FFFFFF;
        font-weight: 700;
    }
    .stRadio > div {
        background-color: #1a1a2e;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #2d3746;
    }
    .stFileUploader > div {
        background-color: #1a1a2e;
        border: 2px dashed #2d3746;
        border-radius: 10px;
        padding: 20px;
    }
    .success-box {
        padding: 25px;
        background: linear-gradient(135deg, #1a3c1a 0%, #2d5a2d 100%);
        color: #90EE90;
        border-radius: 15px;
        border-left: 5px solid #28a745;
        box-shadow: 0 4px 15px rgba(40, 167, 69, 0.2);
    }
    .danger-box {
        padding: 25px;
        background: linear-gradient(135deg, #3c1a1a 0%, #5a2d2d 100%);
        color: #FFB4B4;
        border-radius: 15px;
        border-left: 5px solid #dc3545;
        box-shadow: 0 4px 15px rgba(220, 53, 69, 0.2);
    }
    .warning-box {
        padding: 25px;
        background: linear-gradient(135deg, #3c3c1a 0%, #5a5a2d 100%);
        color: #FFEAA7;
        border-radius: 15px;
        border-left: 5px solid #ffc107;
        box-shadow: 0 4px 15px rgba(255, 193, 7, 0.2);
    }
    .info-box {
        padding: 25px;
        background: linear-gradient(135deg, #1a2a3c 0%, #2d415a 100%);
        color: #A7D8FF;
        border-radius: 15px;
        border-left: 5px solid #17a2b8;
        box-shadow: 0 4px 15px rgba(23, 162, 184, 0.2);
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #2d3746;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .sidebar-title {
        text-align: center;
        margin-bottom: 30px;
    }
    .sidebar-title img {
        border-radius: 50%;
        border: 3px solid #FF4B4B;
        padding: 5px;
        background: white;
    }
    .progress-bar {
        border-radius: 10px;
        overflow: hidden;
    }
    .upload-label {
        color: #FF6B6B;
        font-weight: 600;
        font-size: 1.1em;
    }
    .recommendation-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #2d3746;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. MODEL LOADING (CACHED)
# ==========================================
@st.cache_resource
def load_model():
    model_path = 'phase2_best_model.keras'
    if not os.path.exists(model_path):
        return None
    model = tf.keras.models.load_model(model_path)
    return model

# Load Model
model = load_model()

# Class Names (Alphabetical Order - Same as Training)
CLASS_NAMES = ['Coccidiosis', 'Healthy', 'Negative', 'Salmonella']

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def smart_crop(image, crop_percent=0.15):
    """Crops the center of the image to remove background noise (Google Images Fix)"""
    width, height = image.size
    left = width * crop_percent
    top = height * crop_percent
    right = width * (1 - crop_percent)
    bottom = height * (1 - crop_percent)
    return image.crop((left, top, right, bottom))

def preprocess_image(image, use_crop):
    """Prepares image for VGG16"""
    if use_crop:
        image = smart_crop(image)
    
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    img_array = np.array(image)
    img_array = img_array.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, image

# ==========================================
# 4. APP LAYOUT
# ==========================================

# Sidebar
with st.sidebar:
    st.markdown('<div class="sidebar-title">', unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/6643/6643668.png", width=80)
    st.title("PoultryGuard AI")
    st.markdown("**VGG16 Powered Diagnostics**")
    st.markdown('</div>', unsafe_allow_html=True)
    
    app_mode = st.radio("Navigation", ["Dashboard", "Disease Detection", "Model Performance", "About"])
    
    st.write("---")
    st.write("### ⚙️ Settings")
    use_smart_crop = st.checkbox("Enable Smart Crop", value=True, help="Removes background noise. Best for internet images.")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.70, 0.05)

# --------------------------------------------------------
# PAGE: DASHBOARD
# --------------------------------------------------------
if app_mode == "Dashboard":
    st.title("🐔 Poultry Farm Health Dashboard")
    st.markdown("### AI-Powered Chicken Disease Detection System")
    
    # Hero Section
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(label="Model Architecture", value="VGG16", delta="Fine-Tuned")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(label="Validation Accuracy", value="98.48%", delta="High Performance")
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(label="Supported Classes", value="4 Categories")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.write("---")
    
    # How to Use Section
    st.subheader("🚀 How to Use This App")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 20px; border-radius: 15px; border: 1px solid #2d3746;'>
        <h4>📋 Step-by-Step Guide</h4>
        <ol>
        <li>Go to <b>Disease Detection</b> tab</li>
        <li>Upload a clear image of chicken fecal matter</li>
        <li>The AI will analyze texture and color patterns</li>
        <li>Get instant results with veterinary recommendations</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 20px; border-radius: 15px; border: 1px solid #2d3746;'>
        <h4>🔬 Supported Conditions</h4>
        <ul>
        <li>✅ <b>Healthy</b> - Normal fecal matter</li>
        <li>🚨 <b>Coccidiosis</b> - Intestinal parasite infection</li>
        <li>🚨 <b>Salmonella</b> - Bacterial infection</li>
        <li>⚠️ <b>Negative</b> - Invalid/background images</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# --------------------------------------------------------
# PAGE: DISEASE DETECTION (MAIN)
# --------------------------------------------------------
elif app_mode == "Disease Detection":
    st.title("🔍 Disease Diagnosis")
    st.markdown("Upload an image to detect **Coccidiosis** or **Salmonella** in chicken fecal matter.")

    if model is None:
        st.error("""
        <div style='padding: 20px; border-radius: 10px; background: #3c1a1a; border-left: 5px solid #dc3545;'>
        ❌ Model file ('phase2_best_model.keras') not found! Please place it in the same folder as this app.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<p class="upload-label">Upload Chicken Fecal Image</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"], label_visibility="collapsed")

        if uploaded_file is not None:
            # Display Layout
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("📸 Uploaded Image")
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True, caption="Original Image")
            
            with col2:
                st.subheader("🧪 Analysis Result")
                
                # Progress Bar with better styling
                st.markdown("<p style='text-align: center; margin-bottom: 10px;'>Analyzing Image...</p>", unsafe_allow_html=True)
                my_bar = st.progress(0)
                for percent_complete in range(100):
                    time.sleep(0.01)
                    my_bar.progress(percent_complete + 1)
                
                # Prediction
                processed_img, final_display_img = preprocess_image(image, use_smart_crop)
                predictions = model.predict(processed_img)
                score = np.max(predictions)
                label = CLASS_NAMES[np.argmax(predictions)]
                
                # --- LOGIC BLOCK ---
                if label == 'Negative':
                    st.markdown(f"""
                    <div class="warning-box">
                        <h3>❌ Invalid Sample</h3>
                        <p>This image does not appear to be chicken fecal matter.</p>
                        <p><strong>Detected:</strong> Negative / Background</p>
                        <p><strong>Confidence:</strong> {score*100:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                elif score < confidence_threshold:
                    st.markdown(f"""
                    <div class="warning-box">
                        <h3>⚠️ Low Confidence Detection</h3>
                        <p>The model is unsure about this image. This might be blurry or contain unknown content.</p>
                        <p><strong>Closest Match:</strong> {label}</p>
                        <p><strong>Confidence:</strong> {score*100:.2f}% (Threshold: {confidence_threshold*100:.0f}%)</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                elif label == 'Healthy':
                    st.markdown(f"""
                    <div class="success-box">
                        <h3>✅ Healthy Chicken Detected</h3>
                        <p>No disease markers detected in the fecal matter.</p>
                        <p><strong>Confidence:</strong> {score*100:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.balloons()
                
                else: # Disease Detected (Cocci or Salmo)
                    st.markdown(f"""
                    <div class="danger-box">
                        <h3>🚨 Disease Detected: {label}</h3>
                        <p>High probability of infection. Immediate action recommended.</p>
                        <p><strong>Confidence:</strong> {score*100:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Recommendations
                st.markdown('<div class="recommendation-card">', unsafe_allow_html=True)
                st.subheader("💡 Veterinary Recommendation")
                
                if label == 'Coccidiosis' and score > confidence_threshold:
                    st.warning("""
                    **Prescription:** 
                    - Administer Amprolium or Toltrazuril
                    - Isolate infected birds immediately
                    - Keep litter dry and clean
                    - Monitor water consumption
                    """)
                elif label == 'Salmonella' and score > confidence_threshold:
                    st.warning("""
                    **Prescription:**
                    - Antibiotic treatment required (e.g., Enrofloxacin)
                    - Improve sanitation and water quality
                    - Implement biosecurity measures
                    - Consult veterinarian for dosage
                    """)
                elif label == 'Healthy' and score > confidence_threshold:
                    st.success("""
                    **Maintenance Protocol:**
                    - Maintain good hygiene practices
                    - Continue regular monitoring
                    - Ensure proper nutrition
                    - Regular health checks
                    """)
                else:
                    st.info("""
                    **Action Required:**
                    - Please upload a clearer image for accurate diagnosis
                    - Ensure good lighting and focus
                    - Capture only fecal matter without background clutter
                    """)
                st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------
# PAGE: MODEL PERFORMANCE
# --------------------------------------------------------
elif app_mode == "Model Performance":
    st.title("📊 Model Performance Analytics")
    st.markdown("Comprehensive analysis of VGG16 model training and performance metrics.")
    
    tab1, tab2, tab3 = st.tabs(["📈 Training Graphs", "🎯 Confusion Matrix", "📋 Class Accuracy"])
    
    with tab1:
        st.subheader("Model Training Progress")
        st.markdown("Accuracy and loss curves from Phase 1 & 2 training sessions")
        if os.path.exists("TRAINING_VISUALIZATIONS.png"):
            st.image("TRAINING_VISUALIZATIONS.png", caption="Training Performance Metrics", use_container_width=True)
        else:
            st.warning("Training visualization image not found in the current directory.")

    with tab2:
        st.subheader("Confusion Matrix Analysis")
        st.markdown("Visual representation of model predictions vs actual labels")
        if os.path.exists("CONFUSION_MATRIXS.png"):
            st.image("CONFUSION_MATRIXS.png", caption="Model Prediction Confusion Matrix", use_container_width=True)
        else:
            st.warning("Confusion matrix image not found in the current directory.")
            
    with tab3:
        st.subheader("Per-Class Accuracy Metrics")
        st.markdown("Detailed accuracy breakdown for each disease category")
        if os.path.exists("PRE_CLASS_ACCURACY.png"):
            st.image("PRE_CLASS_ACCURACY.png", caption="Accuracy per Disease Type", use_container_width=True)
        else:
            st.warning("Class accuracy visualization image not found in the current directory.")

# --------------------------------------------------------
# PAGE: ABOUT
# --------------------------------------------------------
elif app_mode == "About":
    st.title("ℹ️ About PoultryGuard AI")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 25px; border-radius: 15px; border: 1px solid #2d3746;'>
        ### Intelligent Chicken Disease Classification System
        
        This advanced diagnostic platform uses **Deep Learning (VGG16)** to classify chicken diseases from fecal images with high accuracy.
        
        #### 🚀 Key Features:
        - **4-Class Detection:** Healthy, Coccidiosis, Salmonella, Negative (Background)
        - **Two-Phase Training:** Transfer Learning followed by Fine-Tuning
        - **Smart Crop Technology:** Automatically focuses on the subject
        - **Professional Diagnostics:** Veterinary-grade recommendations
        
        #### 📊 Dataset & Performance:
        - **Total Images:** ~8,500 annotated samples
        - **Validation Accuracy:** 98.48%
        - **Model Architecture:** Custom fine-tuned VGG16
        - **Processing Time:** Real-time analysis
        
        #### 🎯 Use Cases:
        - Poultry farm health monitoring
        - Early disease detection
        - Veterinary assistance
        - Research and education
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 25px; border-radius: 15px; border: 1px solid #2d3746; height: 100%;'>
        <h4>🔧 Technical Specifications</h4>
        
        **Framework:** TensorFlow/Keras  
        **Base Model:** VGG16  
        **Input Size:** 224×224×3  
        **Output Classes:** 4  
        **Preprocessing:** Smart cropping, normalization  
        
        <h4>📞 Support</h4>
        
        For technical support or questions, please contact the development team.
        
        <div style='text-align: center; margin-top: 30px;'>
        <small>v2.1.0 | Professional Edition</small>
        </div>
        </div>
        """, unsafe_allow_html=True)