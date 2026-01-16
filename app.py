import streamlit as st
import pickle
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Wine Cultivar Origin Prediction",
    page_icon="🍷",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for Premium Wine Theme
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Lato:wght@400;500&family=Montserrat:wght@600;700&display=swap');
    
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #F4F1E8 0%, #E8E5DC 100%);
    }
    
    /* Header Styling */
    h1 {
        font-family: 'Playfair Display', serif !important;
        color: #6B2737 !important;
        text-align: center;
        font-size: 48px !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 10px !important;
    }
    
    .subtitle {
        font-family: 'Lato', sans-serif;
        color: #4A5D23;
        text-align: center;
        font-size: 18px;
        font-style: italic;
        margin-bottom: 40px;
    }
    
    /* Input Fields */
    .stNumberInput > div > div > input {
        border: 2px solid #E8E5DC;
        border-radius: 8px;
        font-family: 'Lato', sans-serif;
        font-size: 16px;
        padding: 12px;
        background: #FEFEFE;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #D4AF37 !important;
        box-shadow: 0 0 0 3px rgba(212, 175, 55, 0.1) !important;
    }
    
    /* Labels */
    .stNumberInput > label {
        font-family: 'Lato', sans-serif !important;
        font-weight: 500 !important;
        color: #2C2C2C !important;
        font-size: 14px !important;
    }
    
    /* Button */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #6B2737 0%, #8B3547 100%);
        color: #FEFEFE;
        border: none;
        border-radius: 10px;
        font-family: 'Montserrat', sans-serif;
        font-size: 18px;
        font-weight: 700;
        padding: 16px;
        box-shadow: 0 4px 12px rgba(107, 39, 55, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #8B3547 0%, #6B2737 100%);
        box-shadow: 0 6px 20px rgba(107, 39, 55, 0.4);
        transform: translateY(-2px);
    }
    
    /* Success Box */
    .stSuccess {
        background: linear-gradient(135deg, #4A5D23 0%, #5A6D33 100%);
        color: #F4F1E8;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        border: none;
    }
    
    /* Info Box */
    .stInfo {
        background: #FEFEFE;
        border-left: 4px solid #D4AF37;
        border-radius: 8px;
        padding: 15px;
        font-family: 'Lato', sans-serif;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Card-like container */
    .block-container {
        padding-top: 3rem;
        padding-bottom: 3rem;
    }
    </style>
""", unsafe_allow_html=True)

# Load Model and Scaler
@st.cache_resource
def load_model():
    """Load the pre-trained model, scaler, and target names"""
    try:
        with open('model.h5', 'rb') as f:
            saved_data = pickle.load(f)
            model = saved_data['model']
            scaler = saved_data['scaler']
            target_names = saved_data['target_names']
        return model, scaler, target_names
    except FileNotFoundError:
        st.error("❌ Error: model.h5 not found. Please ensure the file is in the same directory.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

model, scaler, target_names = load_model()

# Header Section
st.markdown("<div style='text-align: center; font-size: 60px; margin-bottom: 15px;'>🍇</div>", unsafe_allow_html=True)
st.title("Wine Cultivar Origin Prediction")
st.markdown("<p class='subtitle'>\"Discover the story behind every bottle\"</p>", unsafe_allow_html=True)

# Divider
st.markdown("---")

# Information Box
with st.expander("ℹ️ About This System"):
    st.info("""
    This system uses a **K-Nearest Neighbors (KNN)** machine learning model to predict 
    the cultivar class of wine based on its chemical properties.
    
    **How it works:**
    1. Enter 6 key chemical features of your wine sample
    2. The model analyzes these features against trained data
    3. Predicts which class/cultivar the wine belongs to
    
    **Dataset:** UCI Wine Recognition Dataset (13 chemical features)
    """)

st.markdown("<br>", unsafe_allow_html=True)

# Input Form Section
st.markdown("### 🧪 Enter Wine Chemical Properties")

# Create two columns for input fields
col1, col2 = st.columns(2)

with col1:
    alcohol = st.number_input(
        "Alcohol Content (%)",
        min_value=10.0,
        max_value=16.0,
        value=13.2,
        step=0.1,
        help="Typical range: 11.0 - 14.8"
    )
    
    ash = st.number_input(
        "Ash Content (g/L)",
        min_value=1.0,
        max_value=4.0,
        value=2.3,
        step=0.01,
        help="Typical range: 1.4 - 3.2"
    )
    
    total_phenols = st.number_input(
        "Total Phenols",
        min_value=0.5,
        max_value=5.0,
        value=2.8,
        step=0.01,
        help="Typical range: 0.98 - 3.88"
    )

with col2:
    malic_acid = st.number_input(
        "Malic Acid (g/L)",
        min_value=0.5,
        max_value=6.0,
        value=2.5,
        step=0.01,
        help="Typical range: 0.7 - 5.8"
    )
    
    magnesium = st.number_input(
        "Magnesium (mg/L)",
        min_value=50.0,
        max_value=180.0,
        value=95.0,
        step=1.0,
        help="Typical range: 70 - 162"
    )
    
    color_intensity = st.number_input(
        "Color Intensity",
        min_value=1.0,
        max_value=15.0,
        value=5.5,
        step=0.1,
        help="Typical range: 1.3 - 13.0"
    )

st.markdown("<br>", unsafe_allow_html=True)

# Predict Button
if st.button("🍷 Predict Origin", use_container_width=True):
    # Collect user inputs
    user_inputs = [alcohol, malic_acid, ash, magnesium, total_phenols, color_intensity]
    
    # Create full feature array (13 features total, fill rest with zeros)
    full_features = np.zeros((1, 13))
    full_features[0, :len(user_inputs)] = user_inputs
    
    # Scale the features
    scaled_features = scaler.transform(full_features)
    
    # Make prediction
    prediction = model.predict(scaled_features)
    
    # Get the wine class name
    wine_class = target_names[prediction[0]]
    
    # Display results with animation
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Results container
    st.success("### 🏆 Prediction Complete")
    
    # Display prediction
    st.markdown(f"""
        <div style='text-align: center; padding: 20px;'>
            <h2 style='font-family: Montserrat, sans-serif; color: #D4AF37; 
                       font-size: 36px; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);'>
                {wine_class.upper()}
            </h2>
        </div>
    """, unsafe_allow_html=True)
    
    # Optional: Display confidence (mock for now, since KNN doesn't provide direct probability)
    # You can calculate distance-based confidence if needed
    st.markdown("---")
    
    # Show input summary
    with st.expander("📊 Input Summary"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.write(f"**Alcohol:** {alcohol}%")
            st.write(f"**Ash:** {ash} g/L")
            st.write(f"**Total Phenols:** {total_phenols}")
        with col_b:
            st.write(f"**Malic Acid:** {malic_acid} g/L")
            st.write(f"**Magnesium:** {magnesium} mg/L")
            st.write(f"**Color Intensity:** {color_intensity}")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #888; font-size: 12px; font-family: Lato, sans-serif;'>
        Powered by K-Nearest Neighbors Machine Learning | UCI Wine Dataset
    </div>
""", unsafe_allow_html=True)