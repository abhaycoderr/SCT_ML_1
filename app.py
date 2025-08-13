
import streamlit as st # The main Streamlit library
import pandas as pd    # For creating DataFrames for prediction input
import joblib          # For loading the pre-trained model




# Set page title and icon
st.set_page_config(page_title="House Price Predictor", page_icon="🏡")


FEATURES = ['GrLivArea', 'BedroomAbvGr', 'FullBath']

# Load the pre-trained model
try:
    # The model file 'linear_regression_model.pkl' should be in the same directory as app.py
    model = joblib.load('linear_regression_model.pkl')
    st.success("Model loaded successfully! Ready for predictions.")
except FileNotFoundError:
    st.error("Error: Trained model file 'linear_regression_model.pkl' not found.")
    st.warning("Please ensure you have run 'linear_regression_model.py' once to train and save the model.")
    st.stop() # Stop the app if the model isn't found



st.title("🏡 Simple House Price Predictor")
st.markdown("Enter the details of the house below to get a price prediction.")


st.header("House Features")


min_grlivarea, max_grlivarea = 500, 5000 # Square footage range
min_bedrooms, max_bedrooms = 0, 8        # Bedroom count range
min_fullbath, max_fullbath = 0, 5        # Bathroom count range


col1, col2, col3 = st.columns(3)

with col1:
    gr_liv_area = st.number_input(
        "**Living Area (sq ft)**",
        min_value=float(min_grlivarea),
        max_value=float(max_grlivarea),
        value=1500.0, # Default value
        step=100.0,
        help="Above ground living area in square feet."
    )

with col2:
    bedroom_abv_gr = st.number_input(
        "**Number of Bedrooms**",
        min_value=min_bedrooms,
        max_value=max_bedrooms,
        value=3,
        step=1,
        help="Number of bedrooms above grade (ground)."
    )

with col3:
    full_bath = st.number_input(
        "**Number of Full Bathrooms**",
        min_value=min_fullbath,
        max_value=max_fullbath,
        value=2,
        step=1,
        help="Number of full bathrooms above grade (ground)."
    )


if st.button("Predict House Price"):
    # Create a DataFrame from the user's input
    input_data = pd.DataFrame([[gr_liv_area, bedroom_abv_gr, full_bath]], columns=FEATURES)

    # Make the prediction
    try:
        predicted_price = model.predict(input_data)[0]
        st.success(f"**Predicted House Price:** ${predicted_price:,.2f}")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.warning("Please check your input values.")

st.markdown("---")
st.markdown("Developed with Streamlit and scikit-learn.")