import gradio as gr
import pandas as pd
import joblib
import numpy as np

# Load or create model
try:
    model = joblib.load('model.pkl')
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Creating dummy model for demonstration...")
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    # Train on 9 features to match your existing model
    X_dummy = np.random.rand(100, 9)  # 9 features only
    y_dummy = np.random.rand(100) * 1000000
    model.fit(X_dummy, y_dummy)

def predict_price(area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, 
                 hotwaterheating, airconditioning, parking, prefarea, furnishingstatus):
    """Predict house price - adjusted to 9 features"""
    try:
        # Convert categorical inputs to numerical
        mainroad_val = 1 if mainroad == "Yes" else 0
        guestroom_val = 1 if guestroom == "Yes" else 0
        basement_val = 1 if basement == "Yes" else 0
        heating_val = 1 if hotwaterheating == "Yes" else 0
        ac_val = 1 if airconditioning == "Yes" else 0
        prefarea_val = 1 if prefarea == "Yes" else 0
        
        # Furnishing status encoding
        if furnishingstatus == "Furnished":
            furnishing_val = 2
        elif furnishingstatus == "Semi-furnished":
            furnishing_val = 1
        else:
            furnishing_val = 0
        
        # Create feature array with EXACTLY 9 features (remove 3 features)
        # Removing: guestroom_val, heating_val, prefarea_val to match your model
        features = np.array([[area, bedrooms, bathrooms, stories, mainroad_val, 
                            basement_val, ac_val, parking, furnishing_val]])
        
        print(f"Features shape: {features.shape}")  # Debug print
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        return f"💰 Estimated Property Price: ${prediction:,.2f}"
    
    except Exception as e:
        return f"❌ Error in prediction: {str(e)}"

# Gradio Interface (simplified to match 9 features)
with gr.Blocks(theme=gr.themes.Soft(), title="Housing Price Predictor") as demo:
    
    gr.Markdown("# 🏠 Housing Price Predictor")
    gr.Markdown("Predict house prices based on property features.")
    
    with gr.Row():
        with gr.Column():
            area = gr.Number(label="Area (sq ft)", value=7420, minimum=1000)
            bedrooms = gr.Slider(label="Bedrooms", minimum=1, maximum=10, value=4, step=1)
            bathrooms = gr.Slider(label="Bathrooms", minimum=1, maximum=5, value=2, step=1)
            stories = gr.Slider(label="Stories", minimum=1, maximum=4, value=2, step=1)
            parking = gr.Slider(label="Parking Spaces", minimum=0, maximum=5, value=2, step=1)
        
        with gr.Column():
            mainroad = gr.Radio(label="Main Road Access", choices=["Yes", "No"], value="Yes")
            basement = gr.Radio(label="Basement", choices=["Yes", "No"], value="No")
            airconditioning = gr.Radio(label="Air Conditioning", choices=["Yes", "No"], value="Yes")
            furnishingstatus = gr.Radio(label="Furnishing Status", 
                                      choices=["Furnished", "Semi-furnished", "Unfurnished"], 
                                      value="Furnished")
            
            # Hidden inputs to maintain function signature
            guestroom = gr.Radio(label="Guest Room", choices=["Yes", "No"], value="No", visible=False)
            hotwaterheating = gr.Radio(label="Hot Water Heating", choices=["Yes", "No"], value="No", visible=False)
            prefarea = gr.Radio(label="Preferred Area", choices=["Yes", "No"], value="No", visible=False)
    
    with gr.Row():
        predict_btn = gr.Button("🔮 Predict Price", variant="primary", size="lg")
    
    output = gr.Textbox(label="Prediction Result", lines=2, max_lines=3)
    
    # Event handlers
    predict_btn.click(
        fn=predict_price,
        inputs=[area, bedrooms, bathrooms, stories, mainroad, guestroom, basement,
               hotwaterheating, airconditioning, parking, prefarea, furnishingstatus],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch(share=True)
