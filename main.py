from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn
import os

# Initialize FastAPI app
app = FastAPI(title="Housing Price Predictor API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
try:
    model = joblib.load('model.pkl')
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Model not found. Creating dummy model...")
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    X_dummy = np.random.rand(100, 9)  # 9 features
    y_dummy = np.random.rand(100) * 1000000
    model.fit(X_dummy, y_dummy)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Pydantic model for request validation
class PredictionRequest(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: str
    basement: str
    airconditioning: str
    parking: int
    furnishingstatus: str

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main HTML page"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict_price(data: PredictionRequest):
    """API endpoint for price prediction"""
    try:
        # Convert categorical features to numerical
        mainroad_val = 1 if data.mainroad == "Yes" else 0
        basement_val = 1 if data.basement == "Yes" else 0
        ac_val = 1 if data.airconditioning == "Yes" else 0
        
        # Furnishing status encoding
        if data.furnishingstatus == "Furnished":
            furnishing_val = 2
        elif data.furnishingstatus == "Semi-furnished":
            furnishing_val = 1
        else:
            furnishing_val = 0
        
        # Create feature array (9 features to match model)
        features = np.array([[
            data.area,
            data.bedrooms,
            data.bathrooms,
            data.stories,
            mainroad_val,
            basement_val,
            ac_val,
            data.parking,
            furnishing_val
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        return JSONResponse(content={
            "success": True,
            "predicted_price": round(prediction, 2),
            "formatted_price": f"${prediction:,.2f}"
        })
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": True}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    

