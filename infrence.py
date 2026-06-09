from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
import asyncio
import os
from pathlib import Path
import time
from src.run_yolo_gpu import LicensePlateSystem

app = FastAPI(docs_url=None, redoc_url=None)  # disable default docs
app.mount("/static", StaticFiles(directory="swagger-ui-dist"), name="static")

# Custom offline Swagger
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="Vision Services",
        swagger_js_url="/static/swagger-ui-bundle.js",  # local JS
        swagger_css_url="/static/swagger-ui.css"        # local CSS
    )


# Allowed single characters in the middle of the plate
# ALLOWED_CHARS = "BJDSṢṬQLMVHNYAPTṮZŽŠOFKG$&#"

# # Compile regex for performance: 
# # Matches 2 digits, then one allowed char, then 5 digits
# PATTERN = re.compile(rf"^\d{{2}}[{re.escape(ALLOWED_CHARS)}]\d{{5}}$")

# Create directories if they don't exist
CROPPED_PLATES_DIR = Path("./cropped_plates")
CROPPED_PLATES_DIR.mkdir(exist_ok=True, parents=True)

@app.on_event("startup")
async def startup_event():
    app.state.plate_det_rec = LicensePlateSystem(
        "./models/best.engine",
        "./models/rb_scaner_fp32.engine"  
    )
    # Ensure the cropped_plates directory exists on startup
    CROPPED_PLATES_DIR.mkdir(exist_ok=True, parents=True)

@app.post("/process-image")
async def process_image(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    temp_path = None
    try:
        # Ensure cropped_plates directory exists
        CROPPED_PLATES_DIR.mkdir(exist_ok=True, parents=True)
        
        # Save uploaded file temporarily
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        # Process the image
        t1 = time.time()
        results, _ = await asyncio.to_thread(app.state.plate_det_rec, [temp_path])
        print(time.time() - t1, "times it take ")
        # Clean up files
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Instead of removing the entire directory, just remove the contents
        # This allows LicensePlateSystem to write to it
        for item in CROPPED_PLATES_DIR.iterdir():
            if item.is_file():
                item.unlink()

        # Filter results based on pattern match
        filtered_results = []
        for text, conf in results:
            # if PATTERN.match(text):
                if conf >= 0.8:
                    filtered_results.append({"text": text, "confidence": float(conf)})

        return {"results": filtered_results}

    except Exception as e:
        # Cleanup on error
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("infrence:app", host="0.0.0.0", port=9090, reload=True)