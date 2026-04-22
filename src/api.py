from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, HTMLResponse
import os
import uuid

from src.similarity import ImageSearch
from src.utils import create_result_image

# Initialize app
app = FastAPI(title="Image Similarity Search API")

# Initialize model
search_engine = ImageSearch()

# Directories
UPLOAD_DIR = "temp"
OUTPUT_DIR = "outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------------------
# Helper Function (DRY principle)
# -------------------------------
def process_image(file_bytes, top_k=5):
    file_id = uuid.uuid4().hex

    temp_path = os.path.join(UPLOAD_DIR, f"{file_id}.jpg")
    output_filename = f"{file_id}.png"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # Save uploaded image
    with open(temp_path, "wb") as f:
        f.write(file_bytes)

    # Run similarity search
    results = search_engine.search(temp_path, top_k=top_k)

    # Create visualization image
    create_result_image(temp_path, results, save_path=output_path)

    # Delete temp file
    os.remove(temp_path)

    return results, output_filename


# -------------------------------
# Home Route
# -------------------------------
@app.get("/", tags=["General"])
def home():
    return {"message": "Image Similarity Search API is running"}


# -------------------------------
# API Endpoint (MAIN)
# -------------------------------
@app.post("/search", tags=["API"])
async def search_image(request: Request, file: UploadFile = File(...)):

    file_bytes = await file.read()
    results, output_filename = process_image(file_bytes)

    image_url = f"{request.base_url}result/{output_filename}"

    return {
        "results": results,
        "result_image_url": image_url
    }


# -------------------------------
# Serve Result Image (Hidden)
# -------------------------------
@app.get("/result/{filename}", include_in_schema=False)
def get_result_image(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)

    if not os.path.exists(file_path):
        return {"error": "File not found"}

    return FileResponse(file_path, media_type="image/png")


# -------------------------------
# UI Endpoint (Hidden)
# -------------------------------
@app.post("/search-ui", response_class=HTMLResponse, include_in_schema=False)
async def search_image_ui(request: Request, file: UploadFile = File(...)):

    file_bytes = await file.read()
    results, output_filename = process_image(file_bytes)

    image_url = f"{request.base_url}result/{output_filename}"

    return f"""
    <html>
        <body style="text-align:center; font-family:Arial;">
            <h2>Image Similarity Results</h2>
            <img src="{image_url}" width="600"/>
            <br><br>
            <a href="{image_url}" target="_blank">Download Image</a>
        </body>
    </html>
    """


# -------------------------------
# Upload Page (MAIN DEMO)
# -------------------------------
@app.get("/upload", response_class=HTMLResponse, tags=["Demo"])
def upload_page():
    return """
    <html>
        <body style="text-align:center; font-family:Arial;">
            <h2>Upload Image</h2>
            <form action="/search-ui" method="post" enctype="multipart/form-data">
                <input type="file" name="file"/>
                <br><br>
                <input type="submit" value="Search"/>
            </form>
        </body>
    </html>
    """