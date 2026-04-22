# Image Similarity Search API

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Computer Vision](https://img.shields.io/badge/Computer-Vision-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A deep learning powered image similarity search engine using **ResNet50 embeddings** and **FastAPI** for real-time visual search.

# Image Similarity Search API (Computer Vision)

A deep learning powered image similarity search system that retrieves visually similar images using CNN embeddings.

The system converts images into feature vectors using a pretrained ResNet50 model and compares them using cosine similarity. It is deployed as a FastAPI REST service allowing users to upload an image and retrieve similar images from a gallery.

This project demonstrates how modern visual search engines and product recommendation systems work.

# Problem Statement

Many applications require finding visually similar images instead of exact matches.

## Examples include:

- Reverse image search
- E-commerce product recommendations
- Fashion similarity detection
- Duplicate image detection
- Visual recommendation systems

Traditional pixel comparison fails because it cannot capture semantic meaning.
Deep learning solves this by converting images into high-dimensional embeddings that represent visual features.

# Solution Overview

This project uses a pretrained ResNet50 convolutional neural network to extract feature embeddings from images.

## Workflow:

1. All gallery images are converted into embeddings
2. Embeddings are stored in a vector database
3. When a user uploads a query image:
 - The image is converted to an embedding
 - Cosine similarity is computed against gallery embeddings
 - The Top-K most similar images are returned

The system is deployed using FastAPI, making it easy to integrate into real applications.

# Architecture

The system follows a two-stage pipeline.

## 1️⃣ Gallery Embedding Phase

Gallery Images
↓
ResNet50 Feature Extractor
↓
2048-Dimensional Embedding
↓
Saved to embedding database

## 2️⃣ Search Phase

Query Image
↓
ResNet50 Feature Extraction
↓
Query Embedding
↓
Cosine Similarity with Gallery Embeddings
↓
Return Top-K Similar Images

# Demo

## Web Interface (Recommended)

A simple browser-based interface is provided for easy testing.

Users can upload an image and instantly view similarity results with a visual preview and download option.

Visit:
http://127.0.0.1:8000/upload

![Visual Results](assets/visual_results.png)

---

## API Documentation (Swagger UI)

The API provides interactive documentation via Swagger UI for developers.

Users can test the `/search` endpoint by uploading an image and viewing the JSON response.

![Swagger UI](assets/swagger_ui.png)

---

## API Usage

### Endpoint

POST /search

Upload an image to retrieve visually similar images from the gallery.

---

### Example Request

curl -X POST "http://127.0.0.1:8000/search" \
-H "accept: application/json" \
-H "Content-Type: multipart/form-data" \
-F "file=@image.jpg"

### Example Response
{
  "results": [
    {
      "image": "data/gallery/img_02.jpg",
      "score": 1.0
    },
    ...
  ],
  "result_image_url": "http://127.0.0.1:8000/result/<filename>.png"
}

### Output

The system provides:

Ranked list of similar images with similarity scores
A downloadable visual result image showing:
Query image
Top-K similar images
Similarity scores

Higher scores indicate stronger similarity.

# Tech Stack
Python
PyTorch
Torchvision
FastAPI
NumPy
Scikit-learn
Uvicorn
Matplotlib

# Project Structure
image_similarity_search_api/

├── assets/                     # Screenshots used in README
│   ├── swagger_ui.png
│   ├── search_result.png
│   
├── data/
│   └── gallery/                # Image dataset
│
├── embeddings/                 # Precomputed embeddings
│   ├── gallery_embeddings.npy
│   └── image_paths.npy
│
├── src/
│   ├── __init__.py
│   ├── model.py                # ResNet feature extractor
│   ├── build_gallery.py        # Generate embeddings
│   ├── similarity.py           # Similarity search logic
│   ├── api.py                  # FastAPI service
│   ├── test_model.py           # Feature extraction test
│   ├── test_search.py          # Search engine test
│   └── visualize_results.py    # Visualize results
│
├── requirements.txt
└── README.md

The project separates model logic, similarity search, and API deployment for maintainability and scalability.

# How to Run

## 1️⃣ Clone the repository
git clone https://github.com/khandelwalvanshika151997-cmd/image_similarity_search_api.git
cd image_similarity_search_api

## 2️⃣ Create virtual environment
python -m venv venv

Activate environment

Windows
venv\Scripts\activate

Linux / macOS
source venv/bin/activate

## 3️⃣ Install dependencies
pip install -r requirements.txt

## 4️⃣ Build gallery embeddings
Convert gallery images into embeddings.

python -m src.build_gallery

## 5️⃣ Start the API server
uvicorn src.api:app --reload

## 6️⃣ Open Swagger UI
http://127.0.0.1:8000/docs

Upload an image and test the similarity search.

# Performance

Gallery size: 20 images
Embedding dimension: 2048
Average search latency: ~50 ms

Embeddings are precomputed to enable fast similarity search.

# Real-World Applications
Reverse image search
E-commerce product recommendations
Fashion similarity systems
Duplicate image detection
Visual recommendation engines
Content moderation systems

# Future Improvements

Integrate FAISS for large-scale vector search
Add GPU acceleration
Deploy using Docker
Build a web interface for visual search
Support larger image datasets

# Author

This project was developed as part of a Machine Learning / Computer Vision portfolio demonstrating deep learning-based image similarity search and API deployment.

# Why This Project Matters

This project demonstrates:

Deep learning feature extraction
Image embedding generation
Vector similarity search
API deployment using FastAPI
Real-world computer vision applications

It reflects how modern visual search systems are implemented in production environments.