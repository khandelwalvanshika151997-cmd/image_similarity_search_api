import os
import numpy as np
from model import EmbeddingModel
from PIL import Image
from tqdm import tqdm

DATA_DIR = "data/gallery"
SAVE_PATH = "embeddings/gallery_embeddings.npy"
PATHS_SAVE = "embeddings/image_paths.npy"

model = EmbeddingModel()

embeddings = []
paths = []

for img_name in tqdm(os.listdir(DATA_DIR)):
    
    img_path = os.path.join(DATA_DIR, img_name)
    
    if not img_name.lower().endswith((".jpg",".png",".jpeg")):
        continue
    
    emb = model.extract(img_path)
    
    embeddings.append(emb)
    paths.append(img_path)

embeddings = np.vstack(embeddings)

os.makedirs("embeddings", exist_ok=True)

np.save(SAVE_PATH, embeddings)
np.save(PATHS_SAVE, paths)

print("Gallery embeddings saved")
print("Shape:", embeddings.shape)