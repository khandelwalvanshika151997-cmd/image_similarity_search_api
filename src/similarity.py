import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.model import EmbeddingModel



EMBEDDINGS_PATH = "embeddings/gallery_embeddings.npy"
PATHS_PATH = "embeddings/image_paths.npy"


class ImageSearch:

    def __init__(self):

        self.embeddings = np.load(EMBEDDINGS_PATH)
        self.paths = np.load(PATHS_PATH)

        self.model = EmbeddingModel()

    def search(self, query_image, top_k=5):

        query_embedding = self.model.extract(query_image).reshape(1, -1)

        scores = cosine_similarity(query_embedding, self.embeddings)[0]

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for idx in top_indices:
            results.append({
                "image": self.paths[idx],
                "score": float(scores[idx])
            })

        return results