from model import EmbeddingModel

image_path = "data/gallery/img_08.jpg"

model = EmbeddingModel()

embedding = model.extract(image_path)

print("Embedding shape:", embedding.shape)