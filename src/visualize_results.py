import matplotlib.pyplot as plt
from PIL import Image
from src.similarity import ImageSearch

search_engine = ImageSearch()

query = "data/gallery/img_08.jpg"

results = search_engine.search(query, top_k=5)

plt.figure(figsize=(12,4))

# show query image
img = Image.open(query)
plt.subplot(1,6,1)
plt.imshow(img)
plt.title("Query")
plt.axis("off")

# show similar images
for i,r in enumerate(results):

    img = Image.open(r["image"])
    plt.subplot(1,6,i+2)
    plt.imshow(img)
    plt.title(f"{r['score']:.2f}")
    plt.axis("off")

plt.show()