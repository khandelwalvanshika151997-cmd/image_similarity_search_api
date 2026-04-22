import matplotlib.pyplot as plt
from PIL import Image

def create_result_image(query, results, save_path="result.png"):
    plt.figure(figsize=(12,4))

    # Query image
    img = Image.open(query)
    plt.subplot(1,6,1)
    plt.imshow(img)
    plt.title("Query")
    plt.axis("off")

    # Similar images
    for i, r in enumerate(results):
        img = Image.open(r["image"])
        plt.subplot(1,6,i+2)
        plt.imshow(img)
        plt.title(f"{r['score']:.2f}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    return save_path