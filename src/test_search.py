from similarity import ImageSearch

search_engine = ImageSearch()

query = "data/gallery/img_08.jpg"

results = search_engine.search(query, top_k=5)

for r in results:
    print(r)