# search_review.py
import faiss
import numpy as np
import pickle

# ====== 데이터 로드 ======
print("Loading embeddings...")
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

embeddings = data['embeddings']
documents = data['documents']
ids = data['ids']
labels = data['labels']

n, d = embeddings.shape
print(f"Loaded {n} embeddings with dimension {d}")

# ====== FAISS 인덱스 생성 ======

# 1. HNSW
print("\nBuilding HNSW index...")
index_hnsw = faiss.IndexHNSWFlat(d, 32)
index_hnsw.add(embeddings)
print(f"HNSW index size: {index_hnsw.ntotal}")

# 2. IVFFlat
print("\nBuilding IVFFlat index...")
nlist = 100
quantizer = faiss.IndexFlatL2(d)
index_ivf = faiss.IndexIVFFlat(quantizer, d, nlist)
index_ivf.train(embeddings)
index_ivf.add(embeddings)
index_ivf.nprobe = 10
print(f"IVFFlat index size: {index_ivf.ntotal}")

# 3. IVFPQ
print("\nBuilding IVFPQ index...")
m = 8
index_pq = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8)
index_pq.train(embeddings)
index_pq.add(embeddings)
index_pq.nprobe = 10
print(f"IVFPQ index size: {index_pq.ntotal}")


# ====== 검색 함수 ======
def search_similar(query_idx, index, k=5):
    query_vec = embeddings[query_idx:query_idx + 1]
    distances, indices = index.search(query_vec, k + 1)

    print(f"\n쿼리: [{labels[query_idx]}] {documents[query_idx]}")
    print("-" * 50)

    for dist, idx in zip(distances[0], indices[0]):
        if idx == query_idx:
            continue
        print(f"(거리: {dist:.4f}) [{labels[idx]}] {documents[idx]}")


# ====== 테스트 ======
print("\n" + "=" * 50)
print("HNSW 검색 결과:")
search_similar(0, index_hnsw, k=5)

print("\n" + "=" * 50)
print("IVFFlat 검색 결과:")
search_similar(0, index_ivf, k=5)

print("\n" + "=" * 50)
print("IVFPQ 검색 결과:")
search_similar(0, index_pq, k=5)

# ====== 저장 ======
faiss.write_index(index_hnsw, "index_hnsw.faiss")
faiss.write_index(index_ivf, "index_ivf.faiss")
faiss.write_index(index_pq, "index_pq.faiss")
print("\nIndexes saved!")