# embed_reviews.py
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import pickle

# ====== 설정 ======
INPUT_FILE = "ratings_train.txt"
OUTPUT_FILE = "embeddings.pkl"
BATCH_SIZE = 64

# ====== 모델 로드 ======
print("Loading ko-sbert model...")
model = SentenceTransformer("jhgan/ko-sbert-sts")  # 또는 다른 모델

# ====== 데이터 로드 ======
print("Loading data...")
df = pd.read_csv(INPUT_FILE, sep='\t')
df = df.dropna(subset=['document'])
documents = df['document'].astype(str).tolist()
ids = df['id'].tolist()
labels = df['label'].tolist()

print(f"Total documents: {len(documents)}")

# ====== 임베딩 (한 줄로 끝) ======
print("Generating embeddings...")
embeddings = model.encode(
    documents,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True
)

print(f"Embeddings shape: {embeddings.shape}")  # (N, 768)

# ====== (선택) 차원 축소 ======
REDUCE_DIM = 64  # None이면 그대로

if REDUCE_DIM:
    from sklearn.decomposition import PCA

    print(f"Reducing to {REDUCE_DIM}D...")
    pca = PCA(n_components=REDUCE_DIM)
    embeddings = pca.fit_transform(embeddings)

    with open("pca_model.pkl", "wb") as f:
        pickle.dump(pca, f)

# ====== 저장 ======
result = {
    'ids': ids,
    'documents': documents,
    'labels': labels,
    'embeddings': embeddings.astype(np.float32)
}

with open(OUTPUT_FILE, 'wb') as f:
    pickle.dump(result, f)

print(f"Done! Shape: {embeddings.shape}")