import chromadb
import uuid
import os
import numpy as np
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "chroma_faces")

client = chromadb.PersistentClient(path=DB_PATH)

# Conservation de l'espace cosine, idéal pour la comparaison de vecteurs faciaux
collection = client.get_or_create_collection(
    name="faces_memory",
    metadata={"hnsw:space": "cosine"}
)

def get_nb_faces():
    return collection.count()

def add_to_memory(vector, label):
    if vector is None or len(vector) == 0:
        return False

    try:
        clean_vector = np.array(vector).flatten().astype(float).tolist()
        
        collection.add(
            embeddings=[clean_vector],
            metadatas=[{"label": label}],
            ids=[str(uuid.uuid4())]
        )
        return True
    except Exception as e:
        print(f"Erreur de sauvegarde base de données : {e}")
        return False

def predict(vector, k=3):
    count = collection.count()
    if count == 0:
        return "Inconnu"
    
    clean_vector = np.array(vector).flatten().tolist()
    
    results = collection.query(
        query_embeddings=[clean_vector],
        n_results=min(k, count)
    )
    
    # Extraction des labels des plus proches voisins
    labels = [meta["label"] for meta in results["metadatas"][0]]
    
    if not labels:
        return "Inconnu"
        
    # Retourne le label le plus fréquent parmi les k voisins
    return Counter(labels).most_common(1)[0][0]