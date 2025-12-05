import torch
import open_clip
import faiss
from PIL import Image
import numpy as np
import sys

SAVE_PATH = "pokemon_embeddings.pt"

def load_index():
    ckpt = torch.load(SAVE_PATH)
    emb_tensor = ckpt["embeddings"]
    card_ids = ckpt["card_ids"]

    dim = emb_tensor.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb_tensor.numpy())

    return index, card_ids


def embed_image(img: Image.Image, model, preprocess, device):
    t = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.encode_image(t)
        emb /= emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()


def search(img_path, top_k=5):
    # Load index
    index, card_ids = load_index()

    # Load model for a single embedding
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-SO400M-14-SigLIP-384', pretrained='webli'
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    # Embed query image
    img = Image.open(img_path).convert("RGB")
    emb = embed_image(img, model, preprocess, device)

    # Search
    scores, indices = index.search(emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append((score, card_ids[idx]))

    return results

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python image_search.py <image_path>")
        exit(1)

    image_path = sys.argv[1]
    results = search(image_path, top_k=5)

    print("Top matches:")
    for score, card_id in results:
        print(f"Card ID: {card_id}, Similarity Score: {score:.4f}")