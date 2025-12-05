from tcgdexsdk import TCGdex, Query
from tcgdexsdk.enums import Quality, Extension
import requests
import picture
import numpy as np
import cv2
import torch
from PIL import Image
import open_clip
import numpy as np
import faiss
import io
import os
import asyncio

SAVE_PATH = "pokemon_embeddings.pt"

async def scan_card():
    model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-SO400M-14-SigLIP-384',
    pretrained='webli'
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    tcgdex = TCGdex()
    all_cards = await tcgdex.card.list(Query())
    cards_with_image = [card for card in all_cards if card.image is not None]
    print(f"Number of cards with images: {len(cards_with_image)}")

    if os.path.exists(SAVE_PATH):
        ckpt = torch.load(SAVE_PATH)
        emb_tensor = ckpt['embeddings']
        card_ids = ckpt["card_ids"]
        embeddings = [e for e in emb_tensor] 
        existing_ids = set(card_ids)

        print(
            f"[LOAD] Loaded {emb_tensor.shape[0]} embeddings and "
            f"{len(card_ids)} card IDs from {SAVE_PATH}"
        )
    else:
        embeddings = []
        card_ids = []
        existing_ids = set()
        print("[START] No existing embeddings found. Starting fresh.")
    for i, card in enumerate(cards_with_image):
        if card.id in existing_ids:
            continue

        try:
            # Download high-quality PNG
            url = card.get_image_url(Quality.HIGH, Extension.PNG)
            data = requests.get(url, timeout=10).content

            # Load PNG
            img_pil = Image.open(io.BytesIO(data)).convert("RGB")
            img_cv = np.array(img_pil)[:, :, ::-1]

            # Letterbox to 384 (same as webcam)
            img_cv = picture.letterbox_image(img_cv, 384)
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

            # Convert back to PIL for preprocess
            img_pil = Image.fromarray(img_cv)

            # SigLIP preprocess
            img = preprocess(img_pil).unsqueeze(0).to(device)

            # Embed
            with torch.no_grad():
                emb = model.encode_image(img)
                emb = emb / emb.norm(dim=-1, keepdim=True)

            embeddings.append(emb.squeeze(0).cpu())
            card_ids.append(card.id)
            existing_ids.add(card.id)
            print(f"[EMBED] {card.name} ({card.id})")

            if (len(embeddings) % 200) == 0:
                    emb_tensor_partial = torch.stack(embeddings)
                    torch.save({
                        "embeddings": emb_tensor_partial,
                        "card_ids": card_ids
                    }, SAVE_PATH)
                    print(f"[CHECKPOINT] Saved {len(embeddings)} embeddings so far...")

        except Exception as e:
            print(f"[SKIP] {card.name} ({card.id}) — {e}")
            continue

    # Save final aligned set
    emb_tensor = torch.stack(embeddings)

    torch.save(
        {
        "embeddings": emb_tensor,
        "card_ids": card_ids
        }, 
        SAVE_PATH
    )

    print(
        f"[SAVE COMPLETE] Saved {len(embeddings)} embeddings "
        f"and {len(card_ids)} card IDs to {SAVE_PATH}"
    )

if __name__ == "__main__":
    asyncio.run(scan_card(None))