import torch
from PIL import Image
import open_clip
import numpy as np
import faiss

model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-SO400M-14-SigLIP-384',
    pretrained='webli'
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

img = Image.open('Glimmet.png').convert('RGB')

img = preprocess(img).unsqueeze(0).to(device)

with torch.no_grad():
    embedding = model.encode_image(img)
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)

print(embedding.cpu().numpy().shape)