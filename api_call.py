from tcgdexsdk import TCGdex, Query
from tcgdexsdk.enums import Quality, Extension
import asyncio
import requests
import cv2
import numpy as np
import picture
from urllib.error import HTTPError

async def main():
    tcgdex = TCGdex()
    possible_cards = await tcgdex.card.list(Query().contains("name", "Unown"))
    if not possible_cards:
        print("No cards found.")
        return

    card_details = []
    count = 0
    for cards in possible_cards:
        try:
            card = await tcgdex.card.get(cards.id)
        except HTTPError as e:
            if e.code == 404:
                print(f"Card Name: {cards} not found (404).")
                print(f"Skipping missing card: {cards.id}")
                continue
            raise

        if not card.image:
            card_details.append({
                "name": card.name,    
                "set": card.set.name,
                "image_url": None
            })
        else:
            img_url = card.get_image_url(Quality.HIGH, Extension.PNG)
            data = requests.get(img_url).content
            
            buf = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            img = picture.letterbox_image(img, 384)
        
            cv2.imshow(card.name, img)
            count += 1
            cv2.imwrite(f"{card.name}_{count}.png", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    return card_details

if __name__ == "__main__":
    asyncio.run(main())