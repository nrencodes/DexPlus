import cv2
import easyocr
import numpy as np
import re

if __name__ == "__main__":
    reader = easyocr.Reader(['en'], gpu=True)

    # --- Name: just take the highest-confidence text box ---
    name_region = cv2.imread("name_region.jpg", cv2.IMREAD_GRAYSCALE)
    name_result = reader.readtext(name_region, detail=1)
    ocr_candidates = []
    for box, text, conf in name_result:
        text = text.replace("\n", " ").replace("$", "s").replace("’", "'").strip()
        if not text:
            continue
        ocr_candidates.append({"text": text, "conf": float(conf)})        
    
    print("OCR candidates:", ocr_candidates)

    # if name_result:
    #     name_result = [r for r in name_result if not any(ch.isdigit() for ch in r[1])]
    #     best_name = max(name_result, key=lambda r: r[2])  # r[2] = confidence
    #     card_name = best_name[1]
    #     card_name = card_name.replace("$", "s").replace("’", "'").strip()
    # else:
    #     card_name = ""

    # print("Name:", card_name)

    # --- Set number: restrict chars + light cleanup ---
    # --- Does not include promo cards without set numbers
    # set_region = cv2.imread("set_region.jpg", cv2.IMREAD_GRAYSCALE)
    # set_result = reader.readtext(set_region, detail=1, allowlist="0123456789/")
    # set_number = ""

    # if set_result:
    #     # only consider entries with a slash
    #     slash_entries = [r for r in set_result if "/" in r[1]]
    #     print(slash_entries)
    #     if slash_entries:
    #         best_set = max(slash_entries, key=lambda r: r[2])
    #         raw = best_set[1].replace(" ", "").replace("\n", "")
    #         raw = raw.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")

    #         # extract exactly 3 digits before and after slash
    #         match = re.search(r"(\d{3}/\d{3})", raw)
    #         if match:
    #             set_number = match.group(1)

    # print("Set number:", repr(set_number))