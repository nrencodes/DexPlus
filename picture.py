from tkinter import Image
import cv2 
import numpy as np
from PIL import Image
def letterbox_image(image, target_size):
    h, w = image.shape[:2]
    scale = target_size / max(w, h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    result = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    result[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return result

if __name__ == "__main__":

    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("Error: Could not open video.")
        exit()


    video.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    while True:
        ret, frame = video.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        
        # Card Cropping Rectangle
        h, w = frame.shape[:2]
        card_h = int(h * 0.95) 
        card_w = int(card_h * 0.716)
        x1 = (w - card_w) // 2
        y1 = (h - card_h) // 2
        x2 = x1 + card_w
        y2 = y1 + card_h
        cv2.rectangle(frame, (x1,y1), (x2, y2), (255, 255, 255), 5)
        
        zone_Ratio = 0.15
        zone_Height = int(card_h * zone_Ratio)

        # # Card Name OCR Rectangle
        # name_y1 = y1
        # name_y2 = name_y1 + zone_Height
        # cv2.rectangle(frame, (x1, name_y1), (x2, name_y2), (0, 255, 0), 3)
        # cv2.putText(frame, "Name Region", (x1, name_y1 - 10),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Webcam Feed", frame)

        key = cv2.waitKey(1)     
        if key & 0xFF == ord(' '):
            print("Capturing card...")

            # --- Use FULL FRAME for detection ---
            rough = frame.copy()

            # --- Preprocess ---
            gray = cv2.cvtColor(rough, cv2.COLOR_BGR2GRAY)
            gray_blur = cv2.GaussianBlur(gray, (5,5), 0)

            # --- Otsu threshold (more stable on dark backgrounds) ---
            _, th = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # --- Edges from threshold ---
            edges = cv2.Canny(th, 30, 150)

            # --- Find contours ---
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 0:
                print("No contours found.")
                continue

            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            quad = None
            card_aspect = 88.0 / 63.0  # ≈1.4

            for cnt in contours:
                area = cv2.contourArea(cnt)

                # Ignore small contours (< 5% of frame)
                if area < (frame.shape[0] * frame.shape[1] * 0.05):
                    continue

                peri = cv2.arcLength(cnt, True)

                # More forgiving epsilon (helps detect rectangles)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

                if len(approx) != 4:
                    continue

                x, y, w_c, h_c = cv2.boundingRect(approx)
                aspect = h_c / float(w_c)

                # Must be roughly the shape of a Pokémon card
                if 1.1 < aspect < 1.7:
                    quad = approx
                    break

            # ---- FALLBACK if contour fails ----
            if quad is None:
                print("Using fallback bounding box.")
                quad = np.array([
                    [x1, y1],
                    [x2, y1],
                    [x2, y2],
                    [x1, y2]
                ], dtype=np.float32)

            # ---- Order the 4 points (inline version) ----
            pts = quad.reshape(4,2)
            s = pts.sum(axis=1)
            tl = pts[np.argmin(s)]
            br = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            tr = pts[np.argmin(diff)]
            bl = pts[np.argmax(diff)]

            src = np.float32([tl, tr, br, bl])

            # ---- Compute warp dimensions ----
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxW = int(max(widthA, widthB))

            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxH = int(max(heightA, heightB))

            dst = np.float32([
                [0, 0],
                [maxW - 1, 0],
                [maxW - 1, maxH - 1],
                [0, maxH - 1]
            ])

            # ---- Perspective Warp ----
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(rough, M, (maxW, maxH))

            # ---- Lighting normalization (CLAHE) ----
            lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            cl = clahe.apply(l)

            norm = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

            # ---- Letterbox to 384 ----
            square = letterbox_image(norm, 384)

            # ---- Convert to RGB + Save ----
            square_rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
            Image.fromarray(square_rgb).save("square_cropped_image.jpg")
            Image.fromarray(square_rgb).show()

            print("Saved card → square_cropped_image.jpg")
            # # -------- 10. OCR regions still use your UI box --------
            # name_region = frame[name_y1:name_y2, x1:x2]
            # name_gray = cv2.cvtColor(name_region, cv2.COLOR_BGR2GRAY)
            # cv2.imwrite("name_region.jpg", name_gray)

        elif key & 0xFF == ord('q'): 
            print("Exiting...")
            break
   
    video.release()
    cv2.destroyAllWindows()