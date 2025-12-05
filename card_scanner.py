import numpy as np
import cv2 
from PIL import Image 
import easyocr

def letterbox_image(image, target_size):
    img_np = np.array(image)
    
    h, w = img_np.shape[:2]
    scale = target_size / max(w, h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize using PIL (higher quality than cv2)
    resized = image.resize((new_w, new_h), Image.BILINEAR)

    # Create black square canvas
    result = Image.new("RGB", (target_size, target_size))

    # Compute padding
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2

    # Paste resized into canvas
    result.paste(resized, (x_offset, y_offset))
    return result

def image_capture_from_video(video_capture):
    while True:
        ret, frame = video_capture.read()
        if not ret:
            raise RuntimeError("Error: Could not read frame from video.")

        # Card Cropping Rectangle
        h, w = frame.shape[:2]
        card_h = int(h * 0.8) 
        card_w = int(card_h * 0.716)
        x1 = (w - card_w) // 2
        y1 = (h - card_h) // 2
        x2 = x1 + card_w
        y2 = y1 + card_h
        cv2.rectangle(frame, (x1,y1), (x2, y2), (255, 255, 255), 5)

        zone_Ratio = 0.15
        zone_Height = int(card_h * zone_Ratio)
        # Card Name OCR Rectangle
        name_y1 = y1
        name_y2 = name_y1 + zone_Height
        cv2.rectangle(frame, (x1, name_y1), (x2, name_y2), (0, 255, 0), 3)
        cv2.putText(frame, "Name Region", (x1, name_y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Webcam Feed", frame)
        key =cv2.waitKey(1)

        if key & 0xFF == ord(' '):
            # Converts OpenCV BGR image to PIL RGB image
            cropped_img = frame[y1:y2, x1:x2]
            cropped_img = Image.fromarray(
                cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
            )
            square_crop = letterbox_image(cropped_img, 384)
            
            name_region = frame[name_y1:name_y2, x1:x2]
            name_img = Image.fromarray(
                cv2.cvtColor(name_region, cv2.COLOR_BGR2GRAY)
            )

            return square_crop, name_img

        elif key & 0xFF == ord('q'): 
            print("Exiting...")
            break

    return None, None

def ocr(reader = easyocr.Reader(['en'], gpu=True), name_picture = None, set_picture = None):
    if name_picture is not None:
        return []
    
    name_region = np.array(name_picture)
    name_result = reader.readtext(name_region, detail=1)
    
    ocr_candidates = []
    for box, text, conf in name_result:
        text = text.replace("\n", " ").replace("$", "s").replace("’", "'").strip()
        if not text:
            continue
        ocr_candidates.append({"text": text, "conf": float(conf)})     

    return ocr_candidates

def name_recognition():
    pass

def api_call():
    pass

def embedding_generation():
    pass

def card_matching():
    pass

if __name__ == "__main__":
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("Error: Could not open video.")
        exit()

    video.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    square_cropped_image, name_region_image = image_capture_from_video(video)
    video.release()
    cv2.destroyAllWindows()

    # if square_cropped_image is not None and name_region_image is not None:
    #     square_cropped_image.show(title="Square Cropped Image")
    #     name_region_image.show(title="Name Region Image")

    reader = easyocr.Reader(['en'], gpu=True)
    ocr_candidates = ocr(reader=reader, name_picture=name_region_image)
    print("OCR candidates:", ocr_candidates)