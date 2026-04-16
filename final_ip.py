import cv2
import numpy as np


#Preprocessing function

def preprocess(image_path):
    """Load, resize, threshold, and morphologically clean image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    h, w = img.shape[:2]

    new_width = 800
    new_height = int(new_width * h / w)
    img = cv2.resize(img, (new_width, new_height))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(binary, kernel, iterations=2)
    cleaned = cv2.dilate(eroded, kernel, iterations=1)

    return img, cleaned



#Centroid detection function

def get_centroids(binary_img):
    """Detect filled bubbles and return centroids."""
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = [] 
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 100 < area < 2000:  
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centroids.append((cx, cy))

    #Sort by Y, then X (top-to-bottom, left-to-right)
    centroids.sort(key=lambda x: (x[1], x[0]))

    return centroids



#Comparison function

def compare_centroids(omr_img, omr_centroids, ans_centroids, tolerance=15):
    """Compare detected centroids between OMR and answer key."""
    correct = 0
    result = omr_img.copy()

    for oc in omr_centroids:
        matched = False
        for ac in ans_centroids:
            dist = np.linalg.norm(np.array(oc) - np.array(ac))
            if dist < tolerance:
                correct += 1
                matched = True
                cv2.circle(result, oc, 10, (0, 255, 0), 2)  
                break
        if not matched:
            cv2.circle(result, oc, 10, (0, 0, 255), 2)  

    return result, correct


#Resize image for display

def resize_to_screen(img, max_width=1280, max_height=720):
    """Resize image to fit screen while maintaining aspect ratio."""
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h))



#Main function

if __name__ == "__main__":
    omr_img, omr_proc = preprocess(r"C:\Users\parth\Desktop\sem-5\IP\Assignment\Answer_Key.jpg")
    #omr_img, omr_proc = preprocess(r"C:\Users\parth\Desktop\sem-5\IP\Assignment\student_response_6.jpg")
    ans_img, ans_proc = preprocess(r"C:\Users\parth\Desktop\sem-5\IP\Assignment\Student_Response.jpg")

    omr_centroids = get_centroids(omr_proc)
    ans_centroids = get_centroids(ans_proc)

    if len(omr_centroids) > 13:
        omr_centroids = omr_centroids[13:]
    if len(ans_centroids) > 13:
        ans_centroids = ans_centroids[13:]

    result_img, marks = compare_centroids(omr_img, omr_centroids, ans_centroids)

    omr_display = resize_to_screen(omr_proc)
    ans_display = resize_to_screen(ans_proc)
    result_display = resize_to_screen(result_img, max_width=1280, max_height=800)

    cv2.imshow("OMR - Processed", omr_display)
    cv2.imshow("Answer Key - Processed", ans_display)
    cv2.imshow("Result - Checked OMR", result_display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    total_questions = len(ans_centroids)
    print(f"Total Correct Answers : {marks}")
    print(f"Total Questions       : {total_questions}")
    print(f"Final Score           : {marks}/{total_questions}")