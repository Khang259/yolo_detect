import cv2
import numpy as np
import os

# Luôn suy ra đường dẫn tuyệt đối của ảnh dựa trên vị trí file này
script_dir = os.path.dirname(__file__)
image_path = os.path.join(script_dir, "image_color.webp")

def detect_green_blue(image_path):
    # 1. Đọc ảnh
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Không thể đọc ảnh tại: {os.path.abspath(image_path)}. Hãy kiểm tra đường dẫn hoặc tên file.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 2. Chuyển sang HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # 3. Định nghĩa khoảng màu
    # Xanh lá
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # Xanh dương
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # 4. Làm sạch từng mask riêng
    kernel = np.ones((5,5), np.uint8)
    mask_green_clean = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
    mask_green_clean = cv2.morphologyEx(mask_green_clean, cv2.MORPH_CLOSE, kernel)

    mask_blue_clean = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
    mask_blue_clean = cv2.morphologyEx(mask_blue_clean, cv2.MORPH_CLOSE, kernel)

    # 5. Tìm contour và vẽ bounding boxes theo từng màu
    contours_green, _ = cv2.findContours(mask_green_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_blue, _ = cv2.findContours(mask_blue_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_result = img.copy()
    print(f"img_result: {img_result.shape}")

    # Vẽ bbox màu xanh lá (green)
    for cnt in contours_green:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_result, (x, y), (x+w, y+h), (0, 255, 0), 2)
        print(f"[GREEN] Bounding box: x={x}, y={y}, w={w}, h={h}")

    # Vẽ bbox màu xanh dương (blue)
    for cnt in contours_blue:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_result, (x, y), (x+w, y+h), (0, 0, 255), 2)
        print(f"[BLUE] Bounding box: x={x}, y={y}, w={w}, h={h}")

    # 6. Hiển thị trực quan
    cv2.imshow("Original", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    cv2.imshow("Mask Green", mask_green_clean)
    cv2.imshow("Mask Blue", mask_blue_clean)
    cv2.imshow("Detected Objects (Green & Blue)", cv2.cvtColor(img_result, cv2.COLOR_RGB2BGR))

    cv2.waitKey(0)  # Chờ nhấn phím bất kỳ để tắt
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print(f"Đang đọc ảnh tại: {os.path.abspath(image_path)}")
    detect_green_blue(image_path)
