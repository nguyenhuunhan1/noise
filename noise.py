import cv2 as cv
import numpy as np

def add_gauss_noise(img, mean=0, sigma=20):
    noise = np.random.normal(mean, sigma, img.shape)
    noisy_img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return noisy_img

def add_pepper_noise(img, amount=0.02):
    noisy = img.copy()
    h, w, c = img.shape
    num_pixels = int(amount * h * w)

    ys = np.random.randint(0, h, num_pixels)
    xs = np.random.randint(0, w, num_pixels)
    noisy[ys, xs] = [255, 255, 255]

    ys = np.random.randint(0, h, num_pixels)
    xs = np.random.randint(0, w, num_pixels)
    noisy[ys, xs] = [0, 0, 0]

    return noisy

if __name__ == "__main__":

    img = cv.imread("anh.jpg")

    if img is None:
        print("❌ Không đọc được ảnh anh.jpg")
        exit()

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    edges = cv.Canny(gray, 100, 200)

    h, w = edges.shape
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, h),
        (w, h),
        (w // 2 + 50, h // 2),
        (w // 2 - 50, h // 2)
    ]], dtype=np.int32)

    cv.fillPoly(mask, polygon, 255)
    roi = cv.bitwise_and(edges, mask)

    show1 = np.concatenate((edges, roi), axis=1)
    cv.imshow("Edges | ROI", show1)
    cv.waitKey(0)
    cv.destroyAllWindows()

    lines = cv.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=150
    )

    lane_img = img.copy()

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv.line(lane_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    cv.imshow("Lane Detection", lane_img)
    cv.waitKey(0)
    cv.destroyAllWindows()

    gauss_img = add_gauss_noise(img)
    pepper_img = add_pepper_noise(img)

    compare = np.concatenate((img, gauss_img, pepper_img), axis=1)
    cv.imshow("Compare", compare)
    cv.waitKey(0)
    cv.destroyAllWindows()
