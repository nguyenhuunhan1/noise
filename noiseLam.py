import cv2 as cv
import numpy as np


def add_gauss_noise(img):
    mean = 0
    sigma = 20
    noise = np.random.normal(mean, sigma, img.shape)
    img_n = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img_n


def add_peper_noise(img, amount=0.02):
    noisy = img.copy()
    num_pixels = int(amount * img.size)

    # white noise
    coords = [np.random.randint(0, i - 1, num_pixels) for i in img.shape]
    noisy[coords[0], coords[1]] = 255

    # black noise
    coords = [np.random.randint(0, i - 1, num_pixels) for i in img.shape]
    noisy[coords[0], coords[1]] = 0

    return noisy


def restore_img(img_noise):
    return cv.GaussianBlur(img_noise, (3, 3), 0)


if __name__ == "__main__":

    # 🔴 ĐỔI ẢNH Ở ĐÂY
    img = cv.imread("anh.jpg")

    if img is None:
        print("❌ Không tìm thấy ảnh anh.jpg")
        exit()

    # 1️⃣ Chuyển xám
    img_bw = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # 2️⃣ Canny edge
    ed1 = cv.Canny(img, 100, 200)

    # 3️⃣ Tạo ROI
    h, w = ed1.shape
    mask = np.zeros_like(ed1)

    poly = np.array(
        [[
            (0, h),
            (w, h),
            (w // 2 + 50, h // 2),
            (w // 2 - 50, h // 2)
        ]],
        dtype=np.int32
    )

    cv.fillPoly(mask, poly, 255)
    roi = cv.bitwise_and(ed1, mask)

    # 4️⃣ Hiển thị edge & ROI
    img2 = np.concatenate((ed1, roi), axis=1)
    cv.imshow("Edge | ROI", img2)
    cv.waitKey(0)
    cv.destroyAllWindows()

    # 5️⃣ Hough Line
    lines = cv.HoughLinesP(
        roi,
        rho=1.0,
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

    # 6️⃣ Hiển thị kết quả cuối
    cv.imshow("Lane Detection Result", lane_img)
    cv.waitKey(0)
    cv.destroyAllWindows()
