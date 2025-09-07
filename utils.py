import cv2
import numpy as np
import sklearn
import os

# Kích thước ảnh input (66x200x3) theo paper Nvidia
INPUT_SHAPE = (66, 200, 3)

def preprocess(img):
    """
    Tiền xử lý ảnh:
    - Cắt bỏ phần bầu trời và mũi xe
    - Resize về (66,200,3)
    - Chuyển sang YUV (nvidia paper)
    """
    img = img[60:-25, :, :]  # crop (60px trên, 25px dưới)
    img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    return img

def random_flip(image, steering_angle):
    """Lật ngẫu nhiên ảnh ngang và đổi dấu góc lái"""
    if np.random.rand() < 0.5:
        image = cv2.flip(image, 1)
        steering_angle = -steering_angle
    return image, steering_angle

def random_translate(image, steering_angle, range_x=100, range_y=10):
    """Dịch chuyển ảnh ngang/dọc và điều chỉnh góc lái"""
    trans_x = range_x * (np.random.rand() - 0.5)
    trans_y = range_y * (np.random.rand() - 0.5)
    steering_angle += trans_x * 0.002  # điều chỉnh góc lái theo dịch ngang
    trans_m = np.float32([[1, 0, trans_x], [0, 1, trans_y]])
    height, width = image.shape[:2]
    image = cv2.warpAffine(image, trans_m, (width, height))
    return image, steering_angle

def random_shadow(image):
    """Thêm bóng đổ ngẫu nhiên"""
    h, w = image.shape[0], image.shape[1]
    x1, y1 = w * np.random.rand(), 0
    x2, y2 = w * np.random.rand(), h
    xm, ym = np.mgrid[0:h, 0:w]

    mask = (ym - y1) * (x2 - x1) - (y2 - y1) * (xm - x1) > 0
    cond = mask if np.random.randint(2) == 1 else ~mask
    s_ratio = np.random.uniform(low=0.2, high=0.5)

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[:, :, 2][cond] = hsv[:, :, 2][cond] * s_ratio
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def random_brightness(image):
    """Thay đổi độ sáng ngẫu nhiên"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    ratio = 1.0 + 0.4 * (np.random.rand() - 0.5)
    hsv[:, :, 2] = hsv[:, :, 2] * ratio
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def augment(image, steering_angle):
    """Gói augment ảnh"""
    image, steering_angle = random_flip(image, steering_angle)
    image, steering_angle = random_translate(image, steering_angle)
    image = random_shadow(image)
    image = random_brightness(image)
    return image, steering_angle

def batch_generator(data_dir, image_paths, steering_angles, batch_size, is_training):
    """Sinh dữ liệu cho model.fit_generator"""
    images = np.empty([batch_size, 66, 200, 3])
    steers = np.empty(batch_size)
    while True:
        i = 0
        for index in np.random.permutation(len(image_paths)):
            center, left, right = image_paths[index]
            steering_angle = steering_angles[index]

            # chọn ngẫu nhiên 1 trong 3 camera
            choice = np.random.choice(3)
            if choice == 0:
                image_path = os.path.join(data_dir, center.strip())
            elif choice == 1:
                image_path = os.path.join(data_dir, left.strip())
                steering_angle += 0.2
            else:
                image_path = os.path.join(data_dir, right.strip())
                steering_angle -= 0.2

            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            if is_training:
                image, steering_angle = augment(image, steering_angle)

            image = preprocess(image)

            images[i] = image
            steers[i] = steering_angle
            i += 1
            if i == batch_size:
                break
        yield images, steers
