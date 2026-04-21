import numpy as np

def gray_world(image):
    image = image.astype(float)

    avg_b = image[:, :, 0].mean()
    avg_g = image[:, :, 1].mean()
    avg_r = image[:, :, 2].mean()

    avg_gray = (avg_b + avg_g + avg_r) / 3

    image[:, :, 0] *= avg_gray / avg_b
    image[:, :, 1] *= avg_gray / avg_g
    image[:, :, 2] *= avg_gray / avg_r

    return image.clip(0, 255).astype('uint8')