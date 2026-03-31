import numpy as np

image = np.array([
    [0, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0],
])

# 3x3 structuring element (square)
SE = np.array([
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
])


def print_matrix(title, matrix):
    print(title)
    for row in matrix:
        print(" ".join(str(v) for v in row))
    print()


def dilation(img, se):
    rows, cols = img.shape
    pad = se.shape[0] // 2

    # zero padding (SE가 이미지 경계 밖으로 나가지 않게, 상하좌우 모두)
    padded = np.zeros((rows + pad * 2, cols + pad * 2), dtype=int)
    padded[pad:pad + rows, pad:pad + cols] = img

    result = np.zeros_like(img)
    for r in range(rows):
        for c in range(cols):
            region = padded[r:r + se.shape[0], c:c + se.shape[1]]
            # SE와 하나라도 겹치면(hit) 1
            if np.any(region & se):
                result[r, c] = 1
    return result


def erosion(img, se):
    rows, cols = img.shape
    pad = se.shape[0] // 2

    # zero padding
    padded = np.zeros((rows + pad * 2, cols + pad * 2), dtype=int)
    padded[pad:pad + rows, pad:pad + cols] = img

    result = np.zeros_like(img)
    for r in range(rows):
        for c in range(cols):
            region = padded[r:r + se.shape[0], c:c + se.shape[1]]
            # SE가 완전히 들어맞아야(fit) 1
            if np.array_equal(region & se, se):
                result[r, c] = 1
    return result


print_matrix("original", image)
print_matrix("dilation", dilation(image, SE))
print_matrix("erosion", erosion(image, SE))
