import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, img_as_ubyte
from skimage.metrics import mean_squared_error as calc_mse
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

# 1. 이미지 불러오기
# - cv2.imread()를 이용해 이미지를 읽어옴
# - cv2.IMREAD_GRAYSCALE 옵션을 사용하여 흑백 이미지로 변환
#   (히스토그램 평활화는 일반적으로 grayscale에서 수행)
img_path = 'my_photo.jpg'
img_original = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# 이미지가 정상적으로 불러와졌는지 확인
if img_original is None:
    print("이미지를 불러오지 못했습니다. 파일명과 경로를 확인해주세요.")
    exit()

# 2. HE (Histogram Equalization)
# - 전체 이미지의 히스토그램을 기반으로 밝기 분포를 균일하게 만듦
# - 대비(contrast)를 전역적으로 향상시키는 효과
img_he = cv2.equalizeHist(img_original)


# 3. AHE (Adaptive Histogram Equalization)
# - 이미지를 작은 블록으로 나눈 후 각 블록마다 HE 수행
# - 지역적(local) 대비를 강화하여 세부 디테일을 더 잘 드러냄
# - skimage의 equalize_adapthist 사용
#   → 결과는 float(0~1)이므로 나중에 uint8로 변환 필요

img_ahe_float = exposure.equalize_adapthist(
    img_original,
    kernel_size = 8,   # 블록(타일) 크기 (값이 작을수록 더 세밀한 처리)
    clip_limit = 1.0   # clipping 영향 거의 없게 설정 → AHE처럼 동작
)

# float(0~1) → uint8(0~255)로 변환
img_ahe = img_as_ubyte(img_ahe_float)


# 4. CLAHE (Contrast Limited AHE)
# - AHE의 문제점: 노이즈까지 과하게 증폭됨
# - 이를 해결하기 위해 histogram clipping 적용
# - clipLimit: 히스토그램 값의 최대 제한 (작을수록 제한 강함)
# - tileGridSize: 블록 크기

clahe = cv2.createCLAHE(
    clipLimit = 3.0,        # 일반적으로 3~4 사용 (너무 크면 AHE처럼 됨)
    tileGridSize = (8, 8)   # 블록 크기
)
img_clahe = clahe.apply(img_original)

# 5. 화질 평가 지표 계산 함수 정의
# - MSE  : Mean Squared Error (낮을수록 원본과 유사)
# - PSNR : Peak Signal-to-Noise Ratio (높을수록 좋음)
# - SSIM : Structural Similarity (1에 가까울수록 구조 유사)

def calculate_metrics(original, processed, method_name):
    # MSE 계산
    mse_val = calc_mse(original, processed)

    # PSNR 계산 (data_range=255 → 8bit 이미지 기준)
    psnr_val = calc_psnr(original, processed, data_range=255)

    # SSIM 계산 (구조적 유사성)
    ssim_val = calc_ssim(original, processed, data_range=255)

    # 결과 출력
    print(f"--- {method_name} ---")
    print(f"MSE  : {mse_val:.4f}")
    print(f"PSNR : {psnr_val:.4f} dB")
    print(f"SSIM : {ssim_val:.4f}\n")

    return mse_val, psnr_val, ssim_val


# 지표 계산 실행
print("=== Image Quality Metrics ===\n")
he_metrics    = calculate_metrics(img_original, img_he,    "HE")
ahe_metrics   = calculate_metrics(img_original, img_ahe,   "AHE")
clahe_metrics = calculate_metrics(img_original, img_clahe, "CLAHE")

# 6. 결과 이미지 + 히스토그램 시각화
# - 각 처리 결과를 시각적으로 비교
# - 아래에는 히스토그램을 함께 표시하여 밝기 분포 변화 확인

images = [img_original, img_he, img_ahe, img_clahe]
titles = ['Original', 'HE Output', 'AHE Output', 'CLAHE Output']

plt.figure(figsize=(16, 8))

for i in range(4):
    # (1) 이미지 출력
    plt.subplot(2, 4, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

    # (2) 히스토그램 출력
    plt.subplot(2, 4, i + 5)
    plt.hist(images[i].ravel(),
             bins=256,
             range=(0, 256),
             color='black')

    plt.title(f'{titles[i]} Histogram')
    plt.xlabel('Intensity Value')   # 픽셀 밝기값 (0~255)
    plt.ylabel('Pixel Count')       # 픽셀 개수

plt.suptitle('Image Output & Histogram', fontsize=16, fontweight='bold')
plt.tight_layout()

# 이미지 파일로 저장
plt.savefig('output_histograms.png', dpi=150)
plt.show()

# 7. 평가 지표 비교 그래프 (막대그래프)
# - 각 기법의 성능을 수치적으로 비교
# - HE / AHE / CLAHE 별로 MSE, PSNR, SSIM 비교

methods = ['HE', 'AHE', 'CLAHE']

mse_values  = [he_metrics[0], ahe_metrics[0], clahe_metrics[0]]
psnr_values = [he_metrics[1], ahe_metrics[1], clahe_metrics[1]]
ssim_values = [he_metrics[2], ahe_metrics[2], clahe_metrics[2]]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics_info = [
    ('MSE Comparison', mse_values, 'MSE'),
    ('PSNR Comparison', psnr_values, 'PSNR'),
    ('SSIM Comparison', ssim_values, 'SSIM')
]

for ax, (title, values, ylabel) in zip(axes, metrics_info):
    bars = ax.bar(methods, values)

    ax.set_title(title)
    ax.set_xlabel('Method')
    ax.set_ylabel(ylabel)

    # 각 막대 위에 값 표시
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() * 1.01 if bar.get_height() != 0 else 0.01,
            f'{val:.4f}',
            ha='center',
            va='bottom'
        )

plt.tight_layout()

# 그래프 이미지 저장
plt.savefig('output_metrics.png', dpi=150)
plt.show()