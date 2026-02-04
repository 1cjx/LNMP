import openslide
from PIL import Image

# 尝试打开 ZYP 文件
slide = openslide.OpenSlide("/home/data/cjx/LNMP/Mutils/input/QL/zyp/2025012546--病例40.zyp")

# 获取全切片图像的图像数据并保存为 TIFF 格式
slide_image = slide.read_region((0, 0), 0, slide.dimensions)  # 获取完整图像
slide_image.save("converted_image.tiff", "TIFF")
