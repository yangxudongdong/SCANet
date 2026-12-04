import os
import random
import re
import torchvision.transforms
import torchvision.transforms.functional as ttf
from torch.utils.data import Dataset
from PIL import Image

def sort_images(image):
    # 使用正则表达式提取图片名称中的数字
    match = re.search(r'\d+', image)

    # 如果图片名称中包含数字
    #if match:
    num = int(match.group())
    # else:
    #     # 如果图片名称中不包含数字，则将其视为负无穷大
    #     num = math.inf
    return num

class MyTrainDataSet(Dataset):  # 训练数据集
    def __init__(self, inputPathTrain, targetPathTrain, patch_size=128):
        super(MyTrainDataSet, self).__init__()

        self.inputPath = inputPathTrain
        self.inputImages = os.listdir(inputPathTrain)  # 输入图片路径下的所有文件名列表
        #self.inputImages.sort(key=lambda x: int(x.split('.')[0]))
        self.inputImages.sort(key=sort_images)


        self.targetPath = targetPathTrain
        self.targetImages = os.listdir(targetPathTrain)  # 目标图片路径下的所有文件名列表
        #self.targetImages.sort(key=lambda x: int(x.split('.')[0]))
        self.targetImages.sort(key=sort_images)

        self.ps = patch_size

    def __len__(self):
        return len(self.targetImages)

    def __getitem__(self, index):
        ps = self.ps
        index = index % len(self.targetImages)

        inputImagePath = os.path.join(self.inputPath, self.inputImages[index])  # 图片完整路径
        inputImage = Image.open(inputImagePath).convert('RGB')  # 读取图片


        targetImagePath = os.path.join(self.targetPath, self.targetImages[index])
        targetImage = Image.open(targetImagePath).convert('RGB')


        #inputImage = torchvision.transforms.Resize((224, 224))
        #targetImage = torchvision.transforms.Resize()
        #inputImage = inputImage.resize((224,224))
        #targetImage = targetImage.resize((224,224))

        # w, h = targetImage.size
        # padw = ps - w if w < ps else 0
        # padh = ps - h if h < ps else 0
        #
        # # Reflect Pad in case image is smaller than patch_size
        # if padw != 0 or padh != 0:
        #     inputImage = ttf.pad(inputImage, (0, 0, padw, padh), padding_mode='reflect')
        #     targetImage = ttf.pad(targetImage, (0, 0, padw, padh), padding_mode='reflect')

        inputImage = ttf.to_tensor(inputImage)  # 将图片转为张量
        targetImage = ttf.to_tensor(targetImage)

        hh, ww = targetImage.shape[1], targetImage.shape[2]  # 图片的高和宽

        rr = random.randint(0, hh - ps)  # 随机数： patch 左下角的坐标 (rr, cc)
        cc = random.randint(0, ww - ps)
        # aug = random.randint(0, 8)  # 随机数，对应对图片进行的操作

        input_ = inputImage[:, rr:rr + ps, cc:cc + ps]  # 裁剪 patch ，输入和目标 patch 要对应相同
        target = targetImage[:, rr:rr + ps, cc:cc + ps]

        return input_, target


class MyValueDataSet(Dataset):  # 评估数据集
    def __init__(self, inputPathTrain, targetPathTrain, patch_size=128):
        super(MyValueDataSet, self).__init__()

        self.inputPath = inputPathTrain
        self.inputImages = os.listdir(inputPathTrain)  # 输入图片路径下的所有文件名列表
        #self.inputImages.sort(key=lambda x: int(x.split('.')[0]))
        self.inputImages.sort(key=sort_images)

        self.targetPath = targetPathTrain
        self.targetImages = os.listdir(targetPathTrain)  # 目标图片路径下的所有文件名列表
        #self.targetImages.sort(key=lambda x: int(x.split('.')[0]))
        self.targetImages.sort(key=sort_images)

        self.ps = patch_size

    def __len__(self):
        return len(self.targetImages)

    def __getitem__(self, index):
        ps = self.ps
        index = index % len(self.targetImages)

        inputImagePath = os.path.join(self.inputPath, self.inputImages[index])  # 图片完整路径
        inputImage = Image.open(inputImagePath).convert('RGB')  # 读取图片,灰度图

        targetImagePath = os.path.join(self.targetPath, self.targetImages[index])
        targetImage = Image.open(targetImagePath).convert('RGB')

        #inputImage = inputImage.resize((224, 224))
        #targetImage = targetImage.resize((224, 224))

        inputImage = ttf.center_crop(inputImage, (ps, ps))
        targetImage = ttf.center_crop(targetImage, (ps, ps))

        input_ = ttf.to_tensor(inputImage)  # 将图片转为张量
        target = ttf.to_tensor(targetImage)

        return input_, target


class MyTestDataSet(Dataset):  # 测试数据集
    def __init__(self, inputPathTest):
        super(MyTestDataSet, self).__init__()

        self.inputPath = inputPathTest
        self.inputImages = os.listdir(inputPathTest)  # 输入图片路径下的所有文件名列表
        #self.inputImages.sort(key=lambda x: int(x.split('.')[0]))
        self.inputImages.sort(key=sort_images)

    def __len__(self):
        return len(self.inputImages)  # 路径里的图片数量

    def __getitem__(self, index):
        index = index % len(self.inputImages)

        inputImagePath = os.path.join(self.inputPath, self.inputImages[index])  # 图片完整路径
        inputImage = Image.open(inputImagePath).convert('RGB')  # 读取图片

        input_ = ttf.to_tensor(inputImage)  # 将图片转为张量

        return input_

