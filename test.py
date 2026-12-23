import argparse

import torch
from PIL import Image
from torchvision import transforms
from madnet import MADNet
import matplotlib.pyplot as plt

def test(image_path, weights):
    model = MADNet()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()

    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    lr = transform(img).unsqueeze(0)

    with torch.no_grad():
        sr = model(lr).clamp(-1, 1)

    # Hiển thị ảnh
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Low Resolution')
    plt.imshow(img)

    plt.subplot(1, 2, 2)
    plt.title('Super Resolved')
    plt.imshow(sr.squeeze().permute(1, 2, 0).numpy() * 0.5 + 0.5)
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Chạy MADNet trên một ảnh')
    parser.add_argument('image', help='Đường dẫn ảnh đầu vào')
    parser.add_argument('--weights', default='madnet_epoch_100.pth')
    args = parser.parse_args()
    test(args.image, args.weights)
