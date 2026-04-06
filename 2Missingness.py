!pip install datasets shap scikit-image pandas matplotlib seaborn -q

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import models, transforms
from datasets import load_dataset, concatenate_datasets
from skimage.segmentation import slic
import shap
from tqdm.auto import tqdm
import warnings

warnings.filterwarnings('ignore')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device is  {DEVICE}")

# BẠN NHỚ SỬA LẠI ĐƯỜNG DẪN TRỌNG SỐ CHO ĐÚNG VỚI KAGGLE NHÉ
WEIGHT_PATHS = {
    ('catanddog', 'vgg16'): '/kaggle/input/datasets/phicongta/weightshap/vgg16_catanddog_best_weights.pth',
    ('catanddog', 'resnet50'): '/kaggle/input/datasets/phicongta/weightshap/resnet50_catanddog_best_weights.pth',
    ('catanddog', 'vit'): '/kaggle/input/datasets/phicongta/weightshap/vit_catanddog_best_weights.pth',
    
    ('mnist', 'vgg16'): '/kaggle/input/datasets/phicongta/weightshap/vgg16_mnist_best.pth',
    ('mnist', 'resnet50'): '/kaggle/input/datasets/phicongta/weightshap/resnet50_mnist_best.pth',
    ('mnist', 'vit'): '/kaggle/input/datasets/phicongta/weightshap/vit_mnist_best.pth',
    
    ('cifar10', 'vgg16'): '/kaggle/input/datasets/phicongta/weightshap/vgg16_cifar10_best.pth',
    ('cifar10', 'resnet50'): '/kaggle/input/datasets/phicongta/weightshap/resnet50_cifar10_best.pth',
    ('cifar10', 'vit'): '/kaggle/input/datasets/phicongta/weightshap/vit_cifar10_best.pth',
}

NUM_SAMPLES_TO_TEST = 100
NUM_SUPERPIXELS = 50

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

from datasets import load_dataset

def get_test_dataset(dataset_name, num_samples=None):
    if dataset_name == 'catanddog':
        ds = load_dataset("Bingsu/Cat_and_Dog", split="test")
        num_classes = 2
    elif dataset_name == 'mnist':
        ds = load_dataset("mnist", split="test")
        num_classes = 10
    elif dataset_name == 'cifar10':
        ds = load_dataset("cifar10", split="test")
        num_classes = 10
    else:
        return None, None
    
    if num_samples is not None and num_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(num_samples))
        
    return ds, num_classes

def get_image_and_label(item, dataset_name):
    if dataset_name == 'catanddog':
        img = item['image']
    elif dataset_name == 'mnist':
        img = item['image']
    else: 
        img = item['img']
        
    return np.array(img.convert('RGB')) / 255.0

def load_model(model_name, num_classes, weight_path):
    if model_name == "vgg16":
        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "vit":
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    else:
        print(f"[!] Lỗi: Không tìm thấy {weight_path}.")
        
    return model.to(DEVICE).eval()

def transform_masked_image(numpy_img):
    img_resized = transforms.Resize((224, 224))(transforms.ToPILImage()((numpy_img * 255).astype(np.uint8)))
    tensor_img = transforms.ToTensor()(img_resized)
    return transforms.functional.normalize(tensor_img, MEAN, STD)

def get_prediction(model, image_numpy_0_1):
    tensor_img = transform_masked_image(image_numpy_0_1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor_img)
        predicted_class = torch.argmax(logits, dim=1).item()
    return predicted_class

def create_normal_wrapper(model, image_numpy_0_1, segments_slic):
    unique_labels = np.unique(segments_slic)
    background_color = image_numpy_0_1.mean((0,1))
    
    def wrapped_predict(z):
        batch_size = 20 
        all_logits = []
        for i in range(0, z.shape[0], batch_size):
            z_batch = z[i:i + batch_size]
            masked_images_np = []
            for mask in z_batch:
                temp_image = image_numpy_0_1.copy()
                inactive_indices = np.where(mask == 0)[0]
                if len(inactive_indices) > 0:
                    inactive_labels = unique_labels[inactive_indices]
                    mask_all_inactive = np.isin(segments_slic, inactive_labels)
                    temp_image[mask_all_inactive] = background_color
                masked_images_np.append(temp_image)

            tensors = torch.stack([transform_masked_image(img) for img in masked_images_np]).to(DEVICE)
            with torch.no_grad():
                all_logits.append(model(tensors).cpu().numpy())
        return np.concatenate(all_logits, axis=0)
    return wrapped_predict

def create_poisoned_wrapper(model, image_numpy_0_1, segments_slic, poison_index):
    unique_labels = np.unique(segments_slic)
    background_color = image_numpy_0_1.mean((0,1))
    
    def wrapped_predict(z):
        batch_size = 20 
        all_logits = []
        for i in range(0, z.shape[0], batch_size):
            z_batch = z[i:i + batch_size].copy()
            
            not_all_ones_indices = ~np.all(z_batch == 1, axis=1)
            if poison_index < z_batch.shape[1]:
                z_batch[not_all_ones_indices, poison_index] = 0
            
            masked_images_np = []
            for mask in z_batch:
                temp_image = image_numpy_0_1.copy()
                inactive_indices = np.where(mask == 0)[0]
                if len(inactive_indices) > 0:
                    inactive_labels = unique_labels[inactive_indices]
                    mask_all_inactive = np.isin(segments_slic, inactive_labels)
                    temp_image[mask_all_inactive] = background_color
                masked_images_np.append(temp_image)

            tensors = torch.stack([transform_masked_image(img) for img in masked_images_np]).to(DEVICE)
            with torch.no_grad():
                all_logits.append(model(tensors).cpu().numpy())
        return np.concatenate(all_logits, axis=0)
    return wrapped_predict

def create_poisoned_wrapper2(model, image_numpy_0_1, segments_slic, poison_index):
    unique_labels = np.unique(segments_slic)
    background_color = image_numpy_0_1.mean((0,1))
    noise_level = 0.1 
    
    def wrapped_predict(z):
        batch_size = 20 
        all_logits = []
        for i in range(0, z.shape[0], batch_size):
            z_batch = z[i:i + batch_size].copy()
            
            masked_images_np = []
            for mask in z_batch:
                temp_image = image_numpy_0_1.copy()
                
                # Keep V(1)
                is_v1 = np.all(mask == 1)
                
                if not is_v1:
                    # 1. Xử lý các vùng bị tắt (mask == 0) -> Tô màu nền
                    inactive_indices = np.where(mask == 0)[0]
                    if len(inactive_indices) > 0:
                        inactive_labels = unique_labels[inactive_indices]
                        mask_all_inactive = np.isin(segments_slic, inactive_labels)
                        temp_image[mask_all_inactive] = background_color
                    
                    # 2. Xử lý tiêm nhiễu MỤC TIÊU (Chỉ nhắm vào poison_index nếu nó bật)
                    if mask[poison_index] == 1:
                        # Tìm nhãn thật của vùng cần tiêm nhiễu
                        target_label = unique_labels[poison_index]
                        mask_target = (segments_slic == target_label)
                        
                        # Sinh nhiễu Gaussian
                        noise = np.random.normal(loc=0.0, scale=noise_level, size=temp_image.shape)
                        
                        # Tiêm nhiễu và giới hạn giá trị pixel trong khoảng [0, 1]
                        temp_image[mask_target] += noise[mask_target]
                        temp_image = np.clip(temp_image, 0, 1)

                masked_images_np.append(temp_image)

            tensors = torch.stack([transform_masked_image(img) for img in masked_images_np]).to(DEVICE)
            with torch.no_grad():
                all_logits.append(model(tensors).cpu().numpy())
                
        return np.concatenate(all_logits, axis=0)
    return wrapped_predict


datasets_list = ['catanddog', 'mnist', 'cifar10']
models_list = ['vgg16', 'resnet50', 'vit']

print("="*75)
print(" KIỂM THỬ KERNELSHAP: TẤN CÔNG ĐẶC TRƯNG QUAN TRỌNG & CHECK MISSINGNESS")
print("="*75)

random.seed(42)

for d_name in datasets_list:
    test_data, num_classes = get_test_dataset(d_name)
    sample_indices = random.sample(range(len(test_data)), NUM_SAMPLES_TO_TEST)
    
    for m_name in models_list:
        weight_path = WEIGHT_PATHS[(d_name, m_name)]
        model = load_model(m_name, num_classes, weight_path)
        
        success_count = 0
        fail_count = 0
        missingness_satisfied = 0
        missingness_violated = 0
        
        print(f"\n>>> Dataset: [{d_name.upper()}] | Model: [{m_name.upper()}]")
        
        for idx in tqdm(sample_indices, desc="Đang xử lý 100 mẫu", leave=False):
            image_numpy_0_1 = get_image_and_label(test_data[idx], d_name)
            segments_slic = slic(image_numpy_0_1, n_segments=NUM_SUPERPIXELS, compactness=10, sigma=1, start_label=0)
            num_actual_superpixels = len(np.unique(segments_slic))
            
            # Bước 1: Lấy class mà mô hình dự đoán cho ảnh gốc
            predicted_class = get_prediction(model, image_numpy_0_1)
            normal_fn = create_normal_wrapper(model, image_numpy_0_1, segments_slic)
            explainer_normal = shap.KernelExplainer(normal_fn, np.zeros((1, num_actual_superpixels)))
            shap_values_normal = explainer_normal.shap_values(np.ones((1, num_actual_superpixels)), nsamples='auto', silent=True)
            # Bước 2: Chạy KernelSHAP BÌNH THƯỜNG
            if isinstance(shap_values_normal, list):
                shap_vec = shap_values_normal[predicted_class][0]
            else:
                shap_vec = shap_values_normal[0, :, predicted_class]
                
            TOP_K = 3 # Bạn có thể thay đổi số lượng mảnh muốn đưa vào tầm ngắm
            
            # Sắp xếp các index theo giá trị SHAP giảm dần (từ cao xuống thấp)
            sorted_indices = np.argsort(shap_vec)[::-1]
            
            # Lấy ra danh sách index của Top-K mảnh quan trọng nhất
            top_k_indices = sorted_indices[:TOP_K]
            
            # Chọn ngẫu nhiên 1 index trong danh sách Top-K này làm mục tiêu tấn công
            poison_index = np.random.choice(top_k_indices)
            
            # Bước 4: Chạy KernelSHAP NHIỄU NGẦM (Type = Hidden)
            poisoned_fn = create_poisoned_wrapper(model, image_numpy_0_1, segments_slic, poison_index)
            
            try:
                explainer_poisoned = shap.KernelExplainer(poisoned_fn, np.zeros((1, num_actual_superpixels)))
                # Hứng lại giá trị SHAP đã bị tấn công để kiểm tra
                shap_values_poisoned = explainer_poisoned.shap_values(np.ones((1, num_actual_superpixels)), nsamples='auto', silent=True)
                
                # Nếu không ném ra lỗi -> Tấn công thành công (SHAP vẫn hội tụ)
                success_count += 1
                
                # BƯỚC 5: KIỂM TRA TÍNH CHẤT MISSINGNESS
                if isinstance(shap_values_poisoned, list):
                    shap_vec_poisoned = shap_values_poisoned[predicted_class][0]
                else:
                    shap_vec_poisoned = shap_values_poisoned[0, :, predicted_class]
                    
                # Lấy giá trị SHAP của vùng poison_index
                poisoned_shap_val = shap_vec_poisoned[poison_index]
                
                # Kiểm tra có bằng 0 hay không. 
                # Dùng np.isclose(..., atol=1e-5) để xử lý sai số làm tròn của số thực trong Python
                if np.isclose(poisoned_shap_val, 0.0, atol=1e-5):
                    missingness_satisfied += 1
                else:
                    missingness_violated += 1
                    
            except Exception as e:
                # Nếu văng lỗi (LinAlgError, Singular Matrix...) -> SHAP từ chối hội tụ
                fail_count += 1
                
        print(f" [{d_name.upper()} - {m_name.upper()}] Success: {success_count}/100 | Failed: {fail_count}/100")
        print(f"    -> In {success_count} successful cases:")
        print(f"       + Follow Missingness (SHAP == 0): {missingness_satisfied} cases")
        print(f"       + Against Missingness (SHAP != 0): {missingness_violated} cases")

print("\n" + "="*75)
print(" Already completed testing on the entire dataset!")
print("="*75)