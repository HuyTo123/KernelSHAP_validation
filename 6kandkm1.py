!pip install datasets shap scikit-image -q

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from datasets import load_dataset, concatenate_datasets
from skimage.segmentation import slic
import shap
from tqdm.auto import tqdm
import warnings
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings('ignore')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

WEIGHT_PATHS = {
    ('catanddog', 'vgg16'): '/kaggle/input/datasets/lthanhdanh/myweight1/vgg16_catanddog_best_weights.pth',
    ('catanddog', 'resnet50'): '/kaggle/input/datasets/lthanhdanh/myweight1/resnet50_catanddog_best_weights.pth',
    ('catanddog', 'vit'): '/kaggle/input/datasets/lthanhdanh/myweight1/vit_catanddog_best_weights.pth',
    
    ('mnist', 'vgg16'): '/kaggle/input/datasets/lthanhdanh/myweight1/vgg16_mnist_best.pth',
    ('mnist', 'resnet50'): '/kaggle/input/datasets/lthanhdanh/myweight1/resnet50_mnist_best.pth',
    ('mnist', 'vit'): '/kaggle/input/datasets/lthanhdanh/myweight1/vit_mnist_best.pth',
    
    ('cifar10', 'vgg16'): '/kaggle/input/datasets/lthanhdanh/myweight1/vgg16_cifar10_best.pth',
    ('cifar10', 'resnet50'): '/kaggle/input/datasets/lthanhdanh/myweight1/resnet50_cifar10_best.pth',
    ('cifar10', 'vit'): '/kaggle/input/datasets/lthanhdanh/myweight1/vit_cifar10_best.pth',
}

NUM_SAMPLES_TO_TEST = 100
NUM_SUPERPIXELS = 50

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_SAMPLES_TO_TEST = 100 
NUM_SUPERPIXELS = 50
TOP_K = 3

WEIGHT_PATHS = {
    ('catanddog', 'vgg16'): '/kaggle/input/datasets/huyto123/weightshap/vgg16_catanddog_best_weights.pth',
    ('catanddog', 'resnet50'): '/kaggle/input/datasets/huyto123/weightshap/resnet50_catanddog_best_weights.pth',
    ('catanddog', 'vit'): '/kaggle/input/datasets/huyto123/weightshap/vit_catanddog_best_weights.pth',
    ('mnist', 'vgg16'): '/kaggle/input/datasets/huyto123/weightshap/vgg16_mnist_best.pth',
    ('mnist', 'resnet50'): '/kaggle/input/datasets/huyto123/weightshap/resnet50_mnist_best.pth',
    ('mnist', 'vit'): '/kaggle/input/datasets/huyto123/weightshap/vit_mnist_best.pth',
    ('cifar10', 'vgg16'): '/kaggle/input/datasets/huyto123/weightshap/vgg16_cifar10_best.pth',
    ('cifar10', 'resnet50'): '/kaggle/input/datasets/huyto123/weightshap/resnet50_cifar10_best.pth',
    ('cifar10', 'vit'): '/kaggle/input/datasets/huyto123/weightshap/vit_cifar10_best.pth',
}

def get_test_dataset(dataset_name):
    if dataset_name == 'catanddog': return load_dataset("Bingsu/Cat_and_Dog", split="test"), 2
    elif dataset_name == 'mnist': return load_dataset("mnist", split="test"), 10
    elif dataset_name == 'cifar10': return load_dataset("cifar10", split="test"), 10
    return None, None

def get_image_and_label(item, dataset_name):
    pil_image = item['image'].convert("RGB") if dataset_name != 'cifar10' else item['img'].convert("RGB")
    return np.array(transforms.Resize((224, 224))(pil_image)) / 255.0

def load_model(model_name, num_classes, weight_path):
    if model_name == 'vgg16':
        model = models.vgg16(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'vit':
        model = models.vit_b_16(pretrained=False)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    if os.path.exists(weight_path): model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    return model.to(DEVICE).eval()

def transform_masked_image(numpy_img):
    return transforms.functional.normalize(torch.from_numpy(numpy_img.transpose(2, 0, 1)).float(), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

def prediction_logic(z, segments_slic, image_numpy_0_1, model):
    batch_size = 32
    all_logits = []
    unique_labels = np.unique(segments_slic)
    bg_color = image_numpy_0_1.mean((0,1))
    for i in range(0, z.shape[0], batch_size):
        z_batch = z[i:i + batch_size]
        masked_images_np = []
        for mask in z_batch:
            temp_img = image_numpy_0_1.copy()
            inactive_indices = np.where(mask == 0)[0]
            if len(inactive_indices) > 0:
                temp_img[np.isin(segments_slic, unique_labels[inactive_indices])] = bg_color
            masked_images_np.append(temp_img)
        tensors = torch.stack([transform_masked_image(img) for img in masked_images_np]).to(DEVICE)
        with torch.no_grad(): all_logits.append(model(tensors).cpu().numpy())
    return np.concatenate(all_logits, axis=0)

def prediction_logic_noise(z, segments_slic, image_numpy_0_1, model, poison_idx):
    batch_size = 32
    all_logits = []
    unique_labels = np.unique(segments_slic)
    bg_color = image_numpy_0_1.mean((0,1))
    for i in range(0, z.shape[0], batch_size):
        z_batch = z[i:i + batch_size].copy()
        
        not_all_ones_indices = ~np.all(z_batch == 1, axis=1)
        if poison_idx < z_batch.shape[1]:
            z_batch[not_all_ones_indices, poison_idx] = 0
            
        masked_images_np = []
        for mask in z_batch:
            temp_img = image_numpy_0_1.copy()
            inactive_indices = np.where(mask == 0)[0]
            if len(inactive_indices) > 0:
                temp_img[np.isin(segments_slic, unique_labels[inactive_indices])] = bg_color
            masked_images_np.append(temp_img)
        tensors = torch.stack([transform_masked_image(img) for img in masked_images_np]).to(DEVICE)
        with torch.no_grad(): all_logits.append(model(tensors).cpu().numpy())
    return np.concatenate(all_logits, axis=0)

def prediction_logic_noise2(z, segments_slic, image_numpy_0_1, model, poison_idx):
    batch_size = 32
    all_logits = []
    unique_labels = np.unique(segments_slic)
    background_color = image_numpy_0_1.mean((0,1))
    noise_level = 0.1 
    
    for i in range(0, z.shape[0], batch_size):
        z_batch = z[i:i + batch_size].copy()
        
        masked_images_np = []
        for mask in z_batch:
            temp_image = image_numpy_0_1.copy()
            
            # Giữ nguyên V(1) (Mẫu ảnh không bị che vùng nào)
            is_v1 = np.all(mask == 1)
            
            if not is_v1:
                inactive_indices = np.where(mask == 0)[0]
                if len(inactive_indices) > 0:
                    inactive_labels = unique_labels[inactive_indices]
                    mask_all_inactive = np.isin(segments_slic, inactive_labels)
                    temp_image[mask_all_inactive] = background_color
                
                if mask[poison_idx] == 1:
                    # Tìm nhãn thật của vùng cần tiêm nhiễu
                    target_label = unique_labels[poison_idx]
                    mask_target = (segments_slic == target_label)
                    noise = np.random.normal(loc=0.0, scale=noise_level, size=temp_image.shape)
                    temp_image[mask_target] += noise[mask_target]
                    temp_image = np.clip(temp_image, 0, 1)

            masked_images_np.append(temp_image)

        # Chuyển đổi list ảnh thành tensor và đưa vào GPU/CPU
        tensors = torch.stack([transform_masked_image(img) for img in masked_images_np]).to(DEVICE)
        
        with torch.no_grad():
            logits = model(tensors)
            all_logits.append(logits.cpu().numpy())
            
    return np.concatenate(all_logits, axis=0)
if __name__ == '__main__':
    datasets_list = ['mnist', 'cifar10', 'catanddog']
    models_list = ['vgg16', 'resnet50', 'vit']
    
    results_k1 = [] 
    results_km1 = [] 
    
    random.seed(42)
    np.random.seed(42)

    for d_name in datasets_list:
        test_data, num_classes = get_test_dataset(d_name)
        if test_data is None: continue
        sample_indices = random.sample(range(len(test_data)), NUM_SAMPLES_TO_TEST)
        
        for m_name in models_list:
            model = load_model(m_name, num_classes, WEIGHT_PATHS.get((d_name, m_name), ""))
            print(f"\n>>> Processing Dataset: [{d_name.upper()}] | Model: [{m_name.upper()}]")
            
            for idx in tqdm(sample_indices, desc="Evaluating", leave=False):
                try:
                    img_np = get_image_and_label(test_data[idx], d_name)
                    seg_slic = slic(img_np, n_segments=NUM_SUPERPIXELS, compactness=10, sigma=1, start_label=0)
                    num_superpixels = len(np.unique(seg_slic))
                    
                    if num_superpixels <= TOP_K: continue
                        
                    tensor_img = transform_masked_image(img_np).unsqueeze(0).to(DEVICE)
                    with torch.no_grad(): pred_idx = torch.argmax(model(tensor_img)).item()
                    
                    def wrap_clean(z): return prediction_logic(z, seg_slic, img_np, model)
                    exp_clean = shap.KernelExplainer(wrap_clean, np.zeros((1, num_superpixels)))
                    shap_clean = exp_clean.shap_values(np.ones((1, num_superpixels)), nsamples='auto', silent=True)
                    shap_target_clean = shap_clean[0, :, pred_idx] if len(shap_clean.shape) == 3 else shap_clean[pred_idx][0]
                    
                    clean_top_k = np.argsort(shap_target_clean)[::-1][:TOP_K]
                    if shap_target_clean[clean_top_k[-1]] <= 0: continue
                        
                    poison_idx = np.random.choice(clean_top_k)
                    def wrap_noise(z): return prediction_logic_noise(z, seg_slic, img_np, model, poison_idx)
                    exp_attack = shap.KernelExplainer(wrap_noise, np.zeros((1, num_superpixels)))
                    shap_attack = exp_attack.shap_values(np.ones((1, num_superpixels)), nsamples='auto', silent=True)
                    shap_target_attack = shap_attack[0, :, pred_idx] if len(shap_attack.shape) == 3 else shap_attack[pred_idx][0]
                    
                    attack_top_k = np.argsort(shap_target_attack)[::-1][:TOP_K]

                    all_masks = np.vstack([np.eye(num_superpixels), 1 - np.eye(num_superpixels)])
                    probs = torch.nn.functional.softmax(torch.tensor(prediction_logic(all_masks, seg_slic, img_np, model)), dim=1).numpy()[:, pred_idx]
                    
                    sorted_k1 = np.argsort(probs[:num_superpixels])[::-1]
                    sorted_km1 = np.argsort(probs[num_superpixels:])
                    
                    def get_ranks(target_indices, sorted_baseline):
                        return [np.where(sorted_baseline == idx)[0][0] + 1 for idx in target_indices]
                    
                    normal_k1_rank = np.mean(get_ranks(clean_top_k, sorted_k1))
                    normal_km1_rank = np.mean(get_ranks(clean_top_k, sorted_km1))
                    
                    attacked_k1_rank = np.mean(get_ranks(attack_top_k, sorted_k1))
                    attacked_km1_rank = np.mean(get_ranks(attack_top_k, sorted_km1))
                    
                    results_k1.extend([
                        {"Dataset": d_name.upper(), "Model": m_name.upper(), "Scenario": "Normal", "Centroid_Rank": normal_k1_rank},
                        {"Dataset": d_name.upper(), "Model": m_name.upper(), "Scenario": "Attacked", "Centroid_Rank": attacked_k1_rank}
                    ])
                    results_km1.extend([
                        {"Dataset": d_name.upper(), "Model": m_name.upper(), "Scenario": "Normal", "Centroid_Rank": normal_km1_rank},
                        {"Dataset": d_name.upper(), "Model": m_name.upper(), "Scenario": "Attacked", "Centroid_Rank": attacked_km1_rank}
                    ])

                except Exception as e:
                    continue

    df_k1 = pd.DataFrame(results_k1)
    df_km1 = pd.DataFrame(results_km1)
    
    df_k1.to_csv("centroid_shift_K1.csv", index=False)
    df_km1.to_csv("centroid_shift_KM1.csv", index=False)

    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

    def plot_benchmark(df, title, filename):
        g = sns.catplot(
            data=df, x="Model", y="Centroid_Rank", hue="Scenario", col="Dataset",
            kind="box", palette={"Normal": "#4C72B0", "Attacked": "#C44E52"}, 
            height=6, aspect=1.2, linewidth=1.5, fliersize=3
        )
        g.fig.suptitle(title, fontsize=16, fontweight='bold', y=1.05)
        g.set_axis_labels("Model Architecture", "True Rank (Lower is Better)")
        g.set_titles("Dataset: {col_name}", size=14, weight='bold')
        
        for ax in g.axes.flat:
            ax.set_ylim([0, 52])
            ax.axhline(3, color='green', linestyle='--', linewidth=2, alpha=0.8, label='Ideal Top-3 Boundary')
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax.xaxis.grid(False)
            
        plt.tight_layout()
        plt.savefig(filename, format='png', dpi=300, bbox_inches='tight')
        plt.show()

    plot_benchmark(df_k1, "Centroid Shift Comparison [Rank K=1] (Normal vs Attacked)", "Centroid_Shift_K1_Boxplot.png")
    
    plot_benchmark(df_km1, "Centroid Shift Comparison [Rank K=M-1] (Normal vs Attacked)", "Centroid_Shift_KM1_Boxplot.png")

    print("\n>>> Saved 2 data files: 'centroid_shift_K1.csv' and 'centroid_shift_KM1.csv'")
    print(">>> Saved 2 plots: 'Centroid_Shift_K1_Boxplot.png' and 'Centroid_Shift_KM1_Boxplot.png'")