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
print(f"Using device: {DEVICE}")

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
        print(f"[!] Error: {weight_path} not found.")
        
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
        batch_size = 40 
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

def get_dynamic_top_k(shap_values_for_predicted_class, max_k_to_analyze=10):
    positive_shap_indices = np.where(shap_values_for_predicted_class > 0)[0]
    if len(positive_shap_indices) == 0:
        return 1

    positive_shap_values = shap_values_for_predicted_class[positive_shap_indices]
    sorted_positive_values = sorted(positive_shap_values, reverse=True)
    
    if len(sorted_positive_values) <= 1:
        return 1

    k_gap = 1
    values_to_compare_gap = sorted_positive_values[:max_k_to_analyze]
    if len(values_to_compare_gap) > 1:
        drops = [values_to_compare_gap[i] - values_to_compare_gap[i+1] for i in range(len(values_to_compare_gap) - 1)]
        if drops:
            k_gap = np.argmax(drops) + 1

    k_constraint = 1
    total_positive_shap = np.sum(sorted_positive_values)
    if total_positive_shap > 0:
        cumulative_sum = 0
        k_constraint_found = False
        values_to_compare_constraint = sorted_positive_values[:max_k_to_analyze]
        
        for k_index, val in enumerate(values_to_compare_constraint):
            cumulative_sum += val
            if cumulative_sum > (0.5 * total_positive_shap):
                k_constraint = k_index + 1
                k_constraint_found = True
                break
        if not k_constraint_found:
            k_constraint = len(values_to_compare_constraint) if values_to_compare_constraint else 1

    return max(k_gap, k_constraint)

datasets_list = ['catanddog', 'mnist', 'cifar10']
models_list = ['vgg16', 'resnet50', 'vit']

print("="*75)
print(" EVALUATING DYNAMIC TOP-K CORE FEATURES USAGE TREND")
print("="*75)

random.seed(42)

all_k_results = []

for d_name in datasets_list:
    test_data, num_classes = get_test_dataset(d_name)
    sample_indices = random.sample(range(len(test_data)), NUM_SAMPLES_TO_TEST)
    
    for m_name in models_list:
        weight_path = WEIGHT_PATHS[(d_name, m_name)]
        model = load_model(m_name, num_classes, weight_path)
        
        success_count = 0
        
        print(f"\n>>> Dataset: [{d_name.upper()}] | Model: [{m_name.upper()}]")
        
        for idx in tqdm(sample_indices, desc="Analyzing K", leave=False):
            try:
                image_numpy_0_1 = get_image_and_label(test_data[idx], d_name)
                segments_slic = slic(image_numpy_0_1, n_segments=NUM_SUPERPIXELS, compactness=10, sigma=1, start_label=0)
                num_actual_superpixels = len(np.unique(segments_slic))
                
                predicted_class = get_prediction(model, image_numpy_0_1)
                
                normal_fn = create_normal_wrapper(model, image_numpy_0_1, segments_slic)
                explainer_normal = shap.KernelExplainer(normal_fn, np.zeros((1, num_actual_superpixels)))
                shap_values_normal = explainer_normal.shap_values(np.ones((1, num_actual_superpixels)), nsamples='auto', silent=True)
                
                if isinstance(shap_values_normal, list):
                    shap_vec = shap_values_normal[predicted_class][0]
                else:
                    shap_vec = shap_values_normal[0, :, predicted_class]
                    
                optimal_k = get_dynamic_top_k(shap_vec, max_k_to_analyze=10)
                
                all_k_results.append({
                    "Dataset": d_name.upper(),
                    "Model": m_name.upper(),
                    "Optimal_K": optimal_k
                })
                
                success_count += 1
            except Exception as e:
                continue
                
        print(f" -> Successfully completed {success_count}/{NUM_SAMPLES_TO_TEST} images.")

print("\n" + "="*75)
print(" SHAP EXECUTION COMPLETED! PROCEEDING TO PLOT GRAPHS...")
print("="*75)

df_results = pd.DataFrame(all_k_results)
df_results.to_csv("dynamic_k_trends.csv", index=False)

plt.figure(figsize=(10, 6), dpi=300)
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

ax = sns.boxplot(
    data=df_results, 
    x="Dataset", 
    y="Optimal_K", 
    hue="Model", 
    palette="Set2", 
    linewidth=1.5,
    fliersize=5
)

plt.title("Distribution of Core Superpixels (K) by Dataset and Model", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Dataset", fontsize=12, fontweight='bold')
plt.ylabel("Dynamic Top-K Value", fontsize=12, fontweight='bold')
plt.legend(title="Model Architecture", title_fontsize='11', fontsize='10', loc='upper right')

ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.xaxis.grid(False)
plt.tight_layout()

plt.savefig("Dynamic_K_Boxplot.png", format='png', dpi=300, bbox_inches='tight')
plt.show()

print(">>> Saved data file 'dynamic_k_trends.csv' and plot 'Dynamic_K_Boxplot.png'")