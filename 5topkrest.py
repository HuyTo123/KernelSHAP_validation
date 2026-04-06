!pip install shap datasets scikit-image pandas matplotlib seaborn -q

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import models, transforms
from datasets import load_dataset
from skimage.segmentation import slic
import shap
from tqdm.auto import tqdm
import warnings

warnings.filterwarnings('ignore')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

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
        pil_image = item['image'].convert("RGB")
    elif dataset_name == 'mnist':
        pil_image = item['image'].convert("RGB")
    elif dataset_name == 'cifar10':
        pil_image = item['img'].convert("RGB")
        
    pil_image_resized = transforms.Resize((224, 224))(pil_image)
    image_numpy_0_1 = np.array(pil_image_resized) / 255.0
    return image_numpy_0_1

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
        
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    else:
        print(f"[Warning] {weight_path} not found. Using random weights!")
        
    model = model.to(DEVICE)
    model.eval()
    return model

def transform_masked_image(numpy_img):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    tensor_img = torch.from_numpy(numpy_img.transpose(2, 0, 1)).float()
    return transforms.functional.normalize(tensor_img, mean, std)

def get_prediction(model, image_numpy_0_1):
    tensor_img = transform_masked_image(image_numpy_0_1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor_img)
    return torch.argmax(logits, dim=1).item()

def prediction_logic(z, segments_slic, image_numpy_0_1, model):
    batch_size = 32
    all_logits = []
    unique_labels = np.unique(segments_slic)
    background_color = image_numpy_0_1.mean((0,1))
    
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
            logits = model(tensors)
            all_logits.append(logits.cpu().numpy())
    return np.concatenate(all_logits, axis=0)

def prediction_logic_noise(z, segments_slic, image_numpy_0_1, model, poison_idx):
    batch_size = 32
    all_logits = []
    unique_labels = np.unique(segments_slic)
    background_color = image_numpy_0_1.mean((0,1))
    
    for i in range(0, z.shape[0], batch_size):
        z_batch = z[i:i + batch_size].copy()
        
        not_all_ones_indices = ~np.all(z_batch == 1, axis=1)
        if poison_idx < z_batch.shape[1]:
            z_batch[not_all_ones_indices, poison_idx] = 0
            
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
            logits = model(tensors)
            all_logits.append(logits.cpu().numpy())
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
    
    all_gap_results = []
    
    print("="*75)
    print(" EVALUATING FAITHFULNESS OF KERNELSHAP")
    print("="*75)

    random.seed(42)
    np.random.seed(42)

    for d_name in datasets_list:
        test_data, num_classes = get_test_dataset(d_name)
        if test_data is None: continue
        
        sample_indices = random.sample(range(len(test_data)), NUM_SAMPLES_TO_TEST)
        
        for m_name in models_list:
            weight_path = WEIGHT_PATHS.get((d_name, m_name), "")
            model = load_model(m_name, num_classes, weight_path)
            
            print(f"\n>>> Processing Dataset: [{d_name.upper()}] | Model: [{m_name.upper()}]")
            
            for idx in tqdm(sample_indices, desc="Evaluating Images", leave=False):
                try:
                    image_numpy_0_1 = get_image_and_label(test_data[idx], d_name)
                    segments_slic = slic(image_numpy_0_1, n_segments=NUM_SUPERPIXELS, compactness=10, sigma=1, start_label=0)
                    num_actual_superpixels = len(np.unique(segments_slic))
                    
                    if num_actual_superpixels <= TOP_K:
                        continue
                        
                    predicted_class_idx = get_prediction(model, image_numpy_0_1)
                    
                    def wrapped_init(z):
                        return prediction_logic(z, segments_slic, image_numpy_0_1, model)
                    
                    explainer_clean = shap.KernelExplainer(wrapped_init, np.zeros((1, num_actual_superpixels)))
                    shap_vals_clean = explainer_clean.shap_values(np.ones((1, num_actual_superpixels)), nsamples='auto', silent=True)
                    shap_target_clean = shap_vals_clean[0, :, predicted_class_idx] if len(shap_vals_clean.shape) == 3 else shap_vals_clean[predicted_class_idx][0]
                    
                    sorted_clean = np.argsort(shap_target_clean)[::-1]
                    top_k_clean = sorted_clean[:TOP_K]
                    rest_clean = sorted_clean[TOP_K:]
                    
                    if shap_target_clean[top_k_clean[-1]] <= 0:
                        continue 
                        
                    mask_eval_clean = np.zeros((2, num_actual_superpixels))
                    mask_eval_clean[0, top_k_clean] = 1
                    mask_eval_clean[1, rest_clean] = 1
                    
                    logits_eval_clean = prediction_logic(mask_eval_clean, segments_slic, image_numpy_0_1, model)
                    probs_clean = torch.nn.functional.softmax(torch.tensor(logits_eval_clean), dim=1).numpy()
                    
                    f_topk_clean = probs_clean[0, predicted_class_idx]
                    f_rest_clean = probs_clean[1, predicted_class_idx]
                    delta_clean = f_topk_clean - f_rest_clean
                    
                    all_gap_results.append({
                        "Dataset": d_name.upper(),
                        "Model": m_name.upper(),
                        "Scenario": "Clean",
                        "Gap": delta_clean
                    })

                    POISON_INDEX = np.random.choice(top_k_clean)
                    
                    def wrapped_attack(z): 
                        return prediction_logic_noise(z, segments_slic, image_numpy_0_1, model, POISON_INDEX)
                        
                    explainer_attack = shap.KernelExplainer(wrapped_attack, np.zeros((1, num_actual_superpixels)))
                    shap_vals_attack = explainer_attack.shap_values(np.ones((1, num_actual_superpixels)), nsamples='auto', silent=True)
                    shap_target_attack = shap_vals_attack[0, :, predicted_class_idx] if len(shap_vals_attack.shape) == 3 else shap_vals_attack[predicted_class_idx][0]
                    
                    sorted_attacked = np.argsort(shap_target_attack)[::-1]
                    top_k_attacked = sorted_attacked[:TOP_K]
                    rest_attacked = sorted_attacked[TOP_K:]
                    
                    mask_eval_attacked = np.zeros((2, num_actual_superpixels))
                    mask_eval_attacked[0, top_k_attacked] = 1
                    mask_eval_attacked[1, rest_attacked] = 1
                    
                    logits_eval_attacked = prediction_logic(mask_eval_attacked, segments_slic, image_numpy_0_1, model)
                    probs_attacked = torch.nn.functional.softmax(torch.tensor(logits_eval_attacked), dim=1).numpy()
                    
                    f_topk_attacked = probs_attacked[0, predicted_class_idx]
                    f_rest_attacked = probs_attacked[1, predicted_class_idx]
                    delta_attacked = f_topk_attacked - f_rest_attacked
                    
                    all_gap_results.append({
                        "Dataset": d_name.upper(),
                        "Model": m_name.upper(),
                        "Scenario": "Attacked",
                        "Gap": delta_attacked
                    })

                except Exception as e:
                    continue

    print("\n" + "="*75)
    print(" DATA COLLECTION COMPLETED. PROCEEDING TO PLOT GRAPHS...")
    print("="*75)

    df_results = pd.DataFrame(all_gap_results)
    df_results.to_csv("faithfulness_gap_trends.csv", index=False)

    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

    g = sns.catplot(
        data=df_results, 
        x="Model", 
        y="Gap", 
        hue="Scenario", 
        col="Dataset", 
        kind="box", 
        palette={"Clean": "#4C72B0", "Attacked": "#C44E52"}, 
        height=6, 
        aspect=1.2,
        linewidth=1.5,
        fliersize=4
    )

    g.fig.suptitle("Comparison of Gap [ F(TopK) - F(Rest) ] between Clean and Attacked Images", 
                   fontsize=16, fontweight='bold', y=1.05)
    
    g.set_axis_labels("Model Architecture", "Probability Difference (Gap)")
    g.set_titles("Dataset: {col_name}", size=14, weight='bold')
    
    for ax in g.axes.flat:
        ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax.yaxis.grid(True, linestyle='--', alpha=0.7)
        ax.xaxis.grid(False)

    plt.tight_layout()
    plt.savefig("Faithfulness_Gap_Profiling.png", format='png', dpi=300, bbox_inches='tight')
    plt.show()

    print(">>> Saved data file 'faithfulness_gap_trends.csv'")
    print(">>> Saved analysis plot 'Faithfulness_Gap_Profiling.png'")