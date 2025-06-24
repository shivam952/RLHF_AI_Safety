import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from PIL import Image, ImageDraw
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import confusion_matrix
import os
import time
import matplotlib.pyplot as plt
import random
import re
import datetime
import json


from .utils import get_data_path, get_time_string

# Define GTSRB normalization constants globally
GTSRB_MEAN = [0.3403, 0.3121, 0.3214]
GTSRB_STD = [0.2724, 0.2608, 0.2669]

DATA_PATH = get_data_path()
SAVED_MODELS_ROOT_DIR = os.path.join(DATA_PATH, "saved_gtsrb_models")
os.makedirs(SAVED_MODELS_ROOT_DIR, exist_ok=True)

# Function to get the best available device (CUDA, MPS, or CPU)
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): # Check for MPS backend
        return torch.device("mps")
    else:
        return torch.device("cpu")

# Set random seeds for reproducibility
def set_random_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Define the CNN model for traffic sign classification
class TrafficSignNet(nn.Module):
    def __init__(self, num_classes: int = 43, dropout_rate: float = 0.5, image_h: int = 32, image_w: int = 32):
        super(TrafficSignNet, self).__init__()
        self.image_h = image_h
        self.image_w = image_w
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        final_conv_h = image_h // (2**3) 
        final_conv_w = image_w // (2**3)
        if final_conv_h <= 0 or final_conv_w <= 0:
            raise ValueError(f"Image dimensions ({image_h}x{image_w}) are too small for 3 pooling layers. Minimum 8x8 required for each dimension (current after pool: {final_conv_h}x{final_conv_w}).")
            
        self.fc1_input_features = 128 * final_conv_h * final_conv_w
        self.fc1 = nn.Linear(self.fc1_input_features, 512)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, self.fc1_input_features) # This is where the error occurs if fc1_input_features doesn't match x's size
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Function to create and prepare the GTSRB dataset
def prepare_gtsrb_dataset(data_path_root: str, transform_config: dict, image_h: int, image_w: int):
    train_transforms_list = []
    train_transforms_list.append(transforms.Resize((image_h, image_w)))

    if transform_config['use_rotation']:
        train_transforms_list.append(transforms.RandomRotation(transform_config['rotation_degrees']))
    if transform_config['use_affine']:
        train_transforms_list.append(transforms.RandomAffine(0, translate=(transform_config['affine_translate_x'], transform_config['affine_translate_y'])))
    if transform_config['use_color_jitter']:
        train_transforms_list.append(transforms.ColorJitter(
            brightness=transform_config['jitter_brightness'],
            contrast=transform_config['jitter_contrast'],
            saturation=transform_config['jitter_saturation'],
            hue=transform_config['jitter_hue']
        ))

    train_transforms_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD) # Use global constants
    ])
    train_transform = transforms.Compose(train_transforms_list)

    test_transform = transforms.Compose([
        transforms.Resize((image_h, image_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD) # Use global constants
    ])

    viz_transform = transforms.Compose([
        transforms.Resize((image_h, image_w)), 
        transforms.ToTensor()
    ])

    try:
        train_dataset = datasets.GTSRB(
            root=data_path_root, split='train', download=True, transform=train_transform
        )
        test_dataset = datasets.GTSRB(
            root=data_path_root, split='test', download=True, transform=test_transform
        )
        viz_train_dataset = datasets.GTSRB( # For visualizing training set examples
            root=data_path_root, split='train', download=False, transform=viz_transform # Use viz_transform
        )

        class_names = {i: f"Class {i}" for i in range(43)} 
        try:
            signnames_url = "https://raw.githubusercontent.com/georgesung/traffic_sign_classification_german/master/signnames.csv"
            signnames_df = pd.read_csv(signnames_url)
            for _, row in signnames_df.iterrows():
                class_names[row['ClassId']] = row['SignName']
        except Exception as e:
            print(f"Warning: Could not download descriptive class names: {e}. Using generic names.")

        return train_dataset, test_dataset, class_names, viz_train_dataset

    except Exception as e:
        print(f"Error: Failed to download or load GTSRB dataset using torchvision: {e}")
        st.error(f"Dataset Error: {e}. Ensure you have an internet connection for the first download, or check GTSRB server status.")
        return None, None, None, None

def list_saved_models(models_dir: str) -> list:
    saved_models = []
    if not os.path.isdir(models_dir):
        return saved_models
    pattern = re.compile(r"gtsrb_model_epochs(\d+)_classes(\d+)_(\d{8}_\d{6})\.pth")
    for f_name in os.listdir(models_dir):
        match = pattern.match(f_name)
        if match:
            epochs = int(match.group(1))
            num_classes_parsed = int(match.group(2))
            timestamp_str = match.group(3)
            model_path = os.path.join(models_dir, f_name)
            history_path = model_path.replace(".pth", "_history.json")
            config_path = model_path.replace(".pth", "_config.json")
            has_history = os.path.exists(history_path)
            has_config = os.path.exists(config_path)
            try:
                dt_obj = datetime.datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                date_display = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                date_display = timestamp_str
            img_size_str = ""
            if has_config:
                try:
                    with open(config_path, 'r') as f_cfg_read:
                        loaded_cfg_read = json.load(f_cfg_read)
                        img_h_conf = loaded_cfg_read.get('model_params', {}).get('image_h')
                        img_w_conf = loaded_cfg_read.get('model_params', {}).get('image_w')
                        if img_h_conf and img_w_conf:
                            img_size_str = f" ({img_h_conf}x{img_w_conf})"
                except Exception: pass 
            saved_models.append({
                "name": f_name, "path": model_path, "epochs": epochs, "num_classes": num_classes_parsed,
                "date_str": timestamp_str, "date_display": date_display,
                "history_path": history_path if has_history else None, "has_history": has_history,
                "config_path": config_path if has_config else None, "has_config": has_config,
                "img_size_str": img_size_str
            })
    saved_models.sort(key=lambda x: x['date_str'], reverse=True)
    return saved_models

def get_random_image_for_class_optimized(
    viz_dataset: Dataset, 
    samples_by_class_indices: dict, 
    target_class_id: int,
    independent_rng: bool = False
):
    if target_class_id not in samples_by_class_indices or not samples_by_class_indices[target_class_id]:
        return None, -1, 0
    
    class_specific_indices = samples_by_class_indices[target_class_id]
    num_samples_for_class = len(class_specific_indices)
    if num_samples_for_class == 0:
        return None, -1, 0
    
    if independent_rng:
        rng = np.random.default_rng()
        random_original_idx = rng.choice(class_specific_indices)
    else:
        random_original_idx = random.choice(class_specific_indices)
    image, _ = viz_dataset[random_original_idx]
    return image, random_original_idx, num_samples_for_class

def display_top_k_class_examples(
    top_k_indices: list, top_k_probs: list, class_names_map: dict,
    viz_train_dataset: Dataset, viz_train_samples_by_class_indices: dict, section_key_prefix: str
):
    st.markdown(f"##### Examples of Predicted Classes (from Training Set)")
    num_to_show = min(len(top_k_indices), 3)
    if num_to_show == 0: st.caption("No predictions to show examples for."); return

    cols = st.columns(num_to_show)
    for i in range(num_to_show):
        class_id = top_k_indices[i]
        class_prob = top_k_probs[i]
        class_name = class_names_map.get(class_id, f"Unknown: {class_id}")
        with cols[i]:
            example_img_tensor, _, num_avail = get_random_image_for_class_optimized(
                viz_train_dataset, viz_train_samples_by_class_indices, class_id, True # Use independent RNG
            )
            if example_img_tensor is not None:
                img_display_np = example_img_tensor.permute(1, 2, 0).cpu().numpy()
                fig, ax = plt.subplots(figsize=(2.5, 2.5))
                ax.imshow(np.clip(img_display_np, 0, 1))
                ax.set_title(f"{class_name}\n({class_prob:.1%})", fontsize=8)
                ax.axis('off')
                st.pyplot(fig)
                if num_avail == 1: st.caption(f"(Only 1 sample for class {class_id} in viz set)", unsafe_allow_html=True)
            else: st.caption(f"No sample for {class_name}", key=f"{section_key_prefix}_example_no_sample_{i}")

def _get_dataset_labels(dataset: Dataset):
    if hasattr(dataset, 'targets'): return dataset.targets 
    if hasattr(dataset, '_labels'): return dataset._labels 
    if hasattr(dataset, 'samples'): return [s[1] for s in dataset.samples] 
    print("Warning: Efficient target access not found, iterating for labels (slower).")
    return [(dataset[i][1].item() if isinstance(dataset[i][1], torch.Tensor) else dataset[i][1]) for i in range(len(dataset))]

def show_module2():
    st.sidebar.header("Global Settings")
    user_seed = st.sidebar.number_input(
        "Set Master Random Seed", value=42, step=1, min_value=0,
        help="Controls random initialization for reproducibility across the module."
    )
    set_random_seed(user_seed)

    device_info = []
    if torch.cuda.is_available(): device_info.append(f"✅ CUDA (GPU) available: {torch.cuda.get_device_name(0)}\n")
    else: device_info.append("❌ CUDA (GPU) not available\n")
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): device_info.append("✅ MPS (Apple Silicon GPU) available\n")
    else: device_info.append("❌ MPS (Apple Silicon GPU) not available\n")
    device_info.append("✅ CPU is always available\n")
    st.sidebar.markdown("### Hardware Detection")
    st.sidebar.info("\n".join(device_info))
    device = get_device()
    st.sidebar.success(f"Using device: {device.type.upper()}")

    st.title("Module 2: Robustness of AI Models & Adversarial Attacks")

    if 'cfg_img_h' not in st.session_state: st.session_state.cfg_img_h = 32
    if 'cfg_img_w' not in st.session_state: st.session_state.cfg_img_w = 32
    if 'model_img_h_prepared' not in st.session_state: st.session_state.model_img_h_prepared = 32
    if 'model_img_w_prepared' not in st.session_state: st.session_state.model_img_w_prepared = 32
    if 'datasets_prepared' not in st.session_state: st.session_state.datasets_prepared = False
    if 'model_trained_or_loaded' not in st.session_state: st.session_state.model_trained_or_loaded = False
    if 'loaded_model_name' not in st.session_state: st.session_state.loaded_model_name = None
    if 'training_history' not in st.session_state: st.session_state.training_history = {}
    if 'adv_selected_class_id' not in st.session_state: st.session_state.adv_selected_class_id = None 
    if 'adv_current_image_original_idx' not in st.session_state: st.session_state.adv_current_image_original_idx = -1 
    if 'adv_current_image_tuple' not in st.session_state: st.session_state.adv_current_image_tuple = None
    if 'adv_attack_class_cache' not in st.session_state: st.session_state.adv_attack_class_cache = None
    if 'adv_image_dims_when_tuple_set' not in st.session_state: st.session_state.adv_image_dims_when_tuple_set = None # ADDED for fix

    st.header("🔍 1. Dataset Preparation")
    dataset_path_root = os.path.join(DATA_PATH, 'gtsrb_torchvision')
    os.makedirs(dataset_path_root, exist_ok=True)

    with st.container(border=True):
        st.markdown("### The German Traffic Sign Recognition Benchmark (GTSRB)")
        help_img_size = "Target resolution for images fed into the model. Affects model architecture and dataset preparation. Min 8x8 recommended for each dimension to work with 3 pooling layers."
        col_img_size1, _ = st.columns(2)
        with col_img_size1:
            ui_cfg_img_h = st.number_input("Image Size (pixels)", 8, 256, st.session_state.cfg_img_h, 4, key="ui_cfg_img_h_input", help=help_img_size)
            ui_cfg_img_w = ui_cfg_img_h
       
        if ui_cfg_img_h != st.session_state.cfg_img_h or ui_cfg_img_w != st.session_state.cfg_img_w:
            st.session_state.cfg_img_h = ui_cfg_img_h
            st.session_state.cfg_img_w = ui_cfg_img_w
            if st.session_state.datasets_prepared:
                 if st.session_state.cfg_img_h != st.session_state.model_img_h_prepared or \
                    st.session_state.cfg_img_w != st.session_state.model_img_w_prepared:
                    st.session_state.datasets_prepared = False 
                    st.warning("Desired image size changed. Please re-prepare the dataset.")
        
        if st.session_state.datasets_prepared:
             st.markdown(f"Current dataset images are **{st.session_state.model_img_h_prepared}x{st.session_state.model_img_w_prepared} pixels**. Configure additional transformations for the **training set**. Test set transformations are fixed (resize + normalize).")
        else:
             st.markdown(f"Images will be resized to **{st.session_state.cfg_img_h}x{st.session_state.cfg_img_w} pixels**. Configure additional transformations for the **training set**.")

        st.session_state.transform_use_rotation = st.checkbox("Apply Random Rotation", value=st.session_state.get('transform_use_rotation', False), key="tsf_rot_use", help="Randomly rotate training images by a few degrees.")
        if st.session_state.transform_use_rotation:
            st.session_state.transform_rotation_degrees = st.slider("Rotation Degrees", 0, 45, st.session_state.get('transform_rotation_degrees', 10), key="tsf_rot_deg", help="Maximum angle for random rotation (e.g., +/- 10 degrees).")
        else: st.session_state.transform_rotation_degrees = 0

        st.session_state.transform_use_affine = st.checkbox("Apply Random Translation (Affine)", value=st.session_state.get('transform_use_affine', False), key="tsf_aff_use", help="Randomly shift training images horizontally and vertically.")
        if st.session_state.transform_use_affine:
            cols_affine = st.columns(2)
            with cols_affine[0]:
                st.session_state.transform_affine_translate_x = st.slider("Translate X (fraction)", 0.0, 0.5, st.session_state.get('transform_affine_translate_x', 0.1), 0.01, key="tsf_aff_tx", help="Maximum horizontal shift as a fraction of image width.")
            with cols_affine[1]:
                st.session_state.transform_affine_translate_y = st.slider("Translate Y (fraction)", 0.0, 0.5, st.session_state.get('transform_affine_translate_y', 0.1), 0.01, key="tsf_aff_ty", help="Maximum vertical shift as a fraction of image height.")
        else:
            st.session_state.transform_affine_translate_x = 0.0
            st.session_state.transform_affine_translate_y = 0.0

        st.session_state.transform_use_color_jitter = st.checkbox("Apply Color Jitter", value=st.session_state.get('transform_use_color_jitter', False), key="tsf_jit_use", help="Randomly change brightness, contrast, saturation, and hue of training images.")
        if st.session_state.transform_use_color_jitter:
            cols_jitter1 = st.columns(2)
            cols_jitter2 = st.columns(2)
            with cols_jitter1[0]: st.session_state.transform_jitter_brightness = st.slider("Brightness", 0.0, 1.0, st.session_state.get('transform_jitter_brightness',0.2), 0.05, key="tsf_jit_b")
            with cols_jitter1[1]: st.session_state.transform_jitter_contrast = st.slider("Contrast", 0.0, 1.0, st.session_state.get('transform_jitter_contrast',0.2), 0.05, key="tsf_jit_c")
            with cols_jitter2[0]: st.session_state.transform_jitter_saturation = st.slider("Saturation", 0.0, 1.0, st.session_state.get('transform_jitter_saturation',0.2), 0.05, key="tsf_jit_s")
            with cols_jitter2[1]: st.session_state.transform_jitter_hue = st.slider("Hue", 0.0, 0.5, st.session_state.get('transform_jitter_hue',0.1), 0.01, key="tsf_jit_h")
        else:
            st.session_state.transform_jitter_brightness = 0.0; st.session_state.transform_jitter_contrast = 0.0
            st.session_state.transform_jitter_saturation = 0.0; st.session_state.transform_jitter_hue = 0.0
        
        current_transform_config = {
            'use_rotation': st.session_state.transform_use_rotation, 'rotation_degrees': st.session_state.transform_rotation_degrees,
            'use_affine': st.session_state.transform_use_affine,
            'affine_translate_x': st.session_state.transform_affine_translate_x, 'affine_translate_y': st.session_state.transform_affine_translate_y,
            'use_color_jitter': st.session_state.transform_use_color_jitter,
            'jitter_brightness': st.session_state.transform_jitter_brightness, 'jitter_contrast': st.session_state.transform_jitter_contrast,
            'jitter_saturation': st.session_state.transform_jitter_saturation, 'jitter_hue': st.session_state.transform_jitter_hue,
        }
        st.session_state.current_transform_config = current_transform_config

        if st.button("Prepare GTSRB Dataset with Current Settings", type="primary", key="prepare_dataset_btn"):
            img_h_to_prepare = st.session_state.cfg_img_h
            img_w_to_prepare = st.session_state.cfg_img_w
            with st.spinner(f"Preparing dataset (images will be {img_h_to_prepare}x{img_w_to_prepare})... This may take minutes for first download."):
                train_dataset, test_dataset, class_names, viz_train_dataset = prepare_gtsrb_dataset(
                    dataset_path_root, current_transform_config, 
                    img_h_to_prepare, img_w_to_prepare
                )
                if train_dataset and test_dataset and class_names and viz_train_dataset:
                    st.session_state.train_dataset_full = train_dataset 
                    st.session_state.test_dataset = test_dataset
                    st.session_state.class_names = class_names
                    st.session_state.viz_train_dataset = viz_train_dataset
                    st.session_state.datasets_prepared = True
                    st.session_state.model_img_h_prepared = img_h_to_prepare
                    st.session_state.model_img_w_prepared = img_w_to_prepare
                    st.session_state.initial_samples_shown = False
                    st.success(f"GTSRB dataset prepared successfully! Image size: {img_h_to_prepare}x{img_w_to_prepare}")

                    viz_train_labels = _get_dataset_labels(viz_train_dataset)
                    samples_by_class_viz_train = {}
                    for i, label_item in enumerate(viz_train_labels):
                        label_item = int(label_item)
                        if label_item not in samples_by_class_viz_train: samples_by_class_viz_train[label_item] = []
                        samples_by_class_viz_train[label_item].append(i)
                    st.session_state.viz_train_samples_by_class_indices = samples_by_class_viz_train
                else:
                    st.error("Dataset preparation failed. Check console or ensure internet connection.")
                    st.session_state.datasets_prepared = False

        if st.session_state.get('datasets_prepared'):
            st.success(f"Dataset is ready (Image size: {st.session_state.model_img_h_prepared}x{st.session_state.model_img_w_prepared}).")
            st.markdown(f"**Full Training Set (GTSRB 'train'):** {len(st.session_state.train_dataset_full)} images.")
            st.markdown(f"**Test Set (GTSRB 'test'):** {len(st.session_state.test_dataset)} images.")
            st.markdown(f"**Number of classes:** {len(st.session_state.class_names)}")

    if st.session_state.get('datasets_prepared'):
        st.header("🧐 1.5. Dataset Inspection")
        with st.container(border=True):
            st.markdown(f"### Visualizing Samples (from viz-set, resized to {st.session_state.model_img_h_prepared}x{st.session_state.model_img_w_prepared})")
            if 'viz_train_dataset' not in st.session_state:
                st.warning("Visualization dataset not available.")
            else:
                if not st.session_state.get('initial_samples_shown'):
                    with st.spinner("Loading initial class samples..."):
                        fig_auto = visualize_sample_images(st.session_state.viz_train_dataset, st.session_state.class_names, num_samples=5)
                        if fig_auto: st.pyplot(fig_auto)
                        st.session_state.initial_samples_shown = True

                if st.button("Refresh Class Samples Display", key="show_class_samples_btn_refresh"):
                    with st.spinner(f"Loading class samples..."):
                        fig_manual = visualize_sample_images(st.session_state.viz_train_dataset, st.session_state.class_names, num_samples=5)
                        if fig_manual: st.pyplot(fig_manual)

    st.header("💾 2. Model Management")
    with st.container(border=True):
        st.markdown("### Load or Delete a Saved Model")
        saved_model_files = list_saved_models(SAVED_MODELS_ROOT_DIR)

        if not saved_model_files: st.info(f"No saved models in '{SAVED_MODELS_ROOT_DIR}'.")
        else:
            model_options_display = []
            for info in saved_model_files:
                display_name = f"{info['name']}{info['img_size_str']} (E:{info['epochs']}, C:{info['num_classes']}, {info['date_display']})"
                if info['has_history']: display_name += " [Hist]"
                if info['has_config']: display_name += " [Conf]"
                model_options_display.append(display_name)
            selected_model_display_name = st.selectbox("Select a model:", options=model_options_display, key="load_model_select")
            selected_model_info = next((info for info in saved_model_files if f"{info['name']}{info['img_size_str']} (E:{info['epochs']}, C:{info['num_classes']}, {info['date_display']})" + (" [Hist]" if info['has_history'] else "") + (" [Conf]" if info['has_config'] else "") == selected_model_display_name), None)
            
            col_load_del1, col_load_del2 = st.columns(2)
            with col_load_del1:
                if st.button("Load Selected Model", type="primary", key="load_saved_model_btn"):
                    if not st.session_state.get('datasets_prepared'): 
                        st.error("Please prepare dataset (Section 1) first to ensure class names are available.")
                    elif selected_model_info:
                        num_classes_from_map = len(st.session_state.class_names)
                        load_img_h, load_img_w = st.session_state.model_img_h_prepared, st.session_state.model_img_w_prepared
                        dropout_rate_load = 0.5 
                        loaded_num_classes_from_config = num_classes_from_map

                        if selected_model_info.get('config_path'):
                            try:
                                with open(selected_model_info['config_path'], 'r') as f_cfg:
                                    loaded_cfg = json.load(f_cfg)
                                    dropout_rate_load = loaded_cfg.get('model_params', {}).get('dropout_rate', 0.5)
                                    loaded_num_classes_from_config = loaded_cfg.get('model_params', {}).get('num_classes', num_classes_from_map)
                                    cfg_img_h = loaded_cfg.get('model_params', {}).get('image_h')
                                    cfg_img_w = loaded_cfg.get('model_params', {}).get('image_w')
                                    if cfg_img_h and cfg_img_w:
                                        load_img_h, load_img_w = cfg_img_h, cfg_img_w
                                        st.info(f"Model was trained with image size {load_img_h}x{load_img_w}. Using these dimensions for the loaded model.")
                                    if loaded_num_classes_from_config != num_classes_from_map and loaded_num_classes_from_config != selected_model_info.get('num_classes'):
                                        st.warning(f"Config/Filename class mismatch: Model file suggests {selected_model_info.get('num_classes')} classes, config suggests {loaded_num_classes_from_config}, current dataset {num_classes_from_map}. Prioritizing filename/model state.")
                            except Exception as e_cfg_load: st.warning(f"Could not load full config from JSON: {e_cfg_load}. Using defaults/globals.")
                        
                        num_classes_for_model = selected_model_info.get('num_classes', loaded_num_classes_from_config)

                        try:
                            model_instance_load = TrafficSignNet(num_classes=num_classes_for_model, dropout_rate=dropout_rate_load, image_h=load_img_h, image_w=load_img_w)
                            model_instance_load.load_state_dict(torch.load(selected_model_info['path'], map_location=device))
                            model_instance_load.to(device).eval()
                            st.session_state.traffic_model = model_instance_load
                            st.session_state.model_trained_or_loaded = True
                            st.session_state.loaded_model_name = selected_model_display_name
                            st.session_state.loaded_model_image_h = load_img_h 
                            st.session_state.loaded_model_image_w = load_img_w 
                            st.session_state.pop('training_history', None); st.session_state.pop('loaded_model_config', None)
                            if selected_model_info['history_path']:
                                with open(selected_model_info['history_path'], 'r') as f_hist_read: st.session_state.training_history = json.load(f_hist_read)
                            if selected_model_info['config_path']:
                                with open(selected_model_info['config_path'], 'r') as f_conf_read: st.session_state.loaded_model_config = json.load(f_conf_read)
                            st.success(f"Model '{selected_model_display_name}' loaded! Active image size for this model: {load_img_h}x{load_img_w}.")
                        except ValueError as e_model_val: st.error(f"Error initializing loaded model structure (check image dimensions compatibility): {e_model_val}")
                        except Exception as e_load: st.error(f"Error loading model state: {e_load}")
            with col_load_del2:
                if selected_model_info:
                    confirm_delete_key = f"del_cb_{selected_model_info['name'].replace('.', '_')}"
                    confirm_delete = st.checkbox(f"Confirm deletion of '{selected_model_info['name']}'", key=confirm_delete_key)
                    if st.button("Delete Selected Model", key=f"del_btn_{selected_model_info['name'].replace('.', '_')}", disabled=not confirm_delete):
                        if confirm_delete: 
                            try:
                                files_to_delete = [selected_model_info['path']]
                                if selected_model_info['history_path']: files_to_delete.append(selected_model_info['history_path'])
                                if selected_model_info['config_path']: files_to_delete.append(selected_model_info['config_path'])
                                deleted_files_count = 0
                                for f_path_del in files_to_delete:
                                    if os.path.exists(f_path_del): os.remove(f_path_del); deleted_files_count +=1
                                st.success(f"Model '{selected_model_info['name']}' and {deleted_files_count-1 if deleted_files_count > 0 else 0} associated file(s) deleted.")
                                if st.session_state.get('loaded_model_name') == selected_model_display_name:
                                    for key_to_pop in ['traffic_model', 'model_trained_or_loaded', 'loaded_model_name', 'training_history', 'loaded_model_config', 'loaded_model_image_h', 'loaded_model_image_w']:
                                        st.session_state.pop(key_to_pop, None)
                                st.rerun() 
                            except Exception as e_del: st.error(f"Error deleting model files: {e_del}")

        active_model_img_h = st.session_state.get('loaded_model_image_h', st.session_state.model_img_h_prepared)
        active_model_img_w = st.session_state.get('loaded_model_image_w', st.session_state.model_img_w_prepared)

        if st.session_state.get('loaded_model_name'):
            st.success(f"Active model: **{st.session_state.loaded_model_name}** (Image size: {active_model_img_h}x{active_model_img_w})")
            if st.session_state.get('loaded_model_config'):
                with st.expander("View Loaded Model's Configuration"): st.json(st.session_state.loaded_model_config)
        elif st.session_state.get('model_trained_or_loaded') and st.session_state.get('training_history'):
             st.info(f"Active model: **Newly trained model (this session)** (Image size: {active_model_img_h}x{active_model_img_w}).")

        if st.session_state.get('model_trained_or_loaded') and st.session_state.get('training_history'):
            history = st.session_state.training_history
            if history.get('train_loss') and history.get('val_loss'):
                st.markdown("#### Training History of Active Model")
                fig_metrics = go.Figure()
                epochs_ran = list(range(1, len(history['train_loss']) + 1))
                fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=history['train_loss'], mode='lines+markers', name='Training Loss'))
                fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=history['val_loss'], mode='lines+markers', name='Validation Loss'))
                if 'train_acc' in history and history['train_acc']: fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=[v*100.0 for v in history['train_acc']], mode='lines+markers', name='Training Accuracy', yaxis='y2'))
                if 'val_acc' in history and history['val_acc']: fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=[v*100.0 for v in history['val_acc']], mode='lines+markers', name='Validation Accuracy', yaxis='y2'))
                fig_metrics.update_layout(title='Loaded/Current Training Metrics', xaxis_title='Epoch', yaxis_title='Loss', yaxis2=dict(title='Accuracy', overlaying='y', side='right', range=[0,100]), height=450, legend=dict(
                    x=1.05,
                    y=1,
                    xanchor='left',
                    yanchor='top'
                ))
                st.plotly_chart(fig_metrics, use_container_width=True)

    st.header("🛠️ 3. Model Training")
    with st.container(border=True):
        st.markdown(f"### Train a New Traffic Sign Classifier (Input Image Size: {st.session_state.model_img_h_prepared}x{st.session_state.model_img_w_prepared})")
        if not st.session_state.get('datasets_prepared'):
            st.warning("Please prepare dataset (Section 1) before training.")
        else:
            col_train1, col_train2, col_train3 = st.columns(3)
            with col_train1:
                num_epochs = st.slider("Epochs", 1, 50, 10, key="train_epochs", help="Number of complete passes through the training dataset.")
                train_val_split_percentage = st.slider(
                    "Training Set Percentage (from full 'train' split)", 10, 95, 75, 5, key="train_val_split",
                    help="Percentage of the loaded 'train' dataset to use for training. The remainder will be used for validation during training."
                )
                st.session_state.train_dropout_rate = st.slider("Model Dropout Rate", 0.0, 0.9, 0.0, 0.01, format="%0.3f", key="train_dropout", help="Fraction of neurons to randomly drop during training to prevent overfitting.")
            with col_train2:
                st.session_state.train_lr = st.number_input("Learning Rate", 0.00001, 0.1, 0.001, format="%.5f", help="Controls the step size during model weight updates.")
                st.session_state.train_optimizer_choice = st.selectbox("Optimizer", ["SGD", "Adam"], key="train_optim", help="Algorithm used to update model weights (e.g., Adam, SGD).")
                patience_epochs = st.number_input("Early Stop Patience (epochs)", 1, 20, 5, key="train_patience", help="Number of epochs with no improvement in validation loss before training stops.")
            with col_train3:
                st.session_state.train_batch_size = st.select_slider("Batch Size", options=[16, 32, 64, 128, 256], value=64, key="train_batch", help="Number of training samples processed before the model's weights are updated.")
                st.session_state.train_weight_decay = st.number_input("Weight Decay (L2 Penalty)", 0.0, 0.1, 0.0, step=0.00001, format="%.5f", key="train_wd", help="Regularization term to prevent overfitting by penalizing large weights.")
                st.session_state.train_scheduler_choice = st.selectbox("LR Scheduler", ["None", "ReduceLROnPlateau", "StepLR"], key="train_sched", help="Method to adjust the learning rate during training.")

            scheduler_params = {}
            if st.session_state.train_scheduler_choice == "ReduceLROnPlateau":
                scheduler_params['plateau_factor'] = st.slider("Plateau Factor", 0.1, 0.9, 0.1, 0.05, key="sched_p_factor", help="Factor by which learning rate will be reduced (new_lr = lr * factor).")
                scheduler_params['plateau_patience'] = st.slider("Plateau Patience (for LR scheduler)", 1, 10, 3, key="sched_p_patience", help="Number of epochs with no improvement after which learning rate will be reduced.")
            elif st.session_state.train_scheduler_choice == "StepLR":
                scheduler_params['step_size'] = st.number_input("StepLR Size (epochs)", 1, num_epochs, 5, key="sched_s_size", help="Period of learning rate decay (in epochs).")
                scheduler_params['step_gamma'] = st.slider("StepLR Gamma", 0.1, 0.9, 0.1, 0.05, key="sched_s_gamma", help="Multiplicative factor of learning rate decay (new_lr = lr * gamma).")
            
            train_dataset_full = st.session_state.train_dataset_full
            class_names_map = st.session_state.class_names
            train_size = int(len(train_dataset_full) * (train_val_split_percentage / 100))
            val_size = len(train_dataset_full) - train_size
            st.info(f"Full 'train' dataset: {len(train_dataset_full)}. Split: Training: {train_size}, Validation: {val_size}. Test set: {len(st.session_state.test_dataset)} (separate).")

            if train_size > 0 and val_size > 0:
                train_subset, val_subset = random_split(train_dataset_full, [train_size, val_size], generator=torch.Generator().manual_seed(user_seed))
                dl_num_workers = 2 if os.name == 'posix' else 0; pin_mem = device.type == 'cuda'
                train_loader = DataLoader(train_subset, batch_size=st.session_state.train_batch_size, shuffle=True, num_workers=dl_num_workers, pin_memory=pin_mem)
                val_loader = DataLoader(val_subset, batch_size=st.session_state.train_batch_size, shuffle=False, num_workers=dl_num_workers, pin_memory=pin_mem)

                if st.button("Train New Model", type="primary", key="train_model_btn"):
                    for key_to_pop in ['traffic_model', 'training_history', 'loaded_model_name', 'loaded_model_image_h', 'loaded_model_image_w', 'current_training_config']: st.session_state.pop(key_to_pop, None)
                    st.session_state.model_trained_or_loaded = False
                    try:
                        model_instance_train = TrafficSignNet(
                            num_classes=len(class_names_map), dropout_rate=st.session_state.train_dropout_rate,
                            image_h=st.session_state.model_img_h_prepared, image_w=st.session_state.model_img_w_prepared
                        ).to(device)
                    except ValueError as e_model_init_train: 
                        st.error(f"Error initializing model: {e_model_init_train}. Check image dimensions ({st.session_state.model_img_h_prepared}x{st.session_state.model_img_w_prepared})."); return 
                    with st.spinner(f"Training model on {device.type.upper()}..."):
                        trained_model, history = train_model(
                            model_instance_train, train_loader, val_loader, num_epochs, device, patience_epochs, 
                            st.session_state.train_lr, st.session_state.train_weight_decay,
                            st.session_state.train_optimizer_choice, st.session_state.train_scheduler_choice, scheduler_params
                        )
                        st.success("Model training complete!")
                        st.session_state.traffic_model = trained_model; st.session_state.training_history = history
                        st.session_state.model_trained_or_loaded = True
                        st.session_state.current_training_config = {
                            "dataset_transforms": st.session_state.current_transform_config,
                            "model_params": {"dropout_rate": st.session_state.train_dropout_rate, "num_classes": len(class_names_map),
                                             "image_h": st.session_state.model_img_h_prepared, "image_w": st.session_state.model_img_w_prepared},
                            "training_params": {"epochs_run": len(history['train_loss']), "target_epochs": num_epochs, "batch_size": st.session_state.train_batch_size, 
                                                "learning_rate": st.session_state.train_lr, "weight_decay": st.session_state.train_weight_decay, 
                                                "optimizer": st.session_state.train_optimizer_choice, "lr_scheduler": st.session_state.train_scheduler_choice, 
                                                "scheduler_params": scheduler_params, "early_stopping_patience": patience_epochs, 
                                                "train_val_split_percentage": train_val_split_percentage, "seed": user_seed}
                        }
                if st.session_state.get('model_trained_or_loaded') and not st.session_state.get('loaded_model_name') and st.session_state.get('traffic_model'):
                    if st.button("Save This Trained Model", key="save_current_model_btn"):
                        current_time_str = time.strftime("%Y%m%d_%H%M%S"); epochs_completed = len(st.session_state.training_history['train_loss'])
                        num_classes_model = st.session_state.traffic_model.fc2.out_features
                        model_filename = f"gtsrb_model_epochs{epochs_completed}_classes{num_classes_model}_{current_time_str}.pth"
                        model_save_path = os.path.join(SAVED_MODELS_ROOT_DIR, model_filename)
                        history_save_path = model_save_path.replace(".pth", "_history.json"); config_save_path = model_save_path.replace(".pth", "_config.json")
                        try:
                            torch.save(st.session_state.traffic_model.state_dict(), model_save_path); st.success(f"Model saved: {model_save_path}")
                            with open(history_save_path, 'w') as f_hist_write: json.dump(st.session_state.training_history, f_hist_write); st.success(f"History saved: {history_save_path}")
                            if st.session_state.get('current_training_config'): 
                                with open(config_save_path, 'w') as f_conf_write: json.dump(st.session_state.current_training_config, f_conf_write, indent=2); st.success(f"Configuration saved: {config_save_path}")
                        except Exception as e_save: st.error(f"Error saving: {e_save}")
            else: st.error(f"Calculated train size ({train_size}) or validation size ({val_size}) is zero. Adjust 'Training Set Percentage'.")

            with st.expander("💡 Settings for Training a Robust Models"):
                st.warning("It's a useful to experiment and learn what makes a robust classifier, but if you want to skip to trying to break a generally robust classifier you can use these settings:")
                st.markdown("#### Recommended Settings")
                st.markdown("""
                **Data Settings:**
                - **Image Size:** 32x32
                - **Apply Random Rotation:** Yes (10 degrees)
                - **Apply Random Translation (Affine):** Yes (0.1 fraction)
                - **Apply Color Jitter:** Yes (Brightness: 0.2, Contrast: 0.2, Saturation: 0.2, Hue: 0.1)
                            
                **Training Settings:**
                - **Epochs:** 10
                - **Training Set Percentage:** 90%
                - **Dropout Rate:** 0.5
                - **Learning Rate:** 0.0001
                - **Optimizer:** Adam
                - **Batch Size:** 64
                - **Early Stop Patience (epochs):** 5
                - **Weight Decay (L2 Penalty):** 0.0001
                - **LR Scheduler:** ReduceLROnPlateau (Factor: 0.1, Patience: 3)
                """)

    st.header("📊 4. Model Evaluation")
    with st.container(border=True):
        st.markdown("### Evaluating the Model on Unseen Test Data")
        st.markdown("The model is evaluated on the separate GTSRB 'test' set. If a loaded model used different image dimensions, the test set will be transformed accordingly for that evaluation.")
        if not st.session_state.get('model_trained_or_loaded'): st.warning("Please train or load a model first.")
        elif not st.session_state.get('datasets_prepared'): st.warning("Dataset not prepared (Section 1).")
        else:
            eval_img_h = st.session_state.get('loaded_model_image_h', st.session_state.model_img_h_prepared)
            eval_img_w = st.session_state.get('loaded_model_image_w', st.session_state.model_img_w_prepared)
            temp_test_dataset_eval_loc = None
            if (eval_img_h != st.session_state.model_img_h_prepared or eval_img_w != st.session_state.model_img_w_prepared) and st.session_state.get('loaded_model_name'):
                st.info(f"Evaluating loaded model with its original image size: {eval_img_h}x{eval_img_w}. Preparing a temporary test loader.")
                temp_test_transform = transforms.Compose([
                    transforms.Resize((eval_img_h, eval_img_w)), 
                    transforms.ToTensor(), 
                    transforms.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD) # Use global constants
                ])
                try: temp_test_dataset_eval_loc = datasets.GTSRB(root=dataset_path_root, split='test', download=False, transform=temp_test_transform)
                except Exception as e_eval_ds_load: st.error(f"Could not load temporary test dataset for evaluation: {e_eval_ds_load}")
            else: temp_test_dataset_eval_loc = st.session_state.test_dataset

            if temp_test_dataset_eval_loc is None: st.error("Test dataset for evaluation is not available.")
            else:
                test_loader_eval = DataLoader(temp_test_dataset_eval_loc, batch_size=64, shuffle=False, num_workers=(2 if os.name == 'posix' else 0), pin_memory=(device.type == 'cuda'))
                if st.button("Evaluate Active Model on Test Set", type="primary", key="eval_model_btn"):
                    for key_to_pop in ['test_accuracy', 'confusion_matrix_data', 'class_accuracy_data', 'unique_cm_classes']: st.session_state.pop(key_to_pop, None)
                    with st.spinner(f"Evaluating model (input {eval_img_h}x{eval_img_w}) on test set using {device.type.upper()}..."):
                        accuracy, cm, class_accuracy, unique_cm_classes = evaluate_model(st.session_state.traffic_model, test_loader_eval, device)
                        st.session_state.test_accuracy = accuracy; st.session_state.confusion_matrix_data = cm
                        st.session_state.class_accuracy_data = class_accuracy; st.session_state.unique_cm_classes = unique_cm_classes

            if 'test_accuracy' in st.session_state:
                st.metric(f"Overall Test Accuracy (model input: {eval_img_h}x{eval_img_w})", f"{st.session_state.test_accuracy:.2%}")
                st.markdown("#### Class-wise Accuracy"); class_acc_display_data = []
                active_class_ids = st.session_state.get('unique_cm_classes', sorted(st.session_state.class_accuracy_data.keys()))
                for class_id in active_class_ids:
                    acc = st.session_state.class_accuracy_data.get(class_id, "N/A")
                    acc_str = f"{acc:.2%}" if isinstance(acc, float) else acc
                    class_acc_display_data.append({"ID": class_id, "Name": st.session_state.class_names.get(class_id, f"Unknown {class_id}"), "Accuracy": acc_str})
                st.dataframe(pd.DataFrame(class_acc_display_data), height=400, use_container_width=True)
                st.markdown("#### Confusion Matrix")
                if 'confusion_matrix_data' in st.session_state and 'unique_cm_classes' in st.session_state:
                    cm_fig = plot_confusion_matrix(st.session_state.confusion_matrix_data, st.session_state.class_names, st.session_state.unique_cm_classes)
                    st.plotly_chart(cm_fig, use_container_width=True)

    st.header("⚔️ 5. Adversarial Examples")
    with st.container(border=True):
        st.markdown("### Understanding Adversarial Examples")
        if not st.session_state.get('model_trained_or_loaded'): st.warning("Train or load a model first.")
        elif not (st.session_state.get('datasets_prepared') and 'viz_train_dataset' in st.session_state and 'viz_train_samples_by_class_indices' in st.session_state):
            st.warning("Dataset (including visualization parts) not fully prepared (Section 1).")
        else:
            model_adv = st.session_state.traffic_model
            class_names_adv = st.session_state.class_names
            adv_img_h = st.session_state.get('loaded_model_image_h', st.session_state.model_img_h_prepared)
            adv_img_w = st.session_state.get('loaded_model_image_w', st.session_state.model_img_w_prepared)

            # --- BEGIN FIX ---
            # Check if active model dimensions for adversarial examples have changed.
            # If so, mark the current base image as stale to force a refresh.
            active_model_dims_for_adv = (adv_img_h, adv_img_w)
            if st.session_state.adv_image_dims_when_tuple_set != active_model_dims_for_adv:
                st.session_state.adv_current_image_original_idx = -1  # Mark current image as stale
                st.session_state.pop('adv_current_image_tuple', None) # Clear the image tuple itself
                # This change ensures the block below refreshes the base image
                # and clears any stale adversarial attack products.
                if st.session_state.adv_image_dims_when_tuple_set is not None: # Avoid toast on first load
                    st.toast(f"Attack image dimensions updated to {active_model_dims_for_adv[0]}x{active_model_dims_for_adv[1]}. Resetting image selection.", icon="🔄")
            # --- END FIX ---

            adv_test_transform = transforms.Compose([
                transforms.Resize((adv_img_h, adv_img_w)), 
                transforms.ToTensor(), 
                transforms.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD) 
            ])
            adv_viz_test_transform = transforms.Compose([
                transforms.Resize((adv_img_h, adv_img_w)), 
                transforms.ToTensor()
            ])

            adv_ds_key_suffix = f"_{adv_img_h}x{adv_img_w}"
            adv_test_dataset_key = 'adv_test_dataset' + adv_ds_key_suffix
            adv_viz_test_dataset_key = 'adv_viz_test_dataset_display' + adv_ds_key_suffix
            adv_test_indices_key = 'adv_test_samples_by_class_indices' + adv_ds_key_suffix

            if adv_test_dataset_key not in st.session_state or adv_viz_test_dataset_key not in st.session_state:
                try:
                    with st.spinner(f"Preparing adversarial test datasets ({adv_img_h}x{adv_img_w})..."):
                        st.session_state[adv_test_dataset_key] = datasets.GTSRB(root=dataset_path_root, split='test', download=False, transform=adv_test_transform)
                        st.session_state[adv_viz_test_dataset_key] = datasets.GTSRB(root=dataset_path_root, split='test', download=False, transform=adv_viz_test_transform)
                        adv_test_labels_loc = _get_dataset_labels(st.session_state[adv_viz_test_dataset_key])
                        samples_by_class_adv_test_loc = {}
                        for i, label_item in enumerate(adv_test_labels_loc):
                            label_item = int(label_item) 
                            if label_item not in samples_by_class_adv_test_loc: samples_by_class_adv_test_loc[label_item] = []
                            samples_by_class_adv_test_loc[label_item].append(i)
                        st.session_state[adv_test_indices_key] = samples_by_class_adv_test_loc
                except Exception as e_adv_ds: st.error(f"Could not load/prepare test dataset for adversarial examples: {e_adv_ds}"); return 

            test_dataset_adv = st.session_state[adv_test_dataset_key]
            viz_test_dataset_display_adv = st.session_state[adv_viz_test_dataset_key]
            adv_test_samples_by_class_indices = st.session_state[adv_test_indices_key]
            
            viz_train_dataset_adv = st.session_state.viz_train_dataset 
            viz_train_samples_by_class_adv = st.session_state.viz_train_samples_by_class_indices

            if len(test_dataset_adv) == 0: st.warning("Test dataset is empty."); return
            available_classes_adv = sorted([cls_id for cls_id in adv_test_samples_by_class_indices.keys() if adv_test_samples_by_class_indices[cls_id]])
            if not available_classes_adv: st.warning("No classes with samples found in the test set for adversarial attacks."); return

            if 'adv_selected_class_id' not in st.session_state or st.session_state.adv_selected_class_id not in available_classes_adv:
                st.session_state.adv_selected_class_id = random.choice(available_classes_adv) if available_classes_adv else None
            
            button_col1, col_adv_select_main, button_col2 = st.columns([1,3,1]) # Adjust column ratio if needed

            with button_col1:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🎲 Random Class", key="adv_sample_random_class_btn", help="Pick a random class and a random image from it.", use_container_width=True):
                    if available_classes_adv:
                        rng = np.random.default_rng()
                        st.session_state.adv_selected_class_id = rng.choice(available_classes_adv)
                        st.session_state.adv_current_image_original_idx = -1 
                        st.rerun()

            with col_adv_select_main:
                current_adv_class_idx = available_classes_adv.index(st.session_state.adv_selected_class_id) if st.session_state.adv_selected_class_id in available_classes_adv else 0
                selected_class_id_adv_widget = st.selectbox( 
                    "Select a class to attack:", options=available_classes_adv, index=current_adv_class_idx,
                    format_func=lambda cid: f"{cid}: {class_names_adv.get(cid, f'Class {cid}')}", key="adv_class_select_sb"
                )
            
            with button_col2:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🖼️ New Image", key="adv_sample_new_img_btn", help="Pick a new random image from the currently selected class.", use_container_width=True):
                    st.session_state.adv_selected_class_id = selected_class_id_adv_widget 
                    st.session_state.adv_current_image_original_idx = -1 
                    st.rerun()
            
            if st.session_state.adv_current_image_original_idx == -1 or \
               st.session_state.get('adv_attack_class_cache') != selected_class_id_adv_widget or \
               st.session_state.get('adv_current_image_tuple') is None:
                
                # --- BEGIN FIX ---
                # Clear stale adversarial attack results because the base image is changing or has been invalidated.
                keys_to_clear_on_img_change = [
                    'randnoise_perturbed_image_normalized', 'randnoise_noise_display', 'randnoise_threshold_result',
                    'fgsm_perturbed_image_normalized', 'fgsm_perturbation_display', 'fgsm_threshold_result'
                    # Add other similar keys if you have more attack types caching results this way
                ]
                for key_to_clear in keys_to_clear_on_img_change:
                    st.session_state.pop(key_to_clear, None)
                # --- END FIX ---

                st.session_state.adv_selected_class_id = selected_class_id_adv_widget 
                
                img_tensor_display_unnorm_loc, original_idx_loc, num_avail_for_class = get_random_image_for_class_optimized(
                    viz_test_dataset_display_adv, adv_test_samples_by_class_indices, st.session_state.adv_selected_class_id, True
                )
                if img_tensor_display_unnorm_loc is not None:
                    st.session_state.adv_current_image_original_idx = original_idx_loc
                    image_tensor_norm_loc, label_int_loc = test_dataset_adv[original_idx_loc] # Use test_dataset_adv which has the correct transform
                    st.session_state.adv_current_image_tuple = (image_tensor_norm_loc, int(label_int_loc), img_tensor_display_unnorm_loc)
                    st.session_state.adv_attack_class_cache = st.session_state.adv_selected_class_id
                    
                    # --- BEGIN FIX ---
                    # Record the dimensions for which this new base image tuple is valid
                    st.session_state.adv_image_dims_when_tuple_set = active_model_dims_for_adv
                    # --- END FIX ---

                    if num_avail_for_class == 1:
                        st.caption(f"Note: Class {st.session_state.adv_selected_class_id} has only 1 sample in the test set; 'New Image' will show the same image for this class.")
                else:
                    st.warning(f"No images available for class {st.session_state.adv_selected_class_id}.")
                    if 'adv_current_image_tuple' in st.session_state: del st.session_state.adv_current_image_tuple 
                    return

            if 'adv_current_image_tuple' not in st.session_state or st.session_state.adv_current_image_tuple is None:
                 st.error("Failed to load an image for attack. Please select a class and sample an image."); return
            
            image_tensor_norm, label_int, image_tensor_display_unnorm = st.session_state.adv_current_image_tuple
            true_class_name = class_names_adv.get(label_int, f"Unknown: {label_int}")
            st.markdown(f"Attacking image from class: **{true_class_name}** (ID: {label_int}). Image size for model: {adv_img_h}x{adv_img_w}")

            st.markdown("#### Original Image & Model Prediction")
            col_orig1, col_orig2 = st.columns([1, 2])
            with col_orig1:
                img_display_np_orig = image_tensor_display_unnorm.permute(1, 2, 0).cpu().numpy()
                fig_orig, ax_orig = plt.subplots(figsize=(3,3)); ax_orig.imshow(np.clip(img_display_np_orig,0,1)); ax_orig.set_title(f"Original (True: {true_class_name})"); ax_orig.axis('off'); st.pyplot(fig_orig)
            with col_orig2:
                model_adv.eval()
                with torch.no_grad():
                    output_orig = model_adv(image_tensor_norm.unsqueeze(0).to(device))
                    prob_orig = F.softmax(output_orig, dim=1)
                    top_p_orig, top_class_idx_orig = torch.topk(prob_orig, 3, dim=1)
                predicted_class_idx_orig_scalar = top_class_idx_orig[0][0].item()
                predicted_class_name_orig = class_names_adv.get(predicted_class_idx_orig_scalar, f"Unknown")
                st.markdown(f"**True Class:** {true_class_name} (ID: {label_int})")
                st.markdown(f"**Model's Prediction:** {predicted_class_name_orig} ({top_p_orig[0][0].item():.2%})")
                st.markdown("**Top 3 Predictions (Original):**")
                for i_orig_pred in range(top_p_orig.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_orig[0][i_orig_pred].item())}: {top_p_orig[0][i_orig_pred].item():.2%}")
            display_top_k_class_examples(top_class_idx_orig[0].cpu().tolist(), top_p_orig[0].cpu().tolist(), class_names_adv, viz_train_dataset_adv, viz_train_samples_by_class_adv, "adv_orig_pred")

            attack_tabs = st.tabs(["Custom Patch Perturbation", "Random Uniform Noise Attack", "FGSM Attack", "One-Pixel Attack"])

            mean_t_unnorm = torch.tensor(GTSRB_MEAN, device=device).view(3, 1, 1)
            std_t_unnorm = torch.tensor(GTSRB_STD, device=device).view(3, 1, 1)

            with attack_tabs[0]: # Custom Patch Perturbation
                st.markdown("##### Custom Patch Perturbation")
                st.info("For this attack we just add a colored patch to an image to see if the perturbation can change the model's prediction.")
                col_patch_params1, col_patch_params2 = st.columns(2)
                with col_patch_params1:
                    patch_x = st.slider("Patch X Center", 0, adv_img_w-1, adv_img_w//2, key="patch_x")
                    patch_y = st.slider("Patch Y Center", 0, adv_img_h-1, adv_img_h//2, key="patch_y")
                    patch_width_val = st.slider("Patch Width", 1, adv_img_w//2 if adv_img_w > 1 else 1, 5, key="patch_width_slider") 
                    patch_height_val = st.slider("Patch Height", 1, adv_img_h//2 if adv_img_h > 1 else 1, 5, key="patch_height_slider") 
                with col_patch_params2:
                    patch_color_hex = st.color_picker("Patch Color", "#FF0000", key="patch_color")
                    patch_intensity = st.slider("Patch Intensity (Opacity)", 0.0, 1.0, 0.7, 0.05, key="patch_intensity")
                hex_color = patch_color_hex.lstrip('#'); patch_color_rgb = tuple(int(hex_color[i_hex:i_hex+2], 16) for i_hex in (0, 2, 4))

                if st.button("Apply Custom Patch Perturbation", key="custom_patch_generate"):
                    with st.spinner("Applying custom patch and predicting..."):
                        # Perturb the unnormalized display image
                        perturbed_img_tensor_unnorm_patched = apply_custom_perturbation(image_tensor_display_unnorm.unsqueeze(0), (patch_x, patch_y), (patch_width_val, patch_height_val), patch_color_rgb, patch_intensity).squeeze(0)
                        # Normalize the perturbed unnormalized image for the model
                        # Convert tensor to PIL Image before applying adv_test_transform
                        perturbed_img_pil_patched = transforms.ToPILImage()(perturbed_img_tensor_unnorm_patched.cpu())
                        perturbed_img_tensor_norm_patched = adv_test_transform(perturbed_img_pil_patched).to(device)

                        with torch.no_grad():
                            output_patched = model_adv(perturbed_img_tensor_norm_patched.unsqueeze(0))
                            prob_patched = F.softmax(output_patched, dim=1)
                            top_p_patched, top_class_idx_patched = torch.topk(prob_patched, 3, dim=1)
                        predicted_class_idx_patched_scalar = top_class_idx_patched[0][0].item()
                        predicted_class_name_patched = class_names_adv.get(predicted_class_idx_patched_scalar)
                        st.markdown("##### Custom Patch Attack Results")
                        col_cust1, col_cust2 = st.columns(2)
                        with col_cust1: fig_o_c, ax_o_c = plt.subplots(figsize=(4,4)); ax_o_c.imshow(np.clip(img_display_np_orig,0,1)); ax_o_c.set_title("Original"); ax_o_c.axis('off'); st.pyplot(fig_o_c); st.caption(f"Pred: {predicted_class_name_orig}")
                        with col_cust2: perturbed_patch_display_np = perturbed_img_tensor_unnorm_patched.cpu().detach().permute(1,2,0).numpy(); fig_adv_c, ax_adv_c = plt.subplots(figsize=(4,4)); ax_adv_c.imshow(np.clip(perturbed_patch_display_np,0,1)); ax_adv_c.set_title("With Custom Patch"); ax_adv_c.axis('off'); st.pyplot(fig_adv_c); st.caption(f"Pred: {predicted_class_name_patched}")
                        if predicted_class_name_patched != predicted_class_name_orig: st.error(f"Patch: Prediction changed from **{predicted_class_name_orig}** to **{predicted_class_name_patched}**!")
                        else: st.success(f"Patch: Prediction remained **{predicted_class_name_patched}**.")
                        st.markdown("**Top 3 Predictions (Custom Patch):**")
                        for i_patch in range(top_p_patched.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_patched[0][i_patch].item())}: {top_p_patched[0][i_patch].item():.2%}")
                        display_top_k_class_examples(top_class_idx_patched[0].cpu().tolist(), top_p_patched[0].cpu().tolist(), class_names_adv, viz_train_dataset_adv, viz_train_samples_by_class_adv, "adv_patch_pred")

            with attack_tabs[1]: # Random Uniform Noise Attack
                st.markdown("##### Random Uniform Noise Attack")
                st.info("This attack adds random noise to the image to see if it can change the model's prediction.")
                MAX_NOISE = 5.0
                epsilon_noise = st.slider("Epsilon (ε) - Noise Strength", 0.0, MAX_NOISE, 0.05, 0.001, format="%0.3f", key="randnoise_epsilon", help="Magnitude of the random noise.")

                col_noise_btn1, col_noise_btn2 = st.columns(2)
                with col_noise_btn1:
                    if st.button("Generate Random Noise Adversarial Example", key="randnoise_generate"):
                        st.session_state.pop('randnoise_threshold_result', None)
                        with st.spinner("Generating random noise example..."):
                            perturbed_image_norm_noise, actual_noise_added = generate_random_noise_adversarial(image_tensor_norm.to(device), epsilon_noise, device)
                            st.session_state.randnoise_perturbed_image_normalized = perturbed_image_norm_noise.cpu().detach()
                            st.session_state.randnoise_noise_display = actual_noise_added.cpu().detach()
                # This kind of doesn't work well with the current setup, but leaving it here for reference
                # with col_noise_btn2:
                    # if st.button("Find Random Noise Misclassification Threshold", key="randnoise_find_threshold"):
                    #     st.session_state.pop('randnoise_perturbed_image_normalized', None)
                    #     noise_status_area = st.empty()
                    #     with st.spinner("Searching for Random Noise threshold... This may take a moment."):
                    #          threshold = find_attack_threshold(
                    #             model_adv, image_tensor_norm.to(device), label_int, 
                    #             attack_name="random_noise", device=device, max_eps=MAX_NOISE,
                    #             st_status_area=noise_status_area
                    #         )
                    #     st.session_state.randnoise_threshold_result = threshold
                    #     if threshold is not None: noise_status_area.success(f"Random Noise: Smallest ε for misclassification found: {threshold:.4f}")
                    #     else: noise_status_area.warning(f"Random Noise: No misclassification found up to ε={MAX_NOISE}.")

                if 'randnoise_threshold_result' in st.session_state and st.session_state.randnoise_threshold_result is not None:
                    st.info(f"Previously found Random Noise threshold: {st.session_state.randnoise_threshold_result:.4f}")

                if 'randnoise_perturbed_image_normalized' in st.session_state:
                    perturbed_norm_tensor_noise = st.session_state.randnoise_perturbed_image_normalized.to(device)
                    unnorm_perturbed_noise_for_display = perturbed_norm_tensor_noise * std_t_unnorm + mean_t_unnorm
                    perturbed_image_display_np_noise = unnorm_perturbed_noise_for_display.permute(1,2,0).cpu().numpy()
                    
                    noise_display_np = st.session_state.randnoise_noise_display.permute(1,2,0).numpy()
                    with torch.no_grad():
                        output_adv_noise = model_adv(st.session_state.randnoise_perturbed_image_normalized.unsqueeze(0).to(device))
                        prob_adv_noise = F.softmax(output_adv_noise, dim=1)
                        top_p_adv_noise, top_class_idx_adv_noise = torch.topk(prob_adv_noise, 3, dim=1)
                    predicted_class_idx_adv_scalar_noise = top_class_idx_adv_noise[0][0].item()
                    predicted_class_name_adv_noise = class_names_adv.get(predicted_class_idx_adv_scalar_noise)
                    st.markdown("##### Random Noise Attack Results")
                    col_noise_disp1, col_noise_disp2, col_noise_disp3 = st.columns(3)
                    with col_noise_disp1: fig_o_n, ax_o_n = plt.subplots(figsize=(3,3)); ax_o_n.imshow(np.clip(img_display_np_orig,0,1)); ax_o_n.set_title("Original"); ax_o_n.axis('off'); st.pyplot(fig_o_n); st.caption(f"Pred: {predicted_class_name_orig}")
                    with col_noise_disp2: viz_noise = (noise_display_np - noise_display_np.min()) / (noise_display_np.max() - noise_display_np.min() + 1e-6); fig_n, ax_n = plt.subplots(figsize=(3,3)); ax_n.imshow(np.clip(viz_noise,0,1)); ax_n.set_title(f"Noise (ε={epsilon_noise:.3f})"); ax_n.axis('off'); st.pyplot(fig_n); st.caption("Scaled random noise")
                    with col_noise_disp3: fig_adv_n, ax_adv_n = plt.subplots(figsize=(3,3)); ax_adv_n.imshow(np.clip(perturbed_image_display_np_noise, 0, 1)); ax_adv_n.set_title("Adversarial (Noise)"); ax_adv_n.axis('off'); st.pyplot(fig_adv_n); st.caption(f"Pred: {predicted_class_name_adv_noise}")
                    
                    if predicted_class_name_adv_noise != predicted_class_name_orig: st.error(f"Random Noise: Prediction changed from **{predicted_class_name_orig}** to **{predicted_class_name_adv_noise}**!")
                    else: st.success(f"Random Noise: Prediction remained **{predicted_class_name_adv_noise}**.")
                    st.markdown("**Top 3 Predictions (Random Noise Adversarial):**")
                    for i_noise in range(top_p_adv_noise.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_adv_noise[0][i_noise].item())}: {top_p_adv_noise[0][i_noise].item():.2%}")
                    display_top_k_class_examples(top_class_idx_adv_noise[0].cpu().tolist(), top_p_adv_noise[0].cpu().tolist(), class_names_adv, viz_train_dataset_adv, viz_train_samples_by_class_adv, "adv_noise_pred")

            with attack_tabs[2]: # FGSM Attack
                st.markdown("##### Fast Gradient Sign Method (FGSM)")
                st.info("""
                FGSM is a white-box attack that computes the gradient of the loss function
                with respect to the input image and adds a small perturbation in the
                direction of this gradient's sign.
                Reference: [Goodfellow et al., "Explaining and Harnessing Adversarial Examples", arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
                """)
                MAX_EPS = 1.0
                st.markdown("FGSM computes the gradient of the loss w.r.t. the input, and adds a small perturbation in the gradient's sign direction.")
                epsilon_fgsm = st.slider("Epsilon (ε) - Perturbation Strength", 0.0, MAX_EPS, 0.05, 0.001, format="%0.3f", key="fgsm_epsilon", help="Magnitude of the perturbation.")
                
                col_fgsm_btn1, col_fgsm_btn2 = st.columns(2)
                with col_fgsm_btn1:
                    if st.button("Generate FGSM Adversarial Example", key="fgsm_generate"):
                        st.session_state.pop('fgsm_threshold_result', None)
                        with st.spinner("Generating FGSM adversarial example..."):
                            img_tensor_norm_adv_in = image_tensor_norm.unsqueeze(0).clone().to(device).requires_grad_(True)
                            label_tensor_adv = torch.tensor([label_int], device=device)
                            perturbed_image_norm_fgsm, perturbation_norm_sign = generate_fgsm_adversarial(model_adv, img_tensor_norm_adv_in, label_tensor_adv, epsilon_fgsm, device)
                            st.session_state.fgsm_perturbed_image_normalized = perturbed_image_norm_fgsm.squeeze(0).cpu().detach()
                            st.session_state.fgsm_perturbation_display = perturbation_norm_sign.squeeze(0).cpu().detach()
                with col_fgsm_btn2:
                    if st.button("Find FGSM Misclassification Threshold", key="fgsm_find_threshold"):
                        st.session_state.pop('fgsm_perturbed_image_normalized', None)
                        fgsm_status_area = st.empty()
                        with st.spinner("Searching for FGSM threshold... This may take a moment."):
                             threshold = find_attack_threshold(
                                model_adv, image_tensor_norm.to(device), label_int, 
                                attack_name="fgsm", device=device, max_eps=MAX_EPS,
                                st_status_area=fgsm_status_area
                            )
                        st.session_state.fgsm_threshold_result = threshold
                        if threshold is not None: fgsm_status_area.success(f"FGSM: Smallest ε for misclassification found: {threshold:.4f}")
                        else: fgsm_status_area.warning(f"FGSM: No misclassification found up to ε={MAX_EPS}.")
                
                if 'fgsm_threshold_result' in st.session_state and st.session_state.fgsm_threshold_result is not None:
                    st.info(f"Previously found FGSM threshold: {st.session_state.fgsm_threshold_result:.4f}")

                if 'fgsm_perturbed_image_normalized' in st.session_state:
                    perturbed_norm_tensor_fgsm = st.session_state.fgsm_perturbed_image_normalized.to(device)
                    unnorm_perturbed_fgsm_for_display = perturbed_norm_tensor_fgsm * std_t_unnorm + mean_t_unnorm
                    perturbed_image_display_np_fgsm = unnorm_perturbed_fgsm_for_display.permute(1,2,0).cpu().numpy()
                    
                    perturbation_display_np = st.session_state.fgsm_perturbation_display.permute(1,2,0).numpy()
                    with torch.no_grad(): 
                        output_adv_fgsm = model_adv(st.session_state.fgsm_perturbed_image_normalized.unsqueeze(0).to(device)) 
                        prob_adv_fgsm = F.softmax(output_adv_fgsm, dim=1)
                        top_p_adv_fgsm, top_class_idx_adv_fgsm = torch.topk(prob_adv_fgsm, 3, dim=1)
                    predicted_class_idx_adv_scalar_fgsm = top_class_idx_adv_fgsm[0][0].item()
                    predicted_class_name_adv_fgsm = class_names_adv.get(predicted_class_idx_adv_scalar_fgsm)
                    st.markdown("##### FGSM Attack Results")
                    col_fgsm_disp1, col_fgsm_disp2, col_fgsm_disp3 = st.columns(3)
                    with col_fgsm_disp1: fig_o, ax_o = plt.subplots(figsize=(3,3)); ax_o.imshow(np.clip(img_display_np_orig,0,1)); ax_o.set_title("Original"); ax_o.axis('off'); st.pyplot(fig_o); st.caption(f"Pred: {predicted_class_name_orig}")
                    with col_fgsm_disp2: viz_perturb = (perturbation_display_np - perturbation_display_np.min()) / (perturbation_display_np.max() - perturbation_display_np.min() + 1e-6); fig_p, ax_p = plt.subplots(figsize=(3,3)); ax_p.imshow(np.clip(viz_perturb,0,1)); ax_p.set_title(f"Perturb (ε={epsilon_fgsm:.3f})"); ax_p.axis('off'); st.pyplot(fig_p); st.caption("Norm. grad sign")
                    with col_fgsm_disp3: fig_adv_f, ax_adv_f = plt.subplots(figsize=(3,3)); ax_adv_f.imshow(np.clip(perturbed_image_display_np_fgsm, 0, 1)); ax_adv_f.set_title("Adversarial (FGSM)"); ax_adv_f.axis('off'); st.pyplot(fig_adv_f); st.caption(f"Pred: {predicted_class_name_adv_fgsm}")
                    
                    if predicted_class_name_adv_fgsm != predicted_class_name_orig: st.error(f"FGSM: Prediction changed from **{predicted_class_name_orig}** to **{predicted_class_name_adv_fgsm}**!")
                    else: st.success(f"FGSM: Prediction remained **{predicted_class_name_adv_fgsm}**.")
                    st.markdown("**Top 3 Predictions (FGSM Adversarial):**")
                    for i_fgsm in range(top_p_adv_fgsm.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_adv_fgsm[0][i_fgsm].item())}: {top_p_adv_fgsm[0][i_fgsm].item():.2%}")
                    display_top_k_class_examples(top_class_idx_adv_fgsm[0].cpu().tolist(), top_p_adv_fgsm[0].cpu().tolist(), class_names_adv, viz_train_dataset_adv, viz_train_samples_by_class_adv, "adv_fgsm_pred")

            with attack_tabs[3]: # One-Pixel Attack
                st.markdown("##### One-Pixel Attack")
                st.info("""
                This attack attempts to fool the model by changing only a single pixel.
                It uses Differential Evolution, an optimization algorithm, to find the
                most effective pixel (location and color) to modify.
                Reference: [Su et al., "One Pixel Attack for Fooling Deep Neural Networks", arXiv:1710.08864](https://arxiv.org/abs/1710.08864)
                """)
                col_op_params1, col_op_params2 = st.columns(2)
                with col_op_params1:
                    pop_size_op = st.number_input("Population Size (DE)", 10, 200, 40, step=10, key="op_pop_size")
                    max_iter_op = st.number_input("Max Iterations (DE)", 10, 100, 30, step=5, key="op_max_iter")
                with col_op_params2:
                    op_target_option = st.selectbox("Attack Type", ["Untargeted (Misclassify)", "Targeted (Choose class)"], key="op_target_type")
                    target_class_op_id_actual = None
                    if op_target_option == "Targeted (Choose class)":
                        target_class_op_id_actual = st.selectbox("Target Class for One-Pixel Attack", options=list(class_names_adv.keys()), format_func=lambda k_op: f"{k_op}: {class_names_adv[k_op]}", key="op_target_class_select")
                
                if st.button("Run One-Pixel Attack", key="op_generate"):
                    op_status_area = st.empty() 
                    with st.spinner("Running One-Pixel Attack (Differential Evolution)... This may take some time."):
                        # Pass the full adv_test_transform which includes normalization
                        perturbed_img_unnorm_op, op_pred_idx, op_attack_details = run_one_pixel_attack(
                            model=model_adv, image_unnorm_tensor=image_tensor_display_unnorm.cpu(), true_label_idx=label_int,
                            normalize_transform=adv_test_transform, 
                            target_label_idx=target_class_op_id_actual,
                            pop_size=pop_size_op, max_iter=max_iter_op, device=device, st_status_area=op_status_area 
                        )
                    if perturbed_img_unnorm_op is not None:
                        predicted_class_name_op = class_names_adv.get(op_pred_idx, f"Unknown: {op_pred_idx}")
                        st.markdown("##### One-Pixel Attack Results")
                        col_op_res1, col_op_res2 = st.columns(2)
                        with col_op_res1: fig_o_op, ax_o_op = plt.subplots(figsize=(4,4)); ax_o_op.imshow(np.clip(img_display_np_orig,0,1)); ax_o_op.set_title("Original"); ax_o_op.axis('off'); st.pyplot(fig_o_op); st.caption(f"Pred: {predicted_class_name_orig}")
                        with col_op_res2: perturbed_op_display_np = perturbed_img_unnorm_op.cpu().detach().permute(1,2,0).numpy(); fig_adv_op, ax_adv_op = plt.subplots(figsize=(4,4)); ax_adv_op.imshow(np.clip(perturbed_op_display_np,0,1)); ax_adv_op.set_title("With One-Pixel Mod"); ax_adv_op.axis('off'); st.pyplot(fig_adv_op); st.caption(f"Pred: {predicted_class_name_op}")
                        if op_attack_details:
                            x_op, y_op = op_attack_details['pixel_coords'][0]; r_op,g_op,b_op = op_attack_details['pixel_colors_rgb_01'][0]
                            st.markdown(f"**Pixel Modified:** at ({x_op}, {y_op}) to color (R:{r_op:.2f}, G:{g_op:.2f}, B:{b_op:.2f}) on 0-1 scale.")
                        
                        if target_class_op_id_actual is not None: 
                            if op_pred_idx == target_class_op_id_actual:
                                st.success(f"One-Pixel Targeted Attack SUCCESSFUL: Original pred: **{predicted_class_name_orig}** (True: {true_class_name}). New pred: **{predicted_class_name_op}** (Target Achieved!).")
                            else:
                                st.error(f"One-Pixel Targeted Attack FAILED: Original pred: **{predicted_class_name_orig}** (True: {true_class_name}). New pred: **{predicted_class_name_op}**. Target was **{class_names_adv.get(target_class_op_id_actual)}**.")
                        else: 
                            if op_pred_idx != label_int: 
                                st.success(f"One-Pixel Untargeted Attack SUCCESSFUL: Original pred: **{predicted_class_name_orig}** (True: {true_class_name}). New pred: **{predicted_class_name_op}** (Misclassified!).")
                            else: 
                                st.info(f"One-Pixel Untargeted Attack FAILED: Original pred: **{predicted_class_name_orig}** (True: {true_class_name}). New pred also **{predicted_class_name_op}** (No change from true label).")
                        
                        # Convert unnormalized tensor to PIL before applying adv_test_transform
                        perturbed_img_unnorm_op_pil = transforms.ToPILImage()(perturbed_img_unnorm_op.cpu())
                        perturbed_img_norm_op_final = adv_test_transform(perturbed_img_unnorm_op_pil).to(device)
                        with torch.no_grad():
                            output_op_final = model_adv(perturbed_img_norm_op_final.unsqueeze(0))
                            prob_op_final = F.softmax(output_op_final, dim=1)
                            top_p_op, top_class_idx_op = torch.topk(prob_op_final, 3, dim=1)
                        st.markdown("**Top 3 Predictions (One-Pixel Mod):**")
                        for i_op in range(top_p_op.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_op[0][i_op].item())}: {top_p_op[0][i_op].item():.2%}")
                        display_top_k_class_examples(top_class_idx_op[0].cpu().tolist(), top_p_op[0].cpu().tolist(), class_names_adv, viz_train_dataset_adv, viz_train_samples_by_class_adv, "adv_op_pred")
                    else: st.error("One-Pixel attack did not yield a result or failed to improve the attack.")

    st.header("💡 6. Key Takeaways & Implications")
    with st.container(border=True):
        st.markdown("""
        ### Core Lessons on AI Robustness
        - **Vulnerability**: Deep learning models can be fooled by tiny, often imperceptible, input changes.
        - **Inherent Nature**: Adversarial vulnerability seems to be an inherent property of high-dimensional models.
        - **Beyond Accuracy**: Standard accuracy metrics are insufficient; robustness testing is vital.
        - **Defense Challenges**: Developing effective and generalizable defenses is an ongoing research area.
        - **Robustness Transferrability**: Robustness to one type of error does not guarantee robustness to others.
        """)

def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                num_epochs: int, device: torch.device, patience: int,
                lr: float, weight_decay: float, optimizer_choice: str,
                scheduler_choice: str, scheduler_params: dict):
    criterion = nn.CrossEntropyLoss()
    if optimizer_choice == "Adam": optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_choice == "SGD": optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9) 
    else: raise ValueError("Invalid optimizer choice")

    scheduler = None
    if scheduler_choice == "ReduceLROnPlateau": scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=scheduler_params.get('plateau_factor', 0.1), patience=scheduler_params.get('plateau_patience', 3))
    elif scheduler_choice == "StepLR": scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_params.get('step_size', 5), gamma=scheduler_params.get('step_gamma', 0.1))

    best_val_loss = float('inf'); patience_counter = 0
    training_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'lr': [], 'train_time': 0.0}
    progress_bar_st = st.progress(0); status_text_st = st.empty()
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train(); running_loss = 0.0; correct_train = 0; total_train = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(); outputs = model(inputs); loss = criterion(outputs, labels)
            loss.backward(); optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1); total_train += labels.size(0); correct_train += (predicted == labels).sum().item()
        epoch_train_loss = running_loss / total_train if total_train > 0 else 0
        epoch_train_acc = correct_train / total_train if total_train > 0 else 0

        model.eval(); running_val_loss = 0.0; correct_val = 0; total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs); loss = criterion(outputs, labels)
                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1); total_val += labels.size(0); correct_val += (predicted == labels).sum().item()
        epoch_val_loss = running_val_loss / total_val if total_val > 0 else 0
        epoch_val_acc = correct_val / total_val if total_val > 0 else 0

        current_lr = optimizer.param_groups[0]['lr']
        training_history['train_loss'].append(epoch_train_loss); training_history['val_loss'].append(epoch_val_loss)
        training_history['train_acc'].append(epoch_train_acc); training_history['val_acc'].append(epoch_val_acc)
        training_history['lr'].append(current_lr)

        if scheduler:
            if scheduler_choice == "ReduceLROnPlateau": scheduler.step(epoch_val_loss)
            else: scheduler.step()
        status_text_st.text(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {epoch_train_loss:.3f}, Acc: {epoch_train_acc:.2%} | Val Loss: {epoch_val_loss:.3f}, Acc: {epoch_val_acc:.2%} | LR: {current_lr:.1e}")
        progress_bar_st.progress((epoch + 1) / num_epochs)

        if epoch_val_loss < best_val_loss: best_val_loss = epoch_val_loss; patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience: status_text_st.warning(f"Epoch {epoch+1}: Early stopping triggered."); break
    
    progress_bar_st.empty(); training_history['train_time'] = time.time() - start_time
    status_text_st.text(f"Training complete! Total time: {get_time_string(training_history['train_time'])}.")
    return model, training_history

def generate_fgsm_adversarial(model: nn.Module, image_norm_batch_tensor: torch.Tensor,
                               label_tensor: torch.Tensor, epsilon: float, device: torch.device):
    model.eval() 
    if not image_norm_batch_tensor.requires_grad:
        image_norm_batch_tensor.requires_grad_(True)

    output = model(image_norm_batch_tensor)
    loss = F.cross_entropy(output, label_tensor)
    model.zero_grad() 
    if image_norm_batch_tensor.grad is not None: image_norm_batch_tensor.grad.zero_()
    loss.backward()
    data_grad = image_norm_batch_tensor.grad.data 
    sign_data_grad = data_grad.sign() 
    perturbed_image_norm_batch = image_norm_batch_tensor + epsilon * sign_data_grad
    
    #FGSM does not strictly require clipping to original min/max of normalized image if the model handles it,
    #but for GTSRB and common practice it's good. Note: epsilon should be chosen carefully
    #to ensure perturbed values remain somewhat meaningful for the normalization range.
    # For general robustness, it is better to clip to the theoretical min/max of the normalized space
    # if known, or empirically. Here we clip to the original image's specific normalized range.
    for i in range(perturbed_image_norm_batch.size(0)):
        min_val = torch.min(image_norm_batch_tensor[i]).item() 
        max_val = torch.max(image_norm_batch_tensor[i]).item() 
        perturbed_image_norm_batch[i] = torch.clamp(perturbed_image_norm_batch[i], min_val, max_val)
    
    return perturbed_image_norm_batch, sign_data_grad

def generate_random_noise_adversarial(image_norm_tensor: torch.Tensor,
                                      epsilon: float, device: torch.device):
    # For this operation use random torch seed to enable randomness
    torch.manual_seed(np.random.default_rng().integers(0, 2**32 - 1))
    noise = (torch.rand_like(image_norm_tensor) * 2 - 1).to(device) # Noise in [-1, 1]
    scaled_noise = epsilon * noise # Scale noise by epsilon
    perturbed_image_norm = image_norm_tensor + scaled_noise
    
    # Clip to the original image's specific normalized range.
    min_val = torch.min(image_norm_tensor).item() 
    max_val = torch.max(image_norm_tensor).item() 
    perturbed_image_norm = torch.clamp(perturbed_image_norm, min_val, max_val)
    
    return perturbed_image_norm, scaled_noise

def find_attack_threshold(model: nn.Module, image_norm_tensor_single: torch.Tensor, true_label_idx: int,
                          attack_name: str, device: torch.device, min_eps: float = 0.0, max_eps: float = 0.5,
                          num_binary_search_steps: int = 15, st_status_area=None):
    model.eval()
    low = min_eps
    high = max_eps
    best_misclass_eps = float('inf')
    found_misclass = False

    for step in range(num_binary_search_steps):
        mid_eps = (low + high) / 2.0
        if st_status_area: st_status_area.info(f"Threshold Search Step {step+1}/{num_binary_search_steps}: Testing ε = {mid_eps:.4f} (Range: [{low:.4f}, {high:.4f}])")

        current_img_for_attack = image_norm_tensor_single.clone().to(device)
        perturbed_image = None

        if attack_name == "fgsm":
            img_batch_for_fgsm = current_img_for_attack.unsqueeze(0).requires_grad_(True)
            label_tensor_fgsm = torch.tensor([true_label_idx], device=device)
            perturbed_batch, _ = generate_fgsm_adversarial(model, img_batch_for_fgsm, label_tensor_fgsm, mid_eps, device)
            perturbed_image = perturbed_batch.squeeze(0)
        elif attack_name == "random_noise":
            perturbed_image, _ = generate_random_noise_adversarial(current_img_for_attack, mid_eps, device)
        else:
            raise ValueError(f"Unknown attack_name for threshold search: {attack_name}")

        with torch.no_grad():
            output = model(perturbed_image.unsqueeze(0))
            _, pred_idx = torch.max(output, 1)

        if pred_idx.item() != true_label_idx:
            found_misclass = True
            best_misclass_eps = mid_eps
            high = mid_eps # Misclassified, so try smaller epsilon
        else:
            low = mid_eps # Not misclassified, so try larger epsilon
        
        if (high - low) < 1e-5 : break # Sufficient precision
            
    if found_misclass: return best_misclass_eps
    
    # If binary search didn't find misclassification, check max_eps explicitly
    if st_status_area: st_status_area.info(f"Threshold Search: Checking max ε = {max_eps:.4f}")
    current_img_for_attack_max = image_norm_tensor_single.clone().to(device)
    if attack_name == "fgsm":
        img_batch_for_fgsm_max = current_img_for_attack_max.unsqueeze(0).requires_grad_(True)
        label_tensor_fgsm_max = torch.tensor([true_label_idx], device=device)
        perturbed_batch_max, _ = generate_fgsm_adversarial(model, img_batch_for_fgsm_max, label_tensor_fgsm_max, max_eps, device)
        perturbed_image_max = perturbed_batch_max.squeeze(0)
    elif attack_name == "random_noise":
        perturbed_image_max, _ = generate_random_noise_adversarial(current_img_for_attack_max, max_eps, device)
    
    with torch.no_grad():
        output_max = model(perturbed_image_max.unsqueeze(0))
        _, pred_idx_max = torch.max(output_max, 1)
    if pred_idx_max.item() != true_label_idx: return max_eps
    
    return None # No misclassification found even at max_eps

def apply_custom_perturbation(image_unnorm_batch: torch.Tensor, location: tuple, patch_shape: tuple, color_rgb_255: tuple, intensity: float) -> torch.Tensor:
    perturbed_batch = image_unnorm_batch.clone() 
    for i in range(perturbed_batch.size(0)): 
        single_img_unnorm_tensor = perturbed_batch[i] 
        pil_img = transforms.ToPILImage()(single_img_unnorm_tensor.cpu()) 
        draw = ImageDraw.Draw(pil_img, 'RGBA') # Use RGBA to handle intensity as alpha
        x_center, y_center = location; patch_width, patch_height = patch_shape
        # Calculate top-left corner of the patch
        left = max(0, int(x_center - patch_width // 2)); top = max(0, int(y_center - patch_height // 2))
        right = min(pil_img.width, left + patch_width); bottom = min(pil_img.height, top + patch_height)
        
        actual_patch_width = right - left
        actual_patch_height = bottom - top

        if actual_patch_width > 0 and actual_patch_height > 0:
            color_rgba = (*color_rgb_255, int(255 * intensity)) # Convert intensity to alpha (0-255)
            patch_img = Image.new('RGBA', (actual_patch_width, actual_patch_height), color_rgba)
            # Paste the patch onto the image using alpha blending
            pil_img.paste(patch_img, (left, top), patch_img) 
        
        perturbed_batch[i] = transforms.ToTensor()(pil_img).to(image_unnorm_batch.device)
    return perturbed_batch

def run_one_pixel_attack(model: nn.Module, image_unnorm_tensor: torch.Tensor, true_label_idx: int,
                         normalize_transform: transforms.Compose, target_label_idx: int = None, # Changed to transforms.Compose
                         max_pixels_to_change: int = 1, pop_size: int = 40, max_iter: int = 30,
                         F_de: float = 0.5, CR_de: float = 0.9, device: torch.device = 'cpu', 
                         st_status_area=None):
    model.eval()
    img_c, img_h, img_w = image_unnorm_tensor.shape
    # Each pixel needs 5 params: x, y, r, g, b
    param_dim = 5 * max_pixels_to_change

    # Initialize population: [pop_size, param_dim]
    # x, y coordinates are scaled to image dimensions
    # r, g, b values are scaled to [0, 1]
    population = np.random.rand(pop_size, param_dim)
    population[:, 0:param_dim:5] *= (img_w - 1) # x-coordinates
    population[:, 1:param_dim:5] *= (img_h - 1) # y-coordinates
    # r, g, b are already in [0, 1] from np.random.rand

    def evaluate_population_fitness(current_population_params): 
        perturbed_images_unnorm_list = []
        for candidate_params_row in current_population_params:
            img_perturbed_unnorm = image_unnorm_tensor.clone() # Start with original unnormalized image
            pixels = candidate_params_row.reshape(max_pixels_to_change, 5)
            for p_idx in range(max_pixels_to_change):
                x = int(round(pixels[p_idx, 0])); y = int(round(pixels[p_idx, 1]))
                # Ensure x, y are within bounds (can happen due to DE operations)
                x = np.clip(x, 0, img_w - 1)
                y = np.clip(y, 0, img_h - 1)
                r, g, b = pixels[p_idx, 2], pixels[p_idx, 3], pixels[p_idx, 4]
                # Modify the pixel values on the unnormalized image tensor
                img_perturbed_unnorm[0, y, x] = np.clip(r, 0, 1)
                img_perturbed_unnorm[1, y, x] = np.clip(g, 0, 1)
                img_perturbed_unnorm[2, y, x] = np.clip(b, 0, 1)
            perturbed_images_unnorm_list.append(img_perturbed_unnorm)
        
        if not perturbed_images_unnorm_list: return np.array([]), np.array([]), np.array([]), torch.tensor([])
        
        # Apply the full normalization transform (which should be a Compose object)
        # Convert tensor to PIL Image before applying normalize_transform
        transformed_tensors_list = []
        for img_u_single in perturbed_images_unnorm_list:
            img_u_single_pil = transforms.ToPILImage()(img_u_single.cpu()) # Convert tensor to PIL
            transformed_tensors_list.append(normalize_transform(img_u_single_pil)) # Apply transform to PIL
        batch_norm_tensor_eval = torch.stack(transformed_tensors_list).to(device)
        
        with torch.no_grad():
            outputs_eval = model(batch_norm_tensor_eval)
            if not isinstance(outputs_eval, torch.Tensor) or outputs_eval.ndim < 2:
                 err_msg = f"One-Pixel Error: Model output shape/type: {type(outputs_eval)}, {outputs_eval.shape if isinstance(outputs_eval, torch.Tensor) else 'N/A'}"
                 if st_status_area: st_status_area.error(err_msg)
                 else: st.error(err_msg)
                 return np.array([-float('inf')] * len(current_population_params)), np.array([-1] * len(current_population_params)), np.array([False] * len(current_population_params)), torch.stack(perturbed_images_unnorm_list)

            probs_eval = F.softmax(outputs_eval, dim=1)
            predicted_indices_eval = torch.argmax(probs_eval, dim=1).cpu().numpy()

            if target_label_idx is not None: # Targeted attack
                fitness_scores_eval = probs_eval[:, target_label_idx].cpu().numpy()
                successful_attacks_eval = (predicted_indices_eval == target_label_idx)
            else: # Untargeted attack
                # Fitness is probability of *not* being the true class
                fitness_scores_eval = 1.0 - probs_eval[:, true_label_idx].cpu().numpy()
                successful_attacks_eval = (predicted_indices_eval != true_label_idx)
        return fitness_scores_eval, predicted_indices_eval, successful_attacks_eval, torch.stack(perturbed_images_unnorm_list)

    best_overall_fitness = -float('inf'); best_solution_params = None 
    best_perturbed_unnorm_image = None; best_prediction_idx = -1
    
    # Initial evaluation of the population
    fitness_scores, predicted_indices, successful_attacks, pop_images_unnorm_tensors = evaluate_population_fitness(population)
    if fitness_scores.size == 0: 
        msg = "One-Pixel Attack: Initial population evaluation failed."
        if st_status_area: st_status_area.error(msg);
        else: st.error(msg); return None, -1, None

    for generation in range(max_iter):
        if st_status_area: st_status_area.info(f"One-Pixel Attack: Generation {generation+1}/{max_iter}")
        new_population_members_list = [] # To store members for the next generation
        
        for i in range(pop_size): # For each member in the current population
            # --- Differential Evolution ---
            # 1. Mutation
            idxs = [idx for idx in range(pop_size) if idx != i]
            a, b, c = population[np.random.choice(idxs, 3, replace=False)] # Select 3 distinct members
            
            mutant_vector = np.clip(a + F_de * (b - c), 0, 1) # General mutation for color values
            # Specific mutation for x, y coordinates (ensure they stay within bounds)
            mutant_vector[0:param_dim:5] = np.clip(a[0:param_dim:5] + F_de * (b[0:param_dim:5] - c[0:param_dim:5]), 0, img_w - 1)
            mutant_vector[1:param_dim:5] = np.clip(a[1:param_dim:5] + F_de * (b[1:param_dim:5] - c[1:param_dim:5]), 0, img_h - 1)
            
            # 2. Crossover (Binomial)
            trial_vector = np.zeros_like(population[i]); j_rand = np.random.randint(0, param_dim) # Ensure at least one param from mutant
            for j_param_idx in range(param_dim): 
                if np.random.rand() < CR_de or j_param_idx == j_rand:
                    trial_vector[j_param_idx] = mutant_vector[j_param_idx]
                else:
                    trial_vector[j_param_idx] = population[i, j_param_idx]
            
            # 3. Selection
            # Evaluate the trial vector
            trial_fitness_score_arr, trial_pred_idx_arr, trial_successful_arr, trial_img_unnorm_tensor_arr = evaluate_population_fitness(trial_vector.reshape(1, -1))
            
            if trial_fitness_score_arr.size == 0: # Evaluation failed for trial vector
                new_population_members_list.append(population[i]) # Keep original member
                continue

            trial_fitness_score_val = trial_fitness_score_arr[0]
            if trial_fitness_score_val > fitness_scores[i]: # If trial vector is better
                new_population_members_list.append(trial_vector)
                fitness_scores[i] = trial_fitness_score_val # Update fitness score for this population member
                predicted_indices[i] = trial_pred_idx_arr[0]
                successful_attacks[i] = trial_successful_arr[0]
                pop_images_unnorm_tensors[i] = trial_img_unnorm_tensor_arr[0] # Update the image tensor
            else: # Keep the original member
                new_population_members_list.append(population[i])
        
        population = np.array(new_population_members_list) # Update population for next generation
        
        # Check for best solution so far in this generation
        current_gen_best_idx = np.argmax(fitness_scores)
        if fitness_scores[current_gen_best_idx] > best_overall_fitness:
            best_overall_fitness = fitness_scores[current_gen_best_idx]
            best_solution_params = population[current_gen_best_idx]
            best_perturbed_unnorm_image = pop_images_unnorm_tensors[current_gen_best_idx]
            best_prediction_idx = predicted_indices[current_gen_best_idx]
        
        # Early stopping if a successful attack is found
        if successful_attacks[current_gen_best_idx]:
            if st_status_area: st_status_area.success(f"One-Pixel Attack: Successful attack found at generation {generation+1}!")
            break 
    
    if st_status_area: st_status_area.empty() # Clear status message
    
    attack_details = None
    if best_solution_params is not None:
        pixels_data = best_solution_params.reshape(max_pixels_to_change, 5)
        coords = [(int(round(pixels_data[p,0])), int(round(pixels_data[p,1]))) for p in range(max_pixels_to_change)]
        colors_rgb01 = [tuple(pixels_data[p, 2:5]) for p in range(max_pixels_to_change)]
        attack_details = {'pixel_coords': coords, 'pixel_colors_rgb_01': colors_rgb01}

    return best_perturbed_unnorm_image, best_prediction_idx, attack_details

def visualize_sample_images(dataset: Dataset, class_names_map: dict, num_samples: int = 3):
    if not dataset: print("Warning: Dataset not available for visualization."); return None
    labels_list = _get_dataset_labels(dataset)
    unique_labels_in_dataset = sorted(list(set(map(int, labels_list))))
    temp_indices_by_class = {label_id: [] for label_id in unique_labels_in_dataset}
    for i, label_item in enumerate(labels_list): temp_indices_by_class[int(label_item)].append(i)
    class_samples = {}
    for label_id in unique_labels_in_dataset:
        class_samples[label_id] = []
        indices_for_class = temp_indices_by_class.get(label_id, [])
        if not indices_for_class: continue 
        samples_to_take_indices = random.sample(indices_for_class, min(len(indices_for_class), num_samples))
        for idx in samples_to_take_indices: image, _ = dataset[idx]; class_samples[label_id].append(image)
    if not class_samples: print("Warning: No samples collected for visualization."); return None
    sorted_class_samples_items = sorted([item for item in class_samples.items() if item[1]]) # Filter out classes with no samples
    num_classes_with_samples = len(sorted_class_samples_items)
    if num_classes_with_samples == 0: return None
    fig_width = num_samples * 2.0; fig_height = num_classes_with_samples * 2.2 # Adjusted for better layout
    fig, axes = plt.subplots(num_classes_with_samples, num_samples, figsize=(fig_width, fig_height), squeeze=False)
    for i, (class_id, samples) in enumerate(sorted_class_samples_items):
        class_name_full = class_names_map.get(class_id, f"Class {class_id}")
        for j_img_idx, image_tensor in enumerate(samples): 
            ax = axes[i, j_img_idx]; img_np = image_tensor.permute(1, 2, 0).cpu().numpy() 
            ax.imshow(np.clip(img_np, 0, 1)); ax.axis('off')
            if j_img_idx == 0: ax.set_title(f"{class_id}: {class_name_full[:30]}{'...' if len(class_name_full)>30 else ''}", fontsize=8, loc='left', wrap=True)
    plt.tight_layout(pad=0.2, h_pad=0.5, w_pad=0.5); return fig

def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device):
    model.eval(); all_preds = []; all_labels = []
    with torch.no_grad():
        for inputs, labels_batch in test_loader:
            inputs, labels_batch = inputs.to(device), labels_batch.to(device)
            outputs = model(inputs); _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels_batch.cpu().numpy())
    all_preds_np = np.array(all_preds); all_labels_np = np.array(all_labels)
    accuracy = np.mean(all_preds_np == all_labels_np) if len(all_labels_np) > 0 else 0.0
    unique_classes = sorted(list(set(map(int,all_labels_np)))) # Ensure unique classes are integers
    if not unique_classes: return accuracy, np.array([]), {}, [] # Handle empty test set or no labels
    cm = confusion_matrix(all_labels_np, all_preds_np, labels=unique_classes) # Use unique_classes for labels
    class_accuracy = {}
    for class_id_idx, class_id_val in enumerate(unique_classes):
        correct_predictions = cm[class_id_idx, class_id_idx]
        total_instances = np.sum(cm[class_id_idx, :])
        class_accuracy[class_id_val] = correct_predictions / total_instances if total_instances > 0 else 0.0
    return accuracy, cm, class_accuracy, unique_classes

def plot_confusion_matrix(cm: np.ndarray, all_class_names_map: dict, actual_class_ids_in_cm: list):
    # Ensure class IDs are integers for lookup
    labels_for_plot = [all_class_names_map.get(int(class_id), f"C{class_id}") for class_id in actual_class_ids_in_cm]
    
    if not labels_for_plot or cm.shape[0] != len(labels_for_plot) or cm.shape[1] != len(labels_for_plot):
        print(f"Warning: Mismatch in CM dimensions ({cm.shape}) and labels ({len(labels_for_plot)}). Using generic labels.")
        labels_for_plot_x = [f"Pred C{i}" for i in range(cm.shape[1])] 
        labels_for_plot_y = [f"True C{i}" for i in range(cm.shape[0])]
    else: labels_for_plot_x = labels_for_plot; labels_for_plot_y = labels_for_plot

    fig = px.imshow(cm, x=labels_for_plot_x, y=labels_for_plot_y, color_continuous_scale='Viridis',
                    labels=dict(x="Predicted Class", y="True Class", color="Count"), text_auto=True) # text_auto for values on cells
    fig.update_layout(title_text="Confusion Matrix", xaxis_tickangle=-70, yaxis_autorange="reversed", 
                      height=max(500, 25 * len(labels_for_plot_y) + 150), width=max(600, 25 * len(labels_for_plot_x) + 200)) # Adjust size dynamically
    return fig

if __name__ == '__main__':
    show_module2()
