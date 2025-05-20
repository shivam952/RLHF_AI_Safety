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

# Attempt to import get_data_path from a .utils module,
# otherwise define a placeholder for standalone execution.
try:
    from .utils import get_data_path
except ImportError:
    def get_data_path():
        """
        Placeholder implementation for get_data_path.
        Returns a 'data' directory in the current working directory.
        Creates the directory if it doesn't exist.
        """
        data_dir = os.path.join(os.getcwd(), "data")
        os.makedirs(data_dir, exist_ok=True)
        # This print is for clarity when the placeholder is used.
        # print(f"Placeholder: get_data_path() is returning: {data_dir}")
        return data_dir

DATA_PATH = get_data_path()
SAVED_MODELS_ROOT_DIR = os.path.join(DATA_PATH, "saved_gtsrb_models")
os.makedirs(SAVED_MODELS_ROOT_DIR, exist_ok=True)


# Function to get the best available device (CUDA, MPS, or CPU)
def get_device():
    """
    Intelligently selects and returns the best available PyTorch device.
    Prioritizes CUDA, then MPS (for Apple Silicon), then CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

# Set random seeds for reproducibility
def set_random_seed(seed: int):
    """
    Sets random seeds for PyTorch, NumPy, and Python's random module
    to ensure reproducibility of experiments.

    Args:
        seed (int): The seed value.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # Necessary for multi-GPU setups
    np.random.seed(seed)
    random.seed(seed)
    # For full reproducibility, especially on CUDA, certain operations
    # need to be deterministic.
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Define the CNN model for traffic sign classification
class TrafficSignNet(nn.Module):
    def __init__(self, num_classes: int = 43):
        """
        Initializes the TrafficSignNet.

        The network architecture consists of three convolutional blocks followed by
        two fully connected layers. Max pooling is applied after each convolutional layer.
        Dropout is used before the final classification layer to reduce overfitting.

        Args:
            num_classes (int): The number of output classes (e.g., 43 for GTSRB).
        """
        super(TrafficSignNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the TrafficSignNet.

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, 3, 32, 32).

        Returns:
            torch.Tensor: The output tensor of shape (batch_size, num_classes),
                          representing the raw logits for each class.
        """
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Function to create and prepare the GTSRB dataset
def prepare_gtsrb_dataset(data_path_root: str):
    """
    Downloads (if necessary) and prepares the GTSRB dataset using torchvision.
    Applies transformations for training and testing. Also prepares a
    visualization-ready version of the training set.

    Args:
        data_path_root (str): The root directory to store/find the GTSRB dataset.

    Returns:
        tuple: (train_dataset, test_dataset, class_names, viz_train_dataset)
               Returns (None, None, None, None) on failure.
    """
    train_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.3403, 0.3121, 0.3214], std=[0.2724, 0.2608, 0.2669])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.3403, 0.3121, 0.3214], std=[0.2724, 0.2608, 0.2669])
    ])

    # Transformation for visualization (minimal: resize and ToTensor)
    viz_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])

    try:
        train_dataset = datasets.GTSRB(
            root=data_path_root, split='train', download=True, transform=train_transform
        )
        test_dataset = datasets.GTSRB(
            root=data_path_root, split='test', download=True, transform=test_transform
        )
        # Create a version of the train dataset for visualization purposes
        # download=False as data should already be there from the first train_dataset call
        viz_train_dataset = datasets.GTSRB(
            root=data_path_root, split='train', download=False, transform=viz_transform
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
        return None, None, None, None

def list_saved_models(models_dir: str) -> list:
    """
    Lists saved PyTorch model files (.pth) from a specified directory.
    Parses filenames to extract metadata like epochs and training date.
    Also checks for corresponding '_history.json' files.

    Args:
        models_dir (str): The directory containing saved model files.

    Returns:
        list: A list of dictionaries, where each dictionary contains
              information about a saved model. Sorted by date, newest first.
    """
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
            has_history = os.path.exists(history_path)

            try:
                dt_obj = datetime.datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                date_display = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                date_display = timestamp_str

            saved_models.append({
                "name": f_name,
                "path": model_path,
                "epochs": epochs,
                "num_classes": num_classes_parsed,
                "date_str": timestamp_str,
                "date_display": date_display,
                "history_path": history_path if has_history else None,
                "has_history": has_history
            })
    saved_models.sort(key=lambda x: x['date_str'], reverse=True)
    return saved_models

# Helper function to get a random image for a class (optimized)
def get_random_image_for_class_optimized(
    viz_train_dataset: Dataset,
    viz_train_samples_by_class: dict,
    target_class_id: int
):
    """
    Gets a single random image tensor for a specific class from a pre-indexed dataset.
    Args:
        viz_train_dataset (Dataset): The visualization-ready training dataset.
        viz_train_samples_by_class (dict): Dict mapping class_id to list of sample indices.
        target_class_id (int): The class ID to sample from.
    Returns:
        torch.Tensor or None: An image tensor or None if class not found/empty.
    """
    if target_class_id not in viz_train_samples_by_class or not viz_train_samples_by_class[target_class_id]:
        return None
    random_original_idx = random.choice(viz_train_samples_by_class[target_class_id])
    image, _ = viz_train_dataset[random_original_idx]
    return image

# Helper function to display top-k class examples
def display_top_k_class_examples(
    top_k_indices: list,
    top_k_probs: list,
    class_names_map: dict,
    viz_train_dataset: Dataset,
    viz_train_samples_by_class: dict,
    section_key_prefix: str
):
    """
    Displays a random training example for each of the top-k predicted classes.
    Args:
        top_k_indices (list): List of predicted class indices (Python ints).
        top_k_probs (list): List of corresponding probabilities (Python floats).
        class_names_map (dict): Mapping of class ID to class name.
        viz_train_dataset (Dataset): Training dataset prepared for visualization.
        viz_train_samples_by_class (dict): Pre-indexed samples by class.
        section_key_prefix (str): A unique prefix for streamlit keys in this section.
    """
    st.markdown(f"##### Examples of Predicted Classes from Training Set")
    num_to_show = min(len(top_k_indices), 3)
    if num_to_show == 0:
        st.caption("No predictions to show examples for.")
        return

    cols = st.columns(num_to_show)
    for i in range(num_to_show):
        class_id = top_k_indices[i]
        class_prob = top_k_probs[i]
        class_name = class_names_map.get(class_id, f"Unknown: {class_id}")
        
        with cols[i]:
            example_img_tensor = get_random_image_for_class_optimized(
                viz_train_dataset,
                viz_train_samples_by_class,
                class_id
            )
            if example_img_tensor is not None:
                img_display_np = example_img_tensor.permute(1, 2, 0).cpu().numpy()
                fig, ax = plt.subplots(figsize=(2.5, 2.5)) # Slightly larger for clarity
                ax.imshow(np.clip(img_display_np, 0, 1))
                ax.set_title(f"{class_name}\n({class_prob:.1%})", fontsize=8)
                ax.axis('off')
                st.pyplot(fig)
            else:
                st.caption(f"No sample found for {class_name}", key=f"{section_key_prefix}_example_class_{class_id}_nocaption_{i}")


# Main function to show the module
def show_module3():
    # --- Sidebar for Global Settings ---
    st.sidebar.header("Global Settings")
    user_seed = st.sidebar.number_input(
        "Set Master Random Seed", value=42, step=1, min_value=0,
        help="Controls random initialization for PyTorch, NumPy, and Python's random module for reproducibility."
    )
    set_random_seed(user_seed)

    device_info = []
    if torch.cuda.is_available(): device_info.append(f"✅ CUDA (GPU) available: {torch.cuda.get_device_name(0)}\n")
    else: device_info.append("❌ CUDA (GPU) not available\n")
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): device_info.append("✅ MPS (Apple Silicon GPU) available\n")
    else: device_info.append("❌ MPS (Apple Silicon GPU) not available\n")
    device_info.append("✅ CPU is always available\n")
    st.sidebar.markdown("### Hardware Detection"); st.sidebar.info("\n".join(device_info))
    device = get_device(); st.sidebar.success(f"Using device: {device.type.upper()}")

    st.title("Module 3: Robustness of AI Models & Adversarial Attacks")
    st.markdown("Explore model robustness, train classifiers, and delve into adversarial examples.")

    # --- Section 1: Dataset Preparation ---
    st.header("🔍 1. Dataset Preparation")
    dataset_path_root = os.path.join(DATA_PATH, 'gtsrb_torchvision')
    os.makedirs(dataset_path_root, exist_ok=True)

    with st.container(border=True):
        st.markdown("### The German Traffic Sign Recognition Benchmark (GTSRB)")
        if st.button("Prepare GTSRB Dataset via Torchvision", type="primary", key="prepare_dataset_btn"):
            with st.spinner("Preparing dataset via Torchvision... This may take a few minutes for the first download."):
                # Modified to get viz_train_dataset as well
                train_dataset, test_dataset, class_names, viz_train_dataset = prepare_gtsrb_dataset(dataset_path_root)
                if train_dataset and test_dataset and class_names and viz_train_dataset:
                    st.session_state.train_dataset = train_dataset
                    st.session_state.test_dataset = test_dataset
                    st.session_state.class_names = class_names
                    st.session_state.viz_train_dataset = viz_train_dataset # Store viz-ready train set
                    st.session_state.datasets_prepared = True
                    st.session_state.initial_samples_shown = False
                    st.success("GTSRB dataset prepared successfully using Torchvision!")

                    # Pre-index samples from viz_train_dataset by class for faster lookups later
                    samples_by_class = {}
                    for i in range(len(viz_train_dataset)):
                        _, label = viz_train_dataset[i]
                        label_item = label.item() if isinstance(label, torch.Tensor) else label
                        if label_item not in samples_by_class: samples_by_class[label_item] = []
                        samples_by_class[label_item].append(i)
                    st.session_state.viz_train_samples_by_class = samples_by_class
                    st.info("Pre-indexed visualization samples for quick display.")

                    try:
                        signnames_url = "https://raw.githubusercontent.com/georgesung/traffic_sign_classification_german/master/signnames.csv"
                        pd.read_csv(signnames_url)
                        st.info("Successfully fetched descriptive class names for GTSRB.")
                    except Exception:
                        st.warning("Could not fetch descriptive class names. Using generic class names.")
                else:
                    st.error("Dataset preparation failed. Please check the console for errors.")
                    st.session_state.datasets_prepared = False

        if 'datasets_prepared' in st.session_state and st.session_state.datasets_prepared:
            st.success("Dataset is ready.")
            st.markdown(f"**Training set size:** {len(st.session_state.train_dataset)} images")
            st.markdown(f"**Test set size:** {len(st.session_state.test_dataset)} images")
            st.markdown(f"**Number of classes:** {len(st.session_state.class_names)}")
            if 'viz_train_dataset' in st.session_state:
                 st.markdown(f"**Visualization Training set size:** {len(st.session_state.viz_train_dataset)} images (used for some displays)")


    # --- Section 1.5: Dataset Inspection ---
    if 'datasets_prepared' in st.session_state and st.session_state.datasets_prepared:
        st.header("🧐 1.5. Dataset Inspection")
        with st.container(border=True):
            st.markdown("### Visualizing Samples from Each Class")
            if 'viz_train_dataset' not in st.session_state:
                st.warning("Visualization dataset not available. Please prepare dataset in Section 1.")
            else:
                if 'initial_samples_shown' not in st.session_state or not st.session_state.initial_samples_shown:
                    with st.spinner("Loading initial class samples (default 3 per class)..."):
                        fig_auto = visualize_sample_images(st.session_state.viz_train_dataset, st.session_state.class_names, num_samples=3) # Default to 3 for speed
                        if fig_auto: 
                            st.pyplot(fig_auto)
                        else: 
                            st.warning("Could not generate initial sample image visualization.")
                        st.session_state.initial_samples_shown = True

                num_samples_to_show_slider = 5
                if st.button("Refresh Class Samples Display", key="show_class_samples_btn_refresh"):
                    with st.spinner(f"Loading {num_samples_to_show_slider} class samples..."):
                        fig_manual = visualize_sample_images(st.session_state.viz_train_dataset, st.session_state.class_names, num_samples=num_samples_to_show_slider)
                        if fig_manual: 
                            st.pyplot(fig_manual)
                        else: 
                            st.warning("Could not generate sample image visualization.")

    # --- Section 2: Model Management (Load/Save) ---
    st.header("💾 2. Model Management")
    with st.container(border=True):
        st.markdown("### Load a Previously Saved Model")
        saved_model_files = list_saved_models(SAVED_MODELS_ROOT_DIR)

        if not saved_model_files:
            st.info(f"No saved models found in '{SAVED_MODELS_ROOT_DIR}'. Train a new model or check the directory.")
        else:
            model_options_display = [f"{info['name']} (Epochs: {info['epochs']}, Trained: {info['date_display']}) {'[History Available]' if info['has_history'] else ''}" for info in saved_model_files]
            selected_model_display_name = st.selectbox("Select a model to load:", options=model_options_display, key="load_model_select")
            
            selected_model_info = None
            for info in saved_model_files: # Find the full info dict for the selected display name
                 if f"{info['name']} (Epochs: {info['epochs']}, Trained: {info['date_display']}) {'[History Available]' if info['has_history'] else ''}" == selected_model_display_name:
                    selected_model_info = info
                    break

            if st.button("Load Selected Model", type="primary", key="load_saved_model_btn"):
                if 'datasets_prepared' not in st.session_state or not st.session_state.datasets_prepared:
                    st.error("Please prepare the dataset (Section 1) before loading a model.")
                elif selected_model_info:
                    selected_model_path = selected_model_info['path']
                    num_classes_from_map = len(st.session_state.class_names)

                    try:
                        model_instance_load = TrafficSignNet(num_classes=num_classes_from_map)
                        model_instance_load.load_state_dict(torch.load(selected_model_path, map_location=device))
                        model_instance_load.to(device); model_instance_load.eval()

                        st.session_state.traffic_model = model_instance_load
                        st.session_state.model_trained = True
                        st.session_state.loaded_model_name = selected_model_display_name
                        st.session_state.pop('training_history', None) # Clear previous history

                        if selected_model_info['history_path']:
                            try:
                                with open(selected_model_info['history_path'], 'r') as f:
                                    loaded_history = json.load(f)
                                st.session_state.training_history = loaded_history
                                st.info("Associated training history loaded.")
                            except Exception as e_hist:
                                st.warning(f"Could not load training history: {e_hist}")
                        else:
                            st.info("No training history file found for this model.")
                        
                        st.success(f"Model '{selected_model_display_name}' loaded successfully!")
                    except Exception as e:
                        st.error(f"Error loading model: {e}. Ensure architecture and class count match.")
        
        if 'loaded_model_name' in st.session_state:
            st.success(f"Active model: **{st.session_state.loaded_model_name}**")
        elif 'model_trained' in st.session_state and st.session_state.model_trained and 'training_history' in st.session_state:
             st.info("Active model: **Newly trained model (this session)**.")

        # Display training history plots if a model is active and history is available
        if st.session_state.get('model_trained') and st.session_state.get('training_history'):
            history = st.session_state.training_history
            if history.get('train_loss') and history.get('val_loss'): # Check if history is valid
                st.markdown("#### Training History of Active Model")
                fig_metrics = go.Figure()
                epochs_ran = list(range(1, len(history['train_loss']) + 1))
                fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=history['train_loss'], mode='lines+markers', name='Training Loss'))
                fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=history['val_loss'], mode='lines+markers', name='Validation Loss'))
                fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=history.get('train_acc', []), mode='lines+markers', name='Training Accuracy', yaxis='y2'))
                fig_metrics.add_trace(go.Scatter(x=epochs_ran, y=history.get('val_acc', []), mode='lines+markers', name='Validation Accuracy', yaxis='y2'))
                fig_metrics.update_layout(
                    title='Loaded/Current Training and Validation Metrics', xaxis_title='Epoch',
                    yaxis_title='Loss', yaxis2=dict(title='Accuracy', overlaying='y', side='right', range=[0,1]), height=450
                )
                st.plotly_chart(fig_metrics, use_container_width=True)


    # --- Section 3: Model Training ---
    st.header("🛠️ 3. Model Training")
    with st.container(border=True):
        st.markdown("### Train a New Traffic Sign Classifier")
        if 'datasets_prepared' not in st.session_state or not st.session_state.datasets_prepared:
            st.warning("Please prepare the dataset (Section 1) before training a model.")
        else:
            col1, col2 = st.columns(2)
            with col1: num_epochs = st.slider("Epochs", 1, 50, 10); train_split_percentage = st.slider("Train %", 10, 90, 80, 5)
            with col2: use_pretrained_simulation = st.checkbox("Simulate Training", False); patience_epochs = st.number_input("Early Stop Patience", 1, 20, 5)

            train_dataset_full = st.session_state.train_dataset
            class_names_map = st.session_state.class_names
            train_size = int(len(train_dataset_full) * (train_split_percentage / 100))
            val_size = len(train_dataset_full) - train_size

            if train_size > 0 and val_size > 0:
                train_subset, val_subset = random_split(train_dataset_full, [train_size, val_size], generator=torch.Generator().manual_seed(user_seed))
                dl_num_workers = 2 if os.name == 'posix' else 0; pin_mem = device.type == 'cuda'
                train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=dl_num_workers, pin_memory=pin_mem)
                val_loader = DataLoader(val_subset, batch_size=64, shuffle=False, num_workers=dl_num_workers, pin_memory=pin_mem)
                model_instance_train = TrafficSignNet(num_classes=len(class_names_map)).to(device)

                if st.button("Train New Model", type="primary", key="train_model_btn"):
                    st.session_state.pop('traffic_model', None); st.session_state.pop('training_history', None)
                    st.session_state.pop('loaded_model_name', None); st.session_state.model_trained = False
                    if use_pretrained_simulation:
                        st.info("Simulating training..."); time.sleep(1)
                        st.session_state.traffic_model = model_instance_train; st.success("Simulated model ready!")
                        st.session_state.model_trained = True; epochs_sim = list(range(1, 11))
                        st.session_state.training_history = {
                            'train_loss': [0.9 - i*0.08 for i in epochs_sim], 'val_loss': [0.95 - i*0.07 for i in epochs_sim],
                            'train_acc': [0.7 + i*0.025 for i in epochs_sim], 'val_acc': [0.65 + i*0.028 for i in epochs_sim]
                        }
                    else:
                        with st.spinner(f"Training model on {device.type.upper()}..."):
                            trained_model, history = train_model(model_instance_train, train_loader, val_loader, num_epochs, device, patience_epochs)
                            st.success("Model training complete!")
                            st.session_state.traffic_model = trained_model
                            st.session_state.training_history = history
                            st.session_state.model_trained = True
                
                # Display training history plots - this is now handled by the unified plot display in Section 2
                # if 'model_trained' in st.session_state and ... (this block can be simplified/removed here if covered above)
                # However, keeping a specific display here for *just completed* training is fine.
                if st.session_state.get('model_trained') and 'training_history' in st.session_state and not st.session_state.get('loaded_model_name'): # Show if newly trained
                    st.markdown("#### Current Training Session Metrics")
                    history = st.session_state.training_history
                    fig_metrics_train = go.Figure() # Use a different key for this plot if section 2 also plots
                    epochs_ran = list(range(1, len(history['train_loss']) + 1))
                    fig_metrics_train.add_trace(go.Scatter(x=epochs_ran, y=history['train_loss'], mode='lines+markers', name='Training Loss'))
                    # ... (add other traces as before) ...
                    fig_metrics_train.add_trace(go.Scatter(x=epochs_ran, y=history['val_loss'], mode='lines+markers', name='Validation Loss'))
                    fig_metrics_train.add_trace(go.Scatter(x=epochs_ran, y=history.get('train_acc', []), mode='lines+markers', name='Training Accuracy', yaxis='y2'))
                    fig_metrics_train.add_trace(go.Scatter(x=epochs_ran, y=history.get('val_acc', []), mode='lines+markers', name='Validation Accuracy', yaxis='y2'))
                    fig_metrics_train.update_layout(title='Current Training and Validation Metrics', xaxis_title='Epoch', yaxis_title='Loss', yaxis2=dict(title='Accuracy', overlaying='y', side='right', range=[0,1]), height=450)
                    st.plotly_chart(fig_metrics_train, use_container_width=True, key="current_train_metrics_plot")


                    if not use_pretrained_simulation and st.session_state.get('traffic_model'):
                        if st.button("Save This Trained Model", key="save_current_model_btn"):
                            current_time_str = time.strftime("%Y%m%d_%H%M%S")
                            epochs_completed = len(history['train_loss'])
                            num_classes_model = st.session_state.traffic_model.fc2.out_features
                            model_filename = f"gtsrb_model_epochs{epochs_completed}_classes{num_classes_model}_{current_time_str}.pth"
                            model_save_path = os.path.join(SAVED_MODELS_ROOT_DIR, model_filename)
                            history_save_path = model_save_path.replace(".pth", "_history.json")
                            try:
                                torch.save(st.session_state.traffic_model.state_dict(), model_save_path)
                                st.success(f"Model saved to: {model_save_path}")
                                with open(history_save_path, 'w') as f:
                                    json.dump(history, f)
                                st.success(f"Training history saved to: {history_save_path}")
                            except Exception as e: st.error(f"Error saving model/history: {e}")
            else: st.error("Not enough data for splitting.")


    # --- Section 4: Model Evaluation ---
    st.header("📊 4. Model Evaluation")
    with st.container(border=True):
        st.markdown("### Evaluating the Model on Unseen Test Data")
        if not st.session_state.get('model_trained'):
            st.warning("Please train or load a model (Sections 2 or 3) before evaluation.")
        elif not st.session_state.get('datasets_prepared'):
            st.warning("Dataset not prepared. Please go to Section 1.")
        else:
            test_dataset_eval = st.session_state.test_dataset
            dl_num_workers_eval = 2 if os.name == 'posix' else 0
            pin_mem_eval = device.type == 'cuda'
            test_loader_eval = DataLoader(test_dataset_eval, batch_size=64, shuffle=False, num_workers=dl_num_workers_eval, pin_memory=pin_mem_eval)

            if st.button("Evaluate Active Model on Test Set", type="primary", key="eval_model_btn"):
                st.session_state.pop('test_accuracy', None); st.session_state.pop('confusion_matrix_data', None)
                st.session_state.pop('class_accuracy_data', None); st.session_state.pop('unique_cm_classes', None)
                with st.spinner(f"Evaluating model on test set using {device.type.upper()}..."):
                    model_to_eval = st.session_state.traffic_model
                    accuracy, cm, class_accuracy, unique_cm_classes = evaluate_model(model_to_eval, test_loader_eval, device)
                    st.session_state.test_accuracy = accuracy; st.session_state.confusion_matrix_data = cm
                    st.session_state.class_accuracy_data = class_accuracy; st.session_state.unique_cm_classes = unique_cm_classes

            if 'test_accuracy' in st.session_state:
                st.success(f"Evaluation complete! Overall Test Accuracy: {st.session_state.test_accuracy:.2%}")
                
                # Display Class-wise Accuracy first
                st.metric("Overall Test Accuracy", f"{st.session_state.test_accuracy:.2%}")
                st.markdown("#### Class-wise Accuracy")
                class_acc_display_data = []
                active_class_ids = st.session_state.get('unique_cm_classes', sorted(st.session_state.class_accuracy_data.keys()))
                for class_id in active_class_ids:
                    acc = st.session_state.class_accuracy_data.get(class_id, "N/A")
                    acc_str = f"{acc:.2%}" if isinstance(acc, float) else acc
                    class_acc_display_data.append({
                        "Class ID": class_id, "Class Name": st.session_state.class_names.get(class_id, f"Unknown {class_id}"), "Accuracy": acc_str
                    })
                st.dataframe(pd.DataFrame(class_acc_display_data), height=400, use_container_width=True)
                
                # Then display Confusion Matrix
                st.markdown("#### Confusion Matrix")
                if 'confusion_matrix_data' in st.session_state and 'unique_cm_classes' in st.session_state:
                    cm_fig = plot_confusion_matrix(st.session_state.confusion_matrix_data, st.session_state.class_names, st.session_state.unique_cm_classes)
                    st.plotly_chart(cm_fig, use_container_width=True)


    # --- Section 5: Adversarial Examples ---
    st.header("⚔️ 5. Adversarial Examples")
    with st.container(border=True):
        st.markdown("### Understanding Adversarial Examples")
        if not st.session_state.get('model_trained'):
            st.warning("Please train or load a model (Sections 2 or 3) before generating adversarial examples.")
        elif not st.session_state.get('datasets_prepared') or 'viz_train_dataset' not in st.session_state or 'viz_train_samples_by_class' not in st.session_state:
            st.warning("Dataset (including visualization parts) not fully prepared (Section 1). This is needed for showing class examples.")
        else:
            model_adv = st.session_state.traffic_model
            class_names_adv = st.session_state.class_names
            test_dataset_adv = st.session_state.test_dataset
            viz_train_dataset_adv = st.session_state.viz_train_dataset # For showing examples
            viz_train_samples_by_class_adv = st.session_state.viz_train_samples_by_class # For optimized sampling

            viz_transform_adv_display = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
            try: # For displaying the chosen test image unnormalized
                viz_test_dataset_display = datasets.GTSRB(root=dataset_path_root, split='test', download=False, transform=viz_transform_adv_display)
            except Exception as e:
                st.error(f"Could not load unnormalized test dataset for adversarial examples display: {e}")
                viz_test_dataset_display = None

            num_test_samples = len(test_dataset_adv)
            if num_test_samples == 0: st.warning("Test dataset is empty."); return # was return before, should be st.stop() or handle gracefully

            selected_idx = st.selectbox(
                "Select a test image to attack:", options=list(range(min(num_test_samples, 200))), # Increased options
                format_func=lambda i: f"Test Image {i} (Label: {class_names_adv.get(test_dataset_adv[i][1], test_dataset_adv[i][1])})",
                key="adv_img_select"
            )

            image_tensor_norm, label_int = test_dataset_adv[selected_idx] # Normalized for model
            image_tensor_display_unnorm = image_tensor_norm # Default if viz_test_dataset_display fails
            if viz_test_dataset_display:
                image_tensor_display_unnorm, _ = viz_test_dataset_display[selected_idx] # Unnormalized for display

            true_class_name = class_names_adv.get(label_int, f"Unknown: {label_int}")

            st.markdown("#### Original Image & Model Prediction")
            col_orig1, col_orig2 = st.columns([1, 2])
            with col_orig1:
                img_display_np_orig = image_tensor_display_unnorm.permute(1, 2, 0).cpu().numpy()
                fig_orig, ax_orig = plt.subplots(figsize=(3,3)); ax_orig.imshow(np.clip(img_display_np_orig,0,1)); ax_orig.set_title(f"Original (Label: {true_class_name})"); ax_orig.axis('off'); st.pyplot(fig_orig)
            
            with col_orig2:
                model_adv.eval()
                with torch.no_grad():
                    output_orig = model_adv(image_tensor_norm.unsqueeze(0).to(device))
                    prob_orig = F.softmax(output_orig, dim=1)
                    top_p_orig, top_class_idx_orig = torch.topk(prob_orig, 3, dim=1)
                predicted_class_idx_orig_scalar = top_class_idx_orig[0][0].item()
                predicted_class_name_orig = class_names_adv.get(predicted_class_idx_orig_scalar, f"Unknown: {predicted_class_idx_orig_scalar}")
                st.markdown(f"**True Class:** {true_class_name}")
                st.markdown(f"**Model's Prediction:** {predicted_class_name_orig} ({top_p_orig[0][0].item():.2%})")
                st.markdown("**Top 3 Predictions (Original):**")
                for i in range(top_p_orig.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_orig[0][i].item())}: {top_p_orig[0][i].item():.2%}")
            
            # Display examples for original predictions
            display_top_k_class_examples(
                top_k_indices=top_class_idx_orig[0].cpu().tolist(),
                top_k_probs=top_p_orig[0].cpu().tolist(),
                class_names_map=class_names_adv,
                viz_train_dataset=viz_train_dataset_adv,
                viz_train_samples_by_class=viz_train_samples_by_class_adv,
                section_key_prefix="adv_orig_pred"
            )
        # Separator

            attack_tabs = st.tabs(["FGSM Attack", "Custom Patch Perturbation"])
            with attack_tabs[0]: # FGSM
                st.markdown("##### Fast Gradient Sign Method (FGSM)")
                epsilon = st.slider("Epsilon (ε)", 0.0, 0.3, 0.05, 0.005, key="fgsm_epsilon")
                if st.button("Generate FGSM Adversarial Example", key="fgsm_generate"):
                    with st.spinner("Generating FGSM adversarial example..."):
                        img_tensor_norm_adv_in = image_tensor_norm.unsqueeze(0).clone().to(device).requires_grad_(True)
                        label_tensor_adv = torch.tensor([label_int], device=device)
                        # For FGSM, model should be in eval typically, but gradients are needed for the image
                        # The generate_fgsm_adversarial function itself doesn't switch modes.
                        # Caller ensures model_adv is already in eval() which is done above.
                        perturbed_image_norm, perturbation_norm_sign = generate_fgsm_adversarial(model_adv, img_tensor_norm_adv_in, label_tensor_adv, epsilon, device)
                        
                        # For display, we need to "unnormalize" the perturbed_image_norm if possible or show normalized
                        # This is complex as FGSM is applied on normalized data. Displaying it directly is common.
                        perturbed_image_display_np = perturbed_image_norm.squeeze(0).cpu().detach().permute(1,2,0).numpy()
                        perturbation_display_np = perturbation_norm_sign.squeeze(0).cpu().detach().permute(1,2,0).numpy()

                        model_adv.eval() # Ensure eval mode for prediction
                        with torch.no_grad():
                            output_adv_fgsm = model_adv(perturbed_image_norm) # perturbed_image_norm is already on device
                            prob_adv_fgsm = F.softmax(output_adv_fgsm, dim=1)
                            top_p_adv_fgsm, top_class_idx_adv_fgsm = torch.topk(prob_adv_fgsm, 3, dim=1)
                        predicted_class_idx_adv_scalar = top_class_idx_adv_fgsm[0][0].item()
                        predicted_class_name_adv_fgsm = class_names_adv.get(predicted_class_idx_adv_scalar, f"Unknown: {predicted_class_idx_adv_scalar}")

                        st.markdown("##### FGSM Attack Results")
                        col_fgsm1, col_fgsm2, col_fgsm3 = st.columns(3)
                        with col_fgsm1: fig_o, ax_o = plt.subplots(figsize=(3,3)); ax_o.imshow(np.clip(img_display_np_orig,0,1)); ax_o.set_title("Original"); ax_o.axis('off'); st.pyplot(fig_o); st.caption(f"Pred: {predicted_class_name_orig}")
                        with col_fgsm2: viz_perturb = (perturbation_display_np - perturbation_display_np.min()) / (perturbation_display_np.max() - perturbation_display_np.min() + 1e-6) ; fig_p, ax_p = plt.subplots(figsize=(3,3)); ax_p.imshow(np.clip(viz_perturb,0,1)); ax_p.set_title(f"Perturbation (ε={epsilon:.3f})"); ax_p.axis('off'); st.pyplot(fig_p); st.caption("Normalized gradient sign")
                        with col_fgsm3: fig_adv_fgsm, ax_adv_fgsm = plt.subplots(figsize=(3,3)); ax_adv_fgsm.imshow(np.clip(perturbed_image_display_np, perturbed_image_display_np.min(), perturbed_image_display_np.max())); ax_adv_fgsm.set_title("Adversarial (FGSM)"); ax_adv_fgsm.axis('off'); st.pyplot(fig_adv_fgsm); st.caption(f"Pred: {predicted_class_name_adv_fgsm}")
                        
                        st.markdown(f"**True Class:** {true_class_name}")
                        if predicted_class_name_adv_fgsm != predicted_class_name_orig: st.error(f"FGSM: Prediction changed from **{predicted_class_name_orig}** to **{predicted_class_name_adv_fgsm}**!")
                        else: st.success(f"FGSM: Prediction remained **{predicted_class_name_adv_fgsm}**.")
                        st.markdown("**Top 3 Predictions (FGSM Adversarial):**")
                        for i in range(top_p_adv_fgsm.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_adv_fgsm[0][i].item())}: {top_p_adv_fgsm[0][i].item():.2%}")
                        
                        display_top_k_class_examples(
                            top_k_indices=top_class_idx_adv_fgsm[0].cpu().tolist(),
                            top_k_probs=top_p_adv_fgsm[0].cpu().tolist(),
                            class_names_map=class_names_adv,
                            viz_train_dataset=viz_train_dataset_adv,
                            viz_train_samples_by_class=viz_train_samples_by_class_adv,
                            section_key_prefix="adv_fgsm_pred"
                        )

            with attack_tabs[1]: # Custom Patch
                st.markdown("##### Custom Patch Perturbation")
                img_h, img_w = image_tensor_display_unnorm.shape[1], image_tensor_display_unnorm.shape[2]
                col_patch1, col_patch2 = st.columns(2)
                with col_patch1: patch_x = st.slider("Patch X", 0, img_w, img_w//2, key="patch_x"); patch_y = st.slider("Patch Y", 0, img_h, img_h//2, key="patch_y"); patch_size = st.slider("Patch Size", 1, min(img_h,img_w)//2, 5,key="patch_size")
                with col_patch2: patch_color_hex = st.color_picker("Patch Color", "#FF0000", key="patch_color"); patch_intensity = st.slider("Patch Intensity", 0.0, 1.0, 0.7, 0.05, key="patch_intensity")
                hex_color = patch_color_hex.lstrip('#'); patch_color_rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

                if st.button("Apply Custom Patch Perturbation", key="custom_patch_generate"):
                    with st.spinner("Applying custom patch and predicting..."):
                        # Apply patch to the UNNORMALIZED display image
                        perturbed_img_tensor_unnorm_patched = apply_custom_perturbation(image_tensor_display_unnorm.unsqueeze(0), (patch_x, patch_y), (patch_size, patch_size), patch_color_rgb, patch_intensity).squeeze(0)
                        
                        # NORMALIZE this patched image before feeding to model
                        # Mean/Std from GTSRB, must match model's training
                        normalize_transform_adv = transforms.Normalize(mean=[0.3403, 0.3121, 0.3214], std=[0.2724, 0.2608, 0.2669])
                        perturbed_img_tensor_norm_patched = normalize_transform_adv(perturbed_img_tensor_unnorm_patched).to(device)

                        model_adv.eval() # Ensure eval mode
                        with torch.no_grad():
                            output_patched = model_adv(perturbed_img_tensor_norm_patched.unsqueeze(0))
                            prob_patched = F.softmax(output_patched, dim=1)
                            top_p_patched, top_class_idx_patched = torch.topk(prob_patched, 3, dim=1)
                        predicted_class_idx_patched_scalar = top_class_idx_patched[0][0].item()
                        predicted_class_name_patched = class_names_adv.get(predicted_class_idx_patched_scalar, f"Unknown: {predicted_class_idx_patched_scalar}")

                        st.markdown("##### Custom Patch Attack Results")
                        col_cust1, col_cust2 = st.columns(2)
                        with col_cust1: fig_o_c, ax_o_c = plt.subplots(figsize=(4,4)); ax_o_c.imshow(np.clip(img_display_np_orig,0,1)); ax_o_c.set_title("Original"); ax_o_c.axis('off'); st.pyplot(fig_o_c); st.caption(f"Pred: {predicted_class_name_orig}")
                        with col_cust2: perturbed_patch_display_np = perturbed_img_tensor_unnorm_patched.cpu().detach().permute(1,2,0).numpy(); fig_adv_c, ax_adv_c = plt.subplots(figsize=(4,4)); ax_adv_c.imshow(np.clip(perturbed_patch_display_np,0,1)); ax_adv_c.set_title("With Custom Patch"); ax_adv_c.axis('off'); st.pyplot(fig_adv_c); st.caption(f"Pred: {predicted_class_name_patched}")
                        
                        st.markdown(f"**True Class:** {true_class_name}")
                        if predicted_class_name_patched != predicted_class_name_orig: st.error(f"Patch: Prediction changed from **{predicted_class_name_orig}** to **{predicted_class_name_patched}**!")
                        else: st.success(f"Patch: Prediction remained **{predicted_class_name_patched}**.")
                        st.markdown("**Top 3 Predictions (Custom Patch):**")
                        for i in range(top_p_patched.size(1)): st.markdown(f"- {class_names_adv.get(top_class_idx_patched[0][i].item())}: {top_p_patched[0][i].item():.2%}")

                        display_top_k_class_examples(
                            top_k_indices=top_class_idx_patched[0].cpu().tolist(),
                            top_k_probs=top_p_patched[0].cpu().tolist(),
                            class_names_map=class_names_adv,
                            viz_train_dataset=viz_train_dataset_adv,
                            viz_train_samples_by_class=viz_train_samples_by_class_adv,
                            section_key_prefix="adv_patch_pred"
                        )

    # --- Section 6: Key Takeaways ---
    st.header("💡 6. Key Takeaways & Implications")
    with st.container(border=True):
        st.markdown("""
        ### Core Lessons on AI Robustness
        - **Vulnerability to Imperceptible Perturbations**: Deep learning models can be fooled by tiny input changes.
        - **Structural Vulnerability**: Adversarial vulnerability appears inherent in high-dimensional models.
        - **Beyond Standard Accuracy**: Robustness testing is crucial for safety-critical systems.
        - **Significant Real-World Implications**: Failures can have severe consequences.
        - **Challenging Defenses**: Developing effective defenses is an ongoing research area.

        ### Policy and Governance Considerations
        - **Formal Verification & Certification**: Standards for verifying robustness.
        - **Standardized Robustness Testing**: Benchmarks and protocols for evaluation.
        - **Transparency & Disclosure**: Reporting model robustness metrics.
        - **Domain-Specific Standards**: Tailoring requirements to application risk.
        - **Research Investment**: Funding for robust, reliable, and interpretable AI.
        """)

# Train the model
def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, num_epochs: int, device: torch.device, patience: int = 5):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=patience//2, factor=0.1)
    
    best_val_loss = float('inf')
    patience_counter = 0
    training_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'train_time': 0.0}
    progress_bar_st = st.progress(0)
    status_text_st = st.empty()

    start_time = time.time()

    for epoch in range(num_epochs):
        model.train(); running_loss = 0.0; correct_train = 0; total_train = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(); outputs = model(inputs); loss = criterion(outputs, labels)
            loss.backward(); optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1); total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train

        model.eval(); running_val_loss = 0.0; correct_val = 0; total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs); loss = criterion(outputs, labels)
                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1); total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val

        training_history['train_loss'].append(epoch_train_loss); training_history['val_loss'].append(epoch_val_loss)
        training_history['train_acc'].append(epoch_train_acc); training_history['val_acc'].append(epoch_val_acc)
        scheduler.step(epoch_val_loss)
        status_text_st.text(f"Epoch {epoch+1}/{num_epochs} | Train L: {epoch_train_loss:.3f}, Acc: {epoch_train_acc:.2%} | Val L: {epoch_val_loss:.3f}, Acc: {epoch_val_acc:.2%} | LR: {optimizer.param_groups[0]['lr']:.1e}")
        progress_bar_st.progress((epoch + 1) / num_epochs)

        if epoch_val_loss < best_val_loss: best_val_loss = epoch_val_loss; patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience: status_text_st.warning(f"Epoch {epoch+1}: Early stopping."); break
    progress_bar_st.empty()

    training_history['train_time'] = time.time() - start_time
    status_text_st.text(f"Training complete! Total time: {training_history['train_time']:.2f} seconds.")

    return model, training_history

# Generate adversarial examples using FGSM
def generate_fgsm_adversarial(model: nn.Module, image: torch.Tensor, label: torch.Tensor, epsilon: float, device: torch.device):
    # image must have requires_grad=True, set by caller. Model should be in eval mode.
    output = model(image)
    loss = F.cross_entropy(output, label) # Use functional CE
    model.zero_grad() # Clear model grads
    if image.grad is not None: image.grad.zero_() # Clear image grad if any
    loss.backward()
    data_grad = image.grad.data
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    # For normalized images, clamping to theoretical min/max (e.g., derived from dataset stats) or
    # practical observed min/max of the input 'image' itself can be done.
    # If original images were [0,1], then normalization would shift this.
    # Here, we simply ensure it doesn't go too wild from the input image's range.
    # A more robust approach might involve knowing the true min/max possible for normalized data.
    min_val = torch.min(image).item() # dynamic min from input batch
    max_val = torch.max(image).item() # dynamic max from input batch
    perturbed_image = torch.clamp(perturbed_image, min_val, max_val)
    return perturbed_image, sign_data_grad

# Apply custom perturbation
def apply_custom_perturbation(image_batch: torch.Tensor, location: tuple, size: tuple, color_rgb: tuple, intensity: float) -> torch.Tensor:
    perturbed_batch = image_batch.clone()
    for i in range(perturbed_batch.size(0)):
        pil_img = transforms.ToPILImage()(perturbed_batch[i].cpu()); draw = ImageDraw.Draw(pil_img, 'RGBA')
        x_c, y_c = location; p_w, p_h = size
        l = max(0, int(x_c - p_w // 2)); t = max(0, int(y_c - p_h // 2))
        r = min(pil_img.width, int(x_c + p_w // 2)); b = min(pil_img.height, int(y_c + p_h // 2))
        color_rgba = (*color_rgb, int(255 * intensity))
        if r > l and b > t:
            patch_img = Image.new('RGBA', (r - l, b - t), color_rgba)
            pil_img.paste(patch_img, (l, t), patch_img)
        perturbed_batch[i] = transforms.ToTensor()(pil_img).to(image_batch.device)
    return perturbed_batch

# Visualize sample images
def visualize_sample_images(dataset: Dataset, class_names_map: dict, num_samples: int = 3):
    if not dataset: print("Warning: Dataset not available for visualization."); return None
    class_samples = {}; unique_labels_in_dataset = sorted(list(set(dataset[i][1].item() if isinstance(dataset[i][1], torch.Tensor) else dataset[i][1] for i in range(len(dataset))))) # More robust label extraction
    
    # Optimized sample gathering using pre-indexed approach if available, else direct iteration
    # This function is general, so it cannot assume st.session_state structure for pre-indexed samples
    # For faster general use, one could pass pre-indexed samples or pre-filter dataset.
    # Here, we'll stick to iterating for its general purpose context.
    
    temp_indices_by_class = {label_id: [] for label_id in unique_labels_in_dataset}
    for i in range(len(dataset)):
        _, label = dataset[i]
        label_item = label.item() if isinstance(label, torch.Tensor) else label
        if label_item in temp_indices_by_class:
            temp_indices_by_class[label_item].append(i)

    for label_id in unique_labels_in_dataset:
        class_samples[label_id] = []
        indices_for_class = temp_indices_by_class.get(label_id, [])
        samples_to_take_indices = random.sample(indices_for_class, min(len(indices_for_class), num_samples))
        for idx in samples_to_take_indices:
            image, _ = dataset[idx]; class_samples[label_id].append(image)

    if not class_samples: print("Warning: No samples collected for visualization."); return None
    sorted_class_samples = sorted(class_samples.items()); num_classes_with_samples = len(sorted_class_samples)
    if num_classes_with_samples == 0: return None

    fig, axes = plt.subplots(num_classes_with_samples, num_samples, figsize=(num_samples * 1.8, num_classes_with_samples * 2.0))
    if num_classes_with_samples == 1 and num_samples == 1: axes = np.array([[axes]])
    elif num_classes_with_samples == 1: axes = axes.reshape(1, num_samples)
    elif num_samples == 1: axes = axes.reshape(num_classes_with_samples, 1)

    for i, (class_id, samples) in enumerate(sorted_class_samples):
        class_name_full = class_names_map.get(class_id, f"Class {class_id}")
        # class_name_display = (class_name_full[:20] + '...') if len(class_name_full) > 20 else class_name_full # Shorter name
        class_name_display = class_name_full
        for j, image_tensor in enumerate(samples):
            ax = axes[i, j]; img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
            ax.imshow(np.clip(img_np, 0, 1)); ax.axis('off')
            if j == 0: ax.set_title(f"{class_id}: {class_name_display}", fontsize=7, loc='left') # Title on left
    plt.tight_layout(pad=0.1, h_pad=0.3, w_pad=0.3)
    return fig

# Evaluate the model
def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device):
    model.eval(); all_preds = []; all_labels = []
    with torch.no_grad():
        for inputs, labels_batch in test_loader: # Renamed labels to labels_batch
            inputs, labels_batch = inputs.to(device), labels_batch.to(device)
            outputs = model(inputs); _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels_batch.cpu().numpy())
    all_preds_np = np.array(all_preds); all_labels_np = np.array(all_labels)
    accuracy = np.mean(all_preds_np == all_labels_np) if len(all_labels_np) > 0 else 0.0
    unique_classes = sorted(list(set(all_labels_np)))
    if not unique_classes: return accuracy, np.array([]), {}, []
    cm = confusion_matrix(all_labels_np, all_preds_np, labels=unique_classes)
    class_accuracy = {}
    for class_id_idx, class_id in enumerate(unique_classes): # Iterate with index for cm
        # Diagonal of CM gives correct predictions for that class if labels=unique_classes is used
        # Row sum of CM gives total true instances of that class
        correct_predictions = cm[class_id_idx, class_id_idx]
        total_instances = np.sum(cm[class_id_idx, :])
        class_accuracy[class_id] = correct_predictions / total_instances if total_instances > 0 else 0.0
        
    return accuracy, cm, class_accuracy, unique_classes


# Plot confusion matrix
def plot_confusion_matrix(cm: np.ndarray, all_class_names_map: dict, actual_class_ids_in_cm: list):
    labels_for_plot = [all_class_names_map.get(class_id, f"C{class_id}") for class_id in actual_class_ids_in_cm]
    if not labels_for_plot or cm.shape[0] != len(labels_for_plot) or cm.shape[1] != len(labels_for_plot):
        print(f"Warning: Mismatch in CM dimensions ({cm.shape}) and labels ({len(labels_for_plot)}). Using generic labels.")
        labels_for_plot_x = [f"Pr{i}" for i in range(cm.shape[1])]; labels_for_plot_y = [f"Tr{i}" for i in range(cm.shape[0])]
    else: labels_for_plot_x = labels_for_plot; labels_for_plot_y = labels_for_plot
    fig = px.imshow(cm, x=labels_for_plot_x, y=labels_for_plot_y, color_continuous_scale='Viridis', labels=dict(x="Predicted", y="True", color="Count"), text_auto=True)
    fig.update_layout(title_text="Confusion Matrix", xaxis_tickangle=-60, yaxis_autorange="reversed", height=max(450, 20*len(labels_for_plot_y)+100), width=max(500, 20*len(labels_for_plot_x)+150))
    return fig

if __name__ == '__main__':
    show_module3()