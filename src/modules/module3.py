import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

def show_module3():
    # --- Sidebar for Global Settings ---
    st.sidebar.header("Global Settings")
    user_seed = st.sidebar.number_input("Set Master Random Seed", value=42, step=1, min_value=0,
                                        help="Controls data generation for reproducibility.")
    
    st.title("Module 3: Robustness of AI Models")
    
    st.markdown("""
    ## Understanding Model Robustness
    
    In this module, you will learn about:
    - How AI models can be vulnerable to small perturbations
    - Types of adversarial attacks
    - Real-world implications for safety-critical systems
    - Interactive examples with traffic sign classification
    
    ### Coming Soon
    This module is under development. It will feature:
    - Interactive demonstrations with German road signs
    - Tools to apply different perturbations
    - Visualizations of classification failures
    """)
    
    # Placeholder for future interactive elements
    st.info("Interactive elements for Module 3 will be implemented in the next phase.")