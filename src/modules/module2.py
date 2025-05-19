import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

def show_module2():
    # --- Sidebar for Global Settings ---
    st.sidebar.header("Global Settings")
    user_seed = st.sidebar.number_input("Set Master Random Seed", value=42, step=1, min_value=0,
                                        help="Controls data generation for reproducibility.")
    
    st.title("Module 2: Overfitting and Shortcut Learning")
    
    st.markdown("""
    ## Understanding Overfitting and Shortcut Learning
    
    In this module, you will learn about:
    - How models can overfit to training data
    - The concept of shortcut learning
    - How biases in data can lead to undesirable outcomes
    - Interactive examples with loan approval decision-making
    
    ### Coming Soon
    This module is under development. It will feature:
    - Interactive loan approval scenarios
    - Demonstrations of how racial bias can be amplified
    - Tools to explore how decision-making can be improved
    """)
    
    # Placeholder for future interactive elements
    st.info("Interactive elements for Module 2 will be implemented in the next phase.")