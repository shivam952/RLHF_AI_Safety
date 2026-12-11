import streamlit as st

def show_home():
    st.title("AI Safety Workshop")
    
    st.markdown("""
    ## Welcome to the AI Safety Interactive Workshop
    
    This application provides interactive examples to explore key concepts in AI safety.
    It is designed for people with varying ranges of experience and knowledge 
    to understand the challenges and risks associated with AI systems.
    
    ### Workshop Modules
    
    #### Module 1: Bias and Variance in Model Training
    Explore how models can fail due to underfitting (high bias) or overfitting (high variance)
    using interactive housing price prediction examples.
    
    #### Module 2: Robustness of AI Models
    Discover how AI models can be vulnerable to adversarial examples through interactive
    demonstrations with traffic sign classification.
    
    #### Module 3: Red Teaming LLMs
    Learn about techniques to evaluate and test large language models to identify potential
    vulnerabilities and failure modes.

    #### Module 4: DepthCheck — How Deep Does Your Model's Safety Go?
    Test chat models against assistant-prefill attacks live, compare open models on the Safety Depth
    Leaderboard, and explore how Deep PPO makes safety alignment survive beyond the first few tokens.
    """)

    
    # #### Module 2: Overfitting and Shortcut Learning
    # Understand how models can learn undesirable shortcuts or biases in data through an
    # interactive loan approval scenario.