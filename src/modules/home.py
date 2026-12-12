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

    #### Module 4: DepthCheck: How Deep Does a Model's Safety Go?
    Try a simple attack on real models, see how ten open models compare, and see what happened when we tried to train the problem away, including what did not work.
    """)

    
    # #### Module 2: Overfitting and Shortcut Learning
    # Understand how models can learn undesirable shortcuts or biases in data through an
    # interactive loan approval scenario.