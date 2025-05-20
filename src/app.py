import streamlit as st
from modules.home import show_home
from modules.module1 import show_module1
from modules.module2 import show_module2
from modules.module3 import show_module3
from modules.module4 import show_module4

def main():
    st.set_page_config(
        page_title="AI Safety Workshop",
        page_icon="📖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    # Define pages
    PAGES = {
        "Home": show_home,
        "Module 1: Bias and Variance": show_module1,
        # "Module 2: Overfitting and Shortcut Learning": show_module2,
        "Module 2: Robustness of AI Models": show_module3,
        "Module 3: Red Teaming LLMs": show_module4,
    }
    
    # Sidebar for navigation
    with st.sidebar:
        st.title("Navigation")
        selection = st.radio("Go to", list(PAGES.keys()))
        
        st.markdown("---")
        st.info(
            "AI Safety Workshop\n\n"
            "Developed by [Duncan Eddy](https://duncaneddy.com/).\n"
            "Email: deddy@stanford.edu"
        )
    
    # Display the selected page
    page_func = PAGES[selection]
    page_func()

if __name__ == "__main__":
    main()