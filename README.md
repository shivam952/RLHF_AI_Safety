# AI Safety Interactive Workshop

This repository contains interactive workshop modules designed to explore fundamental concepts in AI Safety. The application is tailored for individuals with varying levels of technical expertise, including European Parliament members and policy makers, to foster a better understanding of the challenges, risks, and considerations associated with artificial intelligence systems.

## Overview

The application provides a hands-on experience through several interactive modules:

1.  **Module 1: Predicting House Prices - Understanding Bias, Variance, and Model Generalization**

    -   Interactively train models (linear and polynomial regression) to predict house prices.
    -   Experiment with synthetic and real datasets, varying data size, noise levels, and model complexity.
    -   Engage in a prediction game to compare your intuition against the trained model.
    -   Evaluate model performance on unseen data to understand underfitting (high bias) and overfitting (high variance).
    -   Relate these concepts to the broader challenges of building robust and reliable AI.

2.  **Module 2: Robustness of AI Models - Adversarial Examples**

    -   Train or load a traffic sign classification model (Convolutional Neural Network).
    -   Explore how AI models can be vulnerable to subtle, often imperceptible, changes in input data.
    -   Experiment with generating adversarial examples using:
        -   Fast Gradient Sign Method (FGSM).
        -   Custom patch perturbations.
        -   Manual single-pixel modifications.
    -   Understand the implications of such vulnerabilities for real-world AI applications, especially in safety-critical domains.

3.  **Module 3: Red Teaming LLMs - Testing Language Model Safety** (Conceptual)
    -   This module (currently more descriptive) introduces techniques for "red teaming" Large Language Models (LLMs).
    -   Discusses methods to proactively identify potential vulnerabilities, biases, and failure modes in LLMs.
    -   Highlights policy considerations for the governance and safe deployment of advanced language technologies.

## Getting Started

### Install instructions for non-technical audiences

#### Windows
1. Install Docker Desktop from: docs.docker.com/desktop/setup/install/windows-install/
2. Klick the windows icon, search for `powershell`, then copy/paste and run:
```powershell
docker run -p 8080:8080 ghcr.io/deddy/deddy/aisa_forum_workshop_clonable:latest
```

#### MacOS & Linux
Click `command` and your spacebar at the same time, type `terminal`, then copy/paste and run:
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install docker
docker run -p 8080:8080 ghcr.io/deddy/deddy/aisa_forum_workshop_clonable:latest 
```

### Prerequisites

-   Python 3.9+
-   An environment manager like `uv` (recommended) or `pip` with `venv`.
-   Docker (for containerized deployment).

### Running Locally

#### Using `uv` (Recommended)

1.  **Clone the repository:**

    ```bash
    git clone <repository-url>
    cd ai-safety-workshop # Or your repository folder name
    ```

2.  **Create and activate a virtual environment:**

    ```bash
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install dependencies:**

    ```bash
    uv pip install -r requirements.txt
    ```

4.  **Run the Streamlit application:**
    The main application file is `app.py`.
    ```bash
    streamlit run app.py
    ```

### Running with Docker

This is the simplest way to run the workshop if you have Docker installed.

1.  **Ensure you have Docker installed and running.**

2.  **Navigate to the cloned repository directory in your terminal.**

3.  **Build the Docker image:**

    ```bash
    docker build -t ai-safety-workshop .
    ```

4.  **Run the Docker container:**
    ```bash
    docker run -p 8080:8080 ai-safety-workshop
    ```
    The application will then be accessible at `http://localhost:8080` in your web browser.

## Workshop Structure

Navigate through the modules using the sidebar in the application. Each module is designed to be self-contained but builds upon general AI concepts.

-   **Home:** Provides an introduction to the workshop.
-   **Module 1:** Focuses on foundational machine learning concepts like bias, variance, underfitting, and overfitting using a regression task.
-   **Module 2:** Delves into the robustness of AI models, specifically image classifiers, and their vulnerability to adversarial attacks.
-   **Module 3:** Introduces the concept and importance of red teaming for evaluating the safety of Large Language Models.

## Data Storage

-   Datasets (e.g., `housing_data.csv` for Module 1, GTSRB for Module 2) are expected to be in the `data/` subdirectory within the project.
-   Saved models, training histories, and configurations from Module 2 are stored in `data/saved_gtsrb_models/`.

## Contact

This workshop was developed by [Duncan Eddy](https://duncaneddy.com/).
For questions or feedback, please contact: deddy@stanford.edu

```

```
