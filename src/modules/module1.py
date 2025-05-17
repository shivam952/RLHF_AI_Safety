import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

def generate_housing_data(
    n_samples: int = 100, 
    noise_level: float = 0.5,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic housing data with non-linear relationships.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    noise_level : float
        Standard deviation of the noise
    seed : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : np.ndarray of shape (n_samples, 1)
        Features (house size, normalized)
    y : np.ndarray of shape (n_samples,)
        Target (house prices)
    """
    np.random.seed(seed)
    
    # Generate single feature (e.g., house size)
    X = np.random.rand(n_samples, 1)  # House size (normalized 0-1)
    
    # True function: quadratic relationship between size and price
    # Price = 100,000 * size^2 + noise
    y = 100000 * X[:, 0]**2 + np.random.normal(0, noise_level * 30000, n_samples)
    
    return X, y

def show_module1():
    st.title("Module 1: Bias and Variance in Model Training")
    
    st.markdown("""
    ## Understanding Bias and Variance in Housing Price Prediction
    
    This module demonstrates how model complexity affects prediction accuracy through the lens of 
    bias and variance. You'll explore these concepts using a housing price prediction example.
    
    ### Key Concepts
    
    **Bias**: Error from oversimplified models (underfitting)  
    **Variance**: Error from excessive sensitivity to training data (overfitting)  
    **Bias-Variance Tradeoff**: Finding the right model complexity
    """)
    
    # Sidebar for parameters
    st.sidebar.subheader("Model Parameters")
    n_samples = st.sidebar.slider("Number of training samples", 10, 200, 50)
    noise_level = st.sidebar.slider("Noise level", 0.1, 2.0, 0.5)
    polynomial_degree = st.sidebar.slider("Model complexity (polynomial degree)", 1, 15, 1)
    test_size = st.sidebar.slider("Test set size", 20, 200, 100)
    random_seed = st.sidebar.slider("Random seed", 1, 100, 42)
    
    # Generate data
    X_train, y_train = generate_housing_data(n_samples=n_samples, noise_level=noise_level, seed=random_seed)
    X_test, y_test = generate_housing_data(n_samples=test_size, noise_level=noise_level, seed=random_seed+1)
    
    # Create model
    model = make_pipeline(
        PolynomialFeatures(degree=polynomial_degree),
        LinearRegression()
    )
    
    # Fit model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate errors
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    
    # Create smooth curve for visualization
    X_smooth = np.linspace(0, 1, 1000).reshape(-1, 1)
    y_smooth = model.predict(X_smooth)
    
    # True function (for comparison)
    y_true_smooth = 100000 * X_smooth[:, 0]**2

    # Prepare explanation based on model complexity
    if polynomial_degree == 1:
        bias_variance_explanation = """
        **Current Model: Linear (High Bias)**
        
        This model is too simple and can't capture the non-linear relationship in the data,
        resulting in high bias (systematic error). Notice how the straight line cannot fit the curve
        of the data points, leading to consistently poor predictions both on training and test data.
        
        **Diagnosis**: Underfitting due to high bias.
        """
    elif polynomial_degree <= 3:
        bias_variance_explanation = """
        **Current Model: Medium Complexity (Balanced)**
        
        This model has a good balance between bias and variance. It captures the main pattern
        in the data without being too sensitive to the specific training points.
        
        **Diagnosis**: Good fit with balanced bias-variance tradeoff.
        """
    else:
        bias_variance_explanation = """
        **Current Model: High Complexity (High Variance)**
        
        This model is overly complex and fits the training data too closely, including the noise.
        While it performs well on the training data, it will likely perform poorly on new data.
        
        **Diagnosis**: Overfitting due to high variance.
        """
    
    # Display explanation
    st.markdown(bias_variance_explanation)
    
    # Create visualization
    fig = make_subplots(rows=1, cols=2, 
                        subplot_titles=("Training Data", "Test Data"),
                        shared_yaxes=True, shared_xaxes=True)
    
    # Training data and predictions
    fig.add_trace(
        go.Scatter(x=X_train.flatten(), y=y_train, mode='markers', 
                  name='Training Data', marker=dict(color='blue')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=X_smooth.flatten(), y=y_smooth.flatten(), mode='lines', 
                  name='Model Prediction', line=dict(color='red')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=X_smooth.flatten(), y=y_true_smooth.flatten(), mode='lines', 
                  name='True Relationship', line=dict(color='green', dash='dash')),
        row=1, col=1
    )
    
    # Test data and predictions
    fig.add_trace(
        go.Scatter(x=X_test.flatten(), y=y_test, mode='markers', 
                  name='Test Data', marker=dict(color='purple')),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(x=X_smooth.flatten(), y=y_smooth.flatten(), mode='lines', 
                  showlegend=False, line=dict(color='red')),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(x=X_smooth.flatten(), y=y_true_smooth.flatten(), mode='lines', 
                  showlegend=False, line=dict(color='green', dash='dash')),
        row=1, col=2
    )
    
    # Update layout
    fig.update_layout(
        height=500,
        width=800,
        title_text="Housing Price vs. House Size",
        xaxis_title="House Size (normalized)",
        yaxis_title="House Price ($)"
    )
    
    # Display the plot
    st.plotly_chart(fig)
    
    # Display metrics
    col1, col2 = st.columns(2)
    col1.metric("Training Error (MSE)", f"${train_mse:.2f}")
    col2.metric("Test Error (MSE)", f"${test_mse:.2f}")
    
    # Error comparison
    error_ratio = test_mse / train_mse if train_mse > 0 else float('inf')
    
    # Interpret the results
    st.subheader("Interpretation")
    
    if error_ratio > 2:
        st.warning("""
        **High Variance (Overfitting) Alert!**
        
        The test error is much higher than the training error, indicating that the model
        is fitting to noise in the training data rather than the underlying pattern.
        
        **Recommendation**: Reduce model complexity to improve generalization.
        """)
    elif train_mse > 1000000:
        st.warning("""
        **High Bias (Underfitting) Alert!**
        
        Both training and test errors are high, indicating that the model is too simple
        to capture the underlying pattern in the data.
        
        **Recommendation**: Increase model complexity to better fit the data.
        """)
    else:
        st.success("""
        **Good Balance!**
        
        The model has a good balance between bias and variance, with similar error rates
        on both training and test data.
        
        **Recommendation**: This model complexity seems appropriate for the data.
        """)
    
    # Policy implications
    st.subheader("Policy Implications")
    st.markdown("""
    ### What This Means for AI Policy
    
    1. **Model Evaluation**: AI systems should be evaluated on held-out test data, not just training data
    
    2. **Transparency Requirements**: Companies deploying AI should document model complexity choices
    
    3. **Performance Guarantees**: Regulations should require evidence that models generalize beyond their training data
    
    4. **Ongoing Monitoring**: As new data arrives, models should be regularly re-evaluated for performance degradation
    
    This simple example demonstrates why these considerations matter even for straightforward prediction tasks. 
    The challenges become significantly more complex with larger models and more sensitive applications.
    """)