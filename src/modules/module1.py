import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
# from plotly.subplots import make_subplots # Not used, can be removed
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

from .utils import get_data_path

DATA_PATH = get_data_path()

# --- Data Generation and Loading ---
def generate_housing_data(
    n_samples: int = 100,
    noise_level: float = 0.1,
    seed: int = 42,
    model_type: str = "quadratic",
    min_size_sqm: int = 50, # Renamed for clarity
    max_size_sqm: int = 250  # Renamed for clarity
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    X = np.random.uniform(min_size_sqm, max_size_sqm, (n_samples, 1))
    
    # True price calculation delegated to a helper
    y_true_values = calculate_true_prices(X, model_type, min_size_sqm, max_size_sqm)
    
    if noise_level > 0:
        noise_std_dev_elementwise = noise_level * np.abs(y_true_values)
        noise = np.random.normal(loc=0, scale=noise_std_dev_elementwise, size=n_samples)
    else:
        noise = np.zeros(n_samples)
    y_noisy = y_true_values + noise
    y_noisy = np.maximum(y_noisy, 0) # Ensure no negative prices
    
    return X, y_noisy, y_true_values

def calculate_true_prices(X_values: np.ndarray, model_type: str, min_val: int, max_val: int, base_price_per_unit: float = 2000.0) -> np.ndarray:
    """Calculates true prices for given X_values based on model_type."""
    # Ensure X_values is 2D if it's a single point for prediction game
    X_values = np.array(X_values).reshape(-1, 1)
    y_true = np.zeros(X_values.shape[0])

    if model_type == "quadratic":
        normalized_size = (X_values - min_val) / (max_val - min_val)
        y_true = base_price_per_unit * X_values[:, 0] * (1 + normalized_size[:, 0])
    elif model_type == "inverse":
        # Adding small epsilon to prevent division by zero or sqrt of negative if X_values can be 0 or close.
        safe_X_term = np.maximum(X_values[:, 0] / 100, 1e-6)
        y_true = base_price_per_unit * X_values[:, 0] / np.sqrt(safe_X_term)
    elif model_type == "sinusoidal":
        normalized_size = (X_values - min_val) / (max_val - min_val)
        # Adding small epsilon for sqrt
        safe_normalized_size = np.maximum(normalized_size[:, 0], 1e-6)
        base_curve = base_price_per_unit * X_values[:, 0] * np.sqrt(safe_normalized_size)
        sinusoidal_variation = 0.2 * base_curve * np.sin(np.pi * 4 * normalized_size[:, 0])
        y_true = base_curve + sinusoidal_variation
    
    return np.maximum(y_true, 0) # Ensure non-negative

def load_real_housing_data():
    try:
        df = pd.read_csv(get_data_path() / 'housing_data.csv')
        df = df[['area', 'price']]
        X = df['area'].values.reshape(-1, 1)
        y = df['price'].values
        return X, y, y 
    except FileNotFoundError:
        st.error(f"Error: 'housing_data.csv' not found at {get_data_path()}. Please ensure the file exists.")
        return np.array([]).reshape(-1, 1), np.array([]), np.array([])
    except Exception as e:
        st.error(f"Error loading housing data: {e}")
        return np.array([]).reshape(-1, 1), np.array([]), np.array([])

def get_true_function_visualization_points(X_data_range: np.ndarray, model_type: str, min_size: int, max_size: int):
    if X_data_range is None or X_data_range.size == 0:
        return np.array([]), np.array([])
    
    # Ensure X_data_range is not a single point for linspace
    min_x, max_x = np.min(X_data_range), np.max(X_data_range)
    if min_x == max_x: # Handle case with single data point in range
        X_smooth = np.array([[min_x]])
    else:
        X_smooth = np.linspace(min_x, max_x, 300).reshape(-1, 1)

    if model_type == "real":
        return np.array([]), np.array([])
        
    y_true_smooth = calculate_true_prices(X_smooth, model_type, min_size, max_size)
    return X_smooth, y_true_smooth

# --- Main Application ---
def show_module1():
    # --- Sidebar for Global Settings ---
    st.sidebar.header("Global Settings")
    user_seed = st.sidebar.number_input("Set Master Random Seed", value=42, step=1, min_value=0,
                                        help="Controls data generation for reproducibility.")

    # Initialize session state for the interactive game
    if 'interactive_predictions' not in st.session_state:
        st.session_state.interactive_predictions = []
    if 'user_cumulative_abs_error' not in st.session_state:
        st.session_state.user_cumulative_abs_error = 0.0
    if 'model_cumulative_abs_error' not in st.session_state:
        st.session_state.model_cumulative_abs_error = 0.0
    if 'prediction_count' not in st.session_state:
        st.session_state.prediction_count = 0

    st.header("Module 1: Predicting House Prices")

    st.markdown("""                
    In this module, you will learn about some fundamental concepts in machine learning and AI, using the task of predicting house prices as a practical example.
                
    The general flow of this module is:
    1. **Understanding the Concepts**: Learn about linear regression, polynomial regression, and the bias-variance tradeoff.
    2. **Training Your Model**: Train a model to predict house prices based on size.
    3. **Apply Your Model**: Test your model's predictions against your own guesses in an interactive game.
    4. **Evaluating Model Generalization**: Assess how well your model performs on unseen data.
    5. **Conclusion**: Reflect on the concepts learned and their implications in real-world applications.
    """)

    # --- Section 1: Understanding Linear Regression (Collapsed by default) ---
    st.header("🔍 1. Understanding the Concepts")
    # with st.expander( "Deeper dive background", expanded=True):
    with st.container(border=True):
        st.markdown("""
        ### The Challenge: Making Accurate Predictions
        In many artificial intelligence (AI) applications, from forecasting market trends to assisting in medical diagnoses a primary objective is to build models that can make accurate predictions on new, unseen data. This module uses the task of housing price prediction—estimating a house's price based on its size—as a practical example to explore fundamental concepts in creating predictive models.

        ### Starting Simple: Linear Regression
        To begin our journey into predictive modeling, we'll start with a foundational technique called **Linear Regression**. 
                    
        Why linear regression? It's a simple yet powerful method for understanding and modeling the relationship between a dependent variable (what we want to predict, like house price) and one or more independent variables (the features we use for prediction, like house size). Its simplicity makes it an excellent entry point for grasping core machine learning ideas, and it forms the basis for many more advanced techniques. Despite its simplicity, it can be surprisingly effective for a wide range of problems.

        In its most basic form, with a single feature (e.g., house size, $x$) to predict a target (e.g., house price, $y$), the equation is:
        """)
        st.latex(r'''
        y = w x + b
        ''')
        st.markdown("""
        Where:
        - $y$ is the predicted output (house price).
        - $x$ is the input **feature** (house size).
        - $w$ is the **weight** (or slope), indicating how much $y$ changes for a one-unit change in $x$.
        - $b$ is the **bias** (or intercept), representing the predicted value of $y$ when $x$ is zero.
        """)

        st.info("""
        **Key Terms:** Both $w$ and $b$ are **model parameters**, often denoted by $θ$. 
                
        Model parameters are _learned_ from the training data, which consists of pairs of known inputs and outputs.
        """)

        st.markdown("""
        ### Handling Complexity: Polynomial Regression
        A straight line is often too simple for real-world data. For instance, the relationship between house size and price might not be perfectly linear; perhaps prices increase more steeply for larger houses up to a point, or show diminishing returns with size. To capture such non-linear patterns, we can extend linear regression by using a polynomial to model the relationship between the features $x$ and output $y$. Instead of just $x$, we now also have powers of $x$ as additional features. That is $x^2, x^3$, and so on. The model then becomes:
        """)
        st.latex(r'''
        y = w_0 + w_1 x + w_2 x^2 + \dots + w_n x^n
        ''')
        st.markdown("""
        This is a polynomial of degree $n$. The **degree $n$** is a crucial setting: it determines the **complexity** of our model.
        - A **low degree** (e.g., $n=1$) results in a relatively simple, less flexible model.
        - A **high degree** (e.g., $n=10$) results in a highly flexible model that can fit very intricate curves.
        """)
                    
        st.info("""
        Note: A degree of $n = 1$ will result in a linear model. Linear regression is simply special case of polynomial regression!
        """)

        st.markdown("""
        ### The Core Dilemma: The Bias-Variance Tradeoff
        This ability to adjust model complexity by changing the polynomial degree brings us directly to one of the most critical concepts in machine learning and AI: the **Bias-Variance Tradeoff**. Choosing the "right" complexity (like the optimal polynomial degree here) is essential for building a model that not only learns from the data it has seen but also generalizes well to new, unseen data.

        A model's total error on unseen data can be thought of as arising from three sources:
        """)
        st.latex(r'''
        \text{Total Error} \approx \text{Bias}^2 + \text{Variance} + \text{Irreducible Error}
        ''')
        st.markdown("""
        -   **Bias**: This is error introduced by approximating a complex system with an overly simple model. High bias means the model makes strong, possibly incorrect, assumptions about the data. It fails to capture the true underlying patterns, leading to **underfitting**. Such a model performs poorly on both the training data and new data. Think of it as trying to draw a detailed portrait with only a thick marker.

        -   **Variance**: This is error introduced because the model tries to perfectly predict all the small fluctuations (noise) in the training data. A model with high variance pays too much attention to this noise and learns it as if it were part of the true underlying pattern. This leads to **overfitting**. The model might perform exceptionally well on the training data but very poorly on new, unseen data because it has essentially "memorized" the training set rather than learning the general principles. It's like a student who crams for an exam by memorizing specific questions and answers but fails when faced with slightly different ones.

        -   **Irreducible Error**: This component is due to the natural randomness or noise in the system itself or in the features we have. No matter how good our model is, we can't get rid of this error. For example, predicting where lightning will strike is inherently uncertain, no matter how sophisticated our model is.
                    
        The trade-off between between bias and variance can be visualized as a curve below, where the x-axis represents model complexity (number of features) and the y-axis represents error
        """)

        st.image(DATA_PATH / "bias_variance_plot.svg", caption="Bias-Variance Tradeoff", use_container_width=True)

        st.markdown("""
        Our goal in model building is to find a sweet spot for complexity that minimizes the combined effect of bias and variance, leading to the best possible performance on unseen data. This balancing act is a central theme you'll encounter throughout your journey in AI.
        """)

    # --- Section 2: Training the Model ---
    st.header("🛠️ 2. Training Your Housing Price Model")

    st.markdown("""
    Now that you have a basic understanding of linear regression and polynomial regression, it's time to put this knowledge into practice. In this section, you'll train a model to predict house prices based on their size.
    
    Here you will select the housing dataset source you want to predict. There are multiple options of both synthetic and real data. For synthetic data you can also select the amount of inherent noise in the data.
                
    After selecting the data source, you will choose how much training data you want to use to train your model as well as the polynomial degree of the model. This degree will determine the complexity of the model.
                
    Explore different combinations of data and model complexity to see how they affect the model's performance.
                
    The goal here is to build a model you think predicts house prices well.
    """)
    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            model_type_display = {
                "quadratic": "Synthetic: Quadratic (smooth curve)",
                "inverse": "Synthetic: Diminishing Returns",
                "sinusoidal": "Synthetic: Market Fluctuations (wavy)",
                "real": "Real Housing Dataset (USA)"
            }
            model_type = st.selectbox(
                "Select Data Source / True Relationship",
                options=list(model_type_display.keys()),
                format_func=lambda x: model_type_display[x],
                help="Choose the underlying pattern for synthetic data, or use a real dataset."
            )
            # Define min/max size based on synthetic data, real data will have its own range.
            min_feature_val, max_feature_val = 50, 250 # Default for synthetic size
            
            n_samples = st.slider(
                "Number of Training Data Points", 
                min_value=2, max_value=200, value=50,
                help="More data can help, but real-world data is often limited or costly."
            )

        with col2:
            if model_type == "real":
                noise_level = 0.0 
                st.caption("Noise level is for synthetic data. Real data has inherent noise.")
            else:
                noise_level = st.slider(
                    "Noise Level (for synthetic data)", 
                    min_value=0.0, max_value=0.8, value=0.1, step=0.01,
                    help="Standard deviation of noise as a fraction of the true price (e.g., 0.1 = 10% noise). Set to 0 for no noise."
                )

            # Polynomial degree slider logic
            max_allowed_degree_for_samples = n_samples - 1
            
            if n_samples <= 1 : # Should not happen with min_value=2 for n_samples
                 polynomial_degree = 1
                 st.markdown(f"ℹ️ With only {n_samples} data sample, polynomial degree is limited.")
            elif n_samples == 2: # Degree must be 1 for 2 points
                polynomial_degree = 1
                st.markdown(f"ℹ️ With {n_samples} data samples, the polynomial degree is fixed at {polynomial_degree} (a straight line).")
            else:
                # n_samples > 2, so max_allowed_degree_for_samples is at least 2
                # Cap slider max at 50 for performance/stability, or less if few samples
                slider_max_degree = min(50, max_allowed_degree_for_samples)
                polynomial_degree = st.slider(
                    "Model Complexity (Polynomial Degree)",
                    min_value=1,
                    max_value=slider_max_degree, 
                    value=1,
                    help=f"Degree of the polynomial. Max sensible for {n_samples} samples: {max_allowed_degree_for_samples} (UI capped at {slider_max_degree})."
                )
        
        # Generate or load training data
        X_train, y_train, y_true_train_points = None, None, None
        unit_label, price_unit_raw = "sq m", "€" # Defaults for synthetic

        if model_type == "real":
            X_train_full, y_train_full, _ = load_real_housing_data()
            unit_label, price_unit_raw = "sq ft", "$"
            if X_train_full.size == 0:
                st.error("Failed to load real housing data. Cannot proceed with training.")
                return # Stop this section
            
            # Update feature range based on real data for context
            min_feature_val, max_feature_val = float(np.min(X_train_full)), float(np.max(X_train_full))

            # Sample from the full real dataset for training
            np.random.seed(user_seed) # Ensure sampling is reproducible
            if n_samples <= len(X_train_full):
                indices = np.random.choice(len(X_train_full), n_samples, replace=False)
                X_train, y_train = X_train_full[indices], y_train_full[indices]
            else:
                X_train, y_train = X_train_full, y_train_full
                st.warning(f"Requested {n_samples} samples, but real dataset only has {len(X_train_full)}. Using all available.")
        else:
            X_train, y_train, y_true_train_points = generate_housing_data(
                n_samples=n_samples, noise_level=noise_level, seed=user_seed, 
                model_type=model_type, min_size_sqm=min_feature_val, max_size_sqm=max_feature_val
            )
        
        # Model training
        model = make_pipeline(
            PolynomialFeatures(degree=polynomial_degree, include_bias=False),
            LinearRegression(fit_intercept=True)
        )
        
        fit_successful = False
        train_rmse, min_abs_train_error, max_abs_train_error = 0, 0, 0
        train_mse_for_ratio = 1.0 

        if X_train is not None and X_train.size > 0 and y_train is not None and y_train.size > 0:
            try:
                model.fit(X_train, y_train)
                fit_successful = True
                y_train_pred = model.predict(X_train)
                train_mse_for_ratio = mean_squared_error(y_train, y_train_pred)
                train_rmse = np.sqrt(train_mse_for_ratio)
                
                abs_train_errors = np.abs(y_train - y_train_pred)
                min_abs_train_error = np.min(abs_train_errors) if abs_train_errors.size > 0 else 0
                max_abs_train_error = np.max(abs_train_errors) if abs_train_errors.size > 0 else 0
            except ValueError as ve:
                if "Sample wise sse will be returned if scalar an array" in str(ve): # A specific sklearn error
                     st.error(f"Error fitting model: This can happen if all X values are identical with a high polynomial degree. Try different data or lower degree. Details: {ve}")
                else:
                    st.error(f"Error fitting model: {ve}")
            except Exception as e:
                st.error(f"An unexpected error occurred during model fitting: {e}")
        else:
            st.warning("Training data is not available. Cannot fit the model.")

        if fit_successful:
            st.markdown("#### Training Performance Metrics")
            # Display errors in thousands
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Training RMSE (in k{price_unit_raw})", f"{train_rmse/1000:.2f}")
            c2.metric(f"Min Abs Error (in k{price_unit_raw})", f"{min_abs_train_error/1000:.2f}")
            c3.metric(f"Max Abs Error (in k{price_unit_raw})", f"{max_abs_train_error/1000:.2f}")

            # Training plot
            X_min_viz, X_max_viz = (np.min(X_train), np.max(X_train)) if X_train.size > 0 else (min_feature_val, max_feature_val)
            if X_min_viz == X_max_viz : X_max_viz = X_min_viz + 1 
            X_smooth_viz = np.linspace(X_min_viz, X_max_viz, 300).reshape(-1, 1)
            y_smooth_viz = model.predict(X_smooth_viz)
            
            fig_train_plot = go.Figure()
            fig_train_plot.add_trace(go.Scatter(x=X_train.flatten(), y=y_train, mode='markers', name='Training Data', marker=dict(color='blue')))
            fig_train_plot.add_trace(go.Scatter(x=X_smooth_viz.flatten(), y=y_smooth_viz.flatten(), mode='lines', name='Model Prediction', line=dict(color='red', width=2)))
            
            # Uncomment this is we want to show the true function for synthetic data
            # if model_type != "real":
            #     X_true_func_viz, y_true_func_viz = get_true_function_visualization_points(X_train, model_type, int(min_feature_val), int(max_feature_val))
            #     if X_true_func_viz.size > 0:
            #         fig_train_plot.add_trace(go.Scatter(x=X_true_func_viz.flatten(), y=y_true_func_viz.flatten(), mode='lines', name='True Underlying Function', line=dict(color='green', dash='dash', width=2)))
            
            y_data_for_range = y_train
            if y_smooth_viz.size > 0: y_data_for_range = np.concatenate((y_data_for_range, y_smooth_viz))
            plot_y_min = 0
            plot_y_max = np.max(y_data_for_range) * 1.1 if y_data_for_range.size > 0 else 1000

            fig_train_plot.update_layout(height=400, title="Training Data vs. Model Prediction",
                                         xaxis_title=f"House Size ({unit_label})", yaxis_title=f"House Price ({price_unit_raw})",
                                         yaxis_range=[plot_y_min, plot_y_max])
            st.plotly_chart(fig_train_plot, use_container_width=True)
            
            # Note on perfect fit
            num_params = polynomial_degree + 1
            if num_params == n_samples and model_type != "real":
                interp_type = "noiseless" if noise_level == 0 else "noisy"
                if train_rmse < 1e-1: # RMSE check, looser threshold
                     st.info(f"The model has {num_params} parameters and there are {n_samples} data points. It is perfectly interpolating the {interp_type} training data (Training RMSE: {train_rmse/1000:.3f}k{price_unit_raw}).")

    # --- Section 3: Apply Your Trained Model (Interactive Game) ---
    st.header("🎮 3. Apply Your Model: Prediction Challenge")

    st.markdown("""
    Now that you've trained your model, it's time to put it to the test! In this interactive game, you will predict house prices based on their size.
    Here, we will present random house sizes and you will have to guess the price. You'll also see how your trained model performs on the same task.
                
    Try to outperform your model! The game will keep track of your performance and show you how well you're doing compared to the model. Try 10-20 rounds to get a good feel for the model's performance.
    """)

    with st.container(border=True):
        if not fit_successful:
            st.warning("Please train a model in Step 2 before starting the prediction challenge.")
        else:            
            # Display training data plot for reference
            if X_train is not None and X_train.size > 0:
                st.markdown("##### Reference: Your Training Data")
                fig_ref = go.Figure()
                fig_ref.add_trace(go.Scatter(x=X_train.flatten(), y=y_train, mode='markers', name='Training Data', marker=dict(color='rgba(0,0,255,0.5)')))
                if model_type != "real": # Also show true function if synthetic
                    X_true_ref, y_true_ref = get_true_function_visualization_points(X_train, model_type, int(min_feature_val), int(max_feature_val))
                    # if X_true_ref.size > 0:
                    #     fig_ref.add_trace(go.Scatter(x=X_true_ref.flatten(), y=y_true_ref.flatten(), mode='lines', name='True Underlying Function', line=dict(color='rgba(0,128,0,0.5)', dash='dash')))
                
                y_data_for_ref_range = y_train
                ref_plot_y_min = 0
                ref_plot_y_max = np.max(y_data_for_ref_range) * 1.1 if y_data_for_ref_range.size > 0 else 1000
                fig_ref.update_layout(height=300, xaxis_title=f"House Size ({unit_label})", yaxis_title=f"House Price ({price_unit_raw})", yaxis_range=[ref_plot_y_min, ref_plot_y_max], margin=dict(t=20, b=0))
                st.plotly_chart(fig_ref, use_container_width=True)

            st.markdown("---")
            game_col1, game_col2 = st.columns(2)
            with game_col1:
                # Use actual range of training X for slider, or defined min/max if no X_train
                slider_min = float(np.min(X_train)) if X_train is not None and X_train.size > 0 else float(min_feature_val)
                slider_max = float(np.max(X_train)) if X_train is not None and X_train.size > 0 else float(max_feature_val)
                if slider_min == slider_max: slider_max += 1.0 # Ensure range for number_input step if min=max

                input_size = st.number_input(f"Enter House Size ({unit_label}):", 
                                             min_value=slider_min, 
                                             max_value=slider_max, 
                                             value=(slider_min + slider_max) / 2, 
                                             step=max(0.01, (slider_max-slider_min)/100) # Dynamic step
                                             )
                user_predicted_price = st.number_input(f"Your Price Prediction ({price_unit_raw}):", 
                                                       min_value=0.0, 
                                                       value= np.mean(y_train) if y_train is not None and y_train.size > 0 else 50000.0,
                                                       step=1000.0)

            with game_col2:
                st.markdown("<br/><br/>", unsafe_allow_html=True) # Spacer
                if st.button("Submit My Prediction & See Model's", use_container_width=True, type="primary"):
                    model_predicted_price = model.predict(np.array([[input_size]]))[0]
                    true_price_for_input = None
                    if model_type != "real":
                        true_price_for_input = calculate_true_prices(np.array([[input_size]]), model_type, int(min_feature_val), int(max_feature_val))[0]

                    st.session_state.prediction_count += 1
                    user_error = np.abs(user_predicted_price - (true_price_for_input if true_price_for_input is not None else model_predicted_price)) # Fallback to model price if true is unknown
                    model_error = np.abs(model_predicted_price - (true_price_for_input if true_price_for_input is not None else user_predicted_price)) # Symmetric fallback for model

                    st.session_state.user_cumulative_abs_error += user_error
                    st.session_state.model_cumulative_abs_error += model_error
                    
                    prediction_record = {
                        "size": input_size,
                        "user_pred": user_predicted_price,
                        "model_pred": model_predicted_price,
                        "true_price": true_price_for_input,
                        "user_abs_err_k": user_error / 1000,
                        "model_abs_err_k": model_error / 1000
                    }
                    st.session_state.interactive_predictions.append(prediction_record)

                    # Display current round results
                    st.success(f"Predictions for house size: {input_size:.2f} {unit_label}")
                    res_c1, res_c2, res_c3 = st.columns(3)
                    res_c1.metric(f"Your Guess (k{price_unit_raw})", f"{user_predicted_price/1000:.2f}", delta=f"{-user_error/1000:.2f}k (vs true/model)", delta_color="inverse")
                    res_c2.metric(f"Model's Guess (k{price_unit_raw})", f"{model_predicted_price/1000:.2f}", delta=f"{-model_error/1000:.2f}k (vs true/user)", delta_color="inverse")
                    if true_price_for_input is not None:
                        res_c3.metric(f"Actual Price (k{price_unit_raw})", f"{true_price_for_input/1000:.2f}")
                    else:
                        res_c3.info("True price unknown for real data in this game.")
            
            st.markdown("---")
            st.markdown("#### Prediction Scoreboard")
            if st.session_state.prediction_count > 0:
                avg_user_err = st.session_state.user_cumulative_abs_error / st.session_state.prediction_count
                avg_model_err = st.session_state.model_cumulative_abs_error / st.session_state.prediction_count
                
                score_c1, score_c2 = st.columns(2)
                score_c1.metric(f"Your Avg. Abs. Error (k{price_unit_raw})", f"{avg_user_err/1000:.2f}")
                score_c2.metric(f"Model's Avg. Abs. Error (k{price_unit_raw})", f"{avg_model_err/1000:.2f}")

                if avg_user_err < avg_model_err:
                    st.balloons()
                    st.success("You're outperforming the model so far! 🎉")
                elif avg_model_err < avg_user_err:
                    st.info("The model is currently more accurate on average. Keep trying!")
                else:
                    st.info("You and the model are neck and neck!")

                st.markdown("##### Prediction History")
                history_df = pd.DataFrame(st.session_state.interactive_predictions)
                # Format for display
                history_df_display = history_df.copy()
                for col in ['user_pred', 'model_pred', 'true_price']:
                    if col in history_df_display.columns and history_df_display[col].notna().any():
                         history_df_display[col] = history_df_display[col].apply(lambda x: f"{x/1000:.2f}k" if pd.notna(x) else "N/A")
                st.dataframe(history_df_display[['size', 'user_pred', 'model_pred', 'true_price', 'user_abs_err_k', 'model_abs_err_k']].rename(
                    columns={'user_abs_err_k': 'Your Err (k)', 'model_abs_err_k': 'Model Err (k)'}
                ), use_container_width=True)

            if st.button("Reset Prediction Scoreboard & History", use_container_width=True):
                st.session_state.interactive_predictions = []
                st.session_state.user_cumulative_abs_error = 0.0
                st.session_state.model_cumulative_abs_error = 0.0
                st.session_state.prediction_count = 0
                st.rerun()

    # --- Section 4: Model Evaluation on Unseen Data ---
    st.header("📊 4. Evaluating Model Generalization")

    st.markdown("""
    In this section, we'll do a more formal evaluation of your model's performance on unseen data. Evaluating a machine learning model on unseen data is crucial to understand how well it generalizes to new situations. This is often done using a separate test set that the model has never seen before.
    The test set should be representative of the data the model will encounter in the real world. In this case, we will use a separate test set of house sizes and prices to evaluate your model's performance.
                                
    The model's performance on the test set will be compared to its performance on the training set. This will help you understand how well your model generalizes to new data.
    Vary the amount of new, unseen data to see how the model performs. The more data you have, the better the evaluation will be.
                
    How did your model perform? Does it generalize well to unseen data or does it perform poorly? Can you pick out any patterns in the errors?
                
    Consider going back and adjusting the model complexity or training data size to see how it affects the model's performance.
    """)

    with st.container(border=True):
        if not fit_successful:
            st.warning("Train a model (Step 2) before evaluating on a test set.")
            return

        test_size = st.slider(
            "Number of Test Data Points", min_value=5, max_value=200, value=100, key="test_size_slider",
            help="How many *new, unseen* data points to use for final evaluation."
        )
        
        X_test, y_test, y_true_test_points = None, None, None
        if model_type == "real":
            if X_train_full.size > 0: # Assumes X_train_full loaded earlier
                # Ensure test data is different from training if possible
                # This is a simplified split; for rigorous results, use sklearn's train_test_split earlier
                all_indices = np.arange(len(X_train_full))
                # Attempt to get indices not used in X_train (if X_train was a sample)
                # This is complex if X_train indices are not stored. For simplicity, resample ensuring different seed.
                np.random.seed(user_seed + 1) # Different seed for test sampling
                if test_size <= len(X_train_full):
                     test_indices = np.random.choice(all_indices, test_size, replace=False)
                else: # If test_size is larger than dataset, take all and allow replacement for sample size
                     test_indices = np.random.choice(all_indices, test_size, replace=True)
                X_test, y_test = X_train_full[test_indices], y_train_full[test_indices]
            else:
                st.error("Real data not loaded, cannot generate a real test set.")
                return
        else:
            X_test, y_test, y_true_test_points = generate_housing_data(
                n_samples=test_size, noise_level=noise_level, seed=user_seed + 1, # Different seed
                model_type=model_type, min_size_sqm=int(min_feature_val), max_size_sqm=int(max_feature_val)
            )

        if X_test is None or X_test.size == 0 or y_test is None or y_test.size == 0:
            st.warning("Test data is not available for evaluation.")
            return

        y_test_pred = model.predict(X_test)
        test_mse_for_ratio = mean_squared_error(y_test, y_test_pred)
        test_rmse = np.sqrt(test_mse_for_ratio)
        abs_test_errors = np.abs(y_test - y_test_pred)
        min_abs_test_error = np.min(abs_test_errors) if abs_test_errors.size > 0 else 0
        max_abs_test_error = np.max(abs_test_errors) if abs_test_errors.size > 0 else 0
        
        st.markdown("#### Test Performance Metrics")
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric(f"Test RMSE (in k{price_unit_raw})", f"{test_rmse/1000:.2f}")
        tc2.metric(f"Min Abs Error (in k{price_unit_raw})", f"{min_abs_test_error/1000:.2f}")
        tc3.metric(f"Max Abs Error (in k{price_unit_raw})", f"{max_abs_test_error/1000:.2f}")
        
        error_ratio_mse = (test_mse_for_ratio / train_mse_for_ratio) if train_mse_for_ratio > 1e-12 else float('inf')
        tc4.metric("Test/Train MSE Ratio", f"{error_ratio_mse:.2f}" if error_ratio_mse != float('inf') else "Inf (Train MSE near zero)")
        
        # Test data plot
        fig_test_plot = go.Figure()
        fig_test_plot.add_trace(go.Scatter(x=X_test.flatten(), y=y_test, mode='markers', name='Test Data', marker=dict(color='purple')))
        
        X_combined_min = min(np.min(X_train) if X_train.size >0 else min_feature_val, np.min(X_test) if X_test.size >0 else min_feature_val)
        X_combined_max = max(np.max(X_train) if X_train.size >0 else max_feature_val, np.max(X_test)if X_test.size >0 else max_feature_val)
        if X_combined_min == X_combined_max: X_combined_max = X_combined_min + 1

        X_smooth_test_viz = np.linspace(X_combined_min, X_combined_max, 300).reshape(-1, 1)
        y_smooth_test_viz = model.predict(X_smooth_test_viz)
        fig_test_plot.add_trace(go.Scatter(x=X_smooth_test_viz.flatten(), y=y_smooth_test_viz.flatten(), mode='lines', name='Model Prediction', line=dict(color='red', width=2)))

        if model_type != "real":
            X_for_true_func_plot_test = np.concatenate((X_train, X_test)) if X_train is not None and X_test is not None else (X_test if X_test is not None else X_train)
            X_true_func_test_viz, y_true_func_test_viz = get_true_function_visualization_points(X_for_true_func_plot_test, model_type, int(min_feature_val), int(max_feature_val))
            if X_true_func_test_viz.size > 0 :
                fig_test_plot.add_trace(go.Scatter(x=X_true_func_test_viz.flatten(), y=y_true_func_test_viz.flatten(), mode='lines', name='True Underlying Function', line=dict(color='green', dash='dash', width=2)))
        
        y_data_for_test_range = y_test
        if y_smooth_test_viz.size > 0: y_data_for_test_range = np.concatenate((y_data_for_test_range, y_smooth_test_viz))
        test_plot_y_min = 0
        test_plot_y_max = np.max(y_data_for_test_range) * 1.1 if y_data_for_test_range.size > 0 else 1000

        fig_test_plot.update_layout(height=400, title="Test Data vs. Model Prediction",
                               xaxis_title=f"House Size ({unit_label})", yaxis_title=f"House Price ({price_unit_raw})",
                               yaxis_range=[test_plot_y_min, test_plot_y_max])
        st.plotly_chart(fig_test_plot, use_container_width=True)
        
        # --- Diagnosis Section ---
        st.markdown("#### Interpreting Model Performance: Diagnosis")
        textual_diagnosis = ""
        underlying_is_complex = model_type in ["inverse", "sinusoidal"] # Real data is also complex

        if polynomial_degree == 1 and underlying_is_complex:
            textual_diagnosis = (
                f"**Diagnosis: Likely High Bias (Underfitting)**\n\n"
                f"Your model is a straight line (degree {polynomial_degree}), but the selected '{model_type_display[model_type]}' data has a more complex, non-linear underlying pattern. "
                f"Consequently, the model is too simple to capture these nuances. This often results in significant errors on both the training data (RMSE: {train_rmse/1000:.2f}k{price_unit_raw}) "
                f"and, more importantly, on unseen test data (RMSE: {test_rmse/1000:.2f}k{price_unit_raw}).\n\n"
                f"In broader AI, underfitting occurs when a model is not powerful enough for the task, like using a basic logistic regression for complex image recognition. "
                f"The model fails to learn the true signals from the data, leading to poor generalization.\n\n"
                f"**Recommendation**: Increase the model complexity by choosing a higher polynomial degree. This will give the model more flexibility to fit the true data relationship."
            )
            st.error(textual_diagnosis)
        elif error_ratio_mse > 3.0 and polynomial_degree > (2 if not underlying_is_complex else 4) : # Heuristic: higher degree and large error ratio
            textual_diagnosis = (
                f"**Diagnosis: Likely High Variance (Overfitting)**\n\n"
                f"The model, with a polynomial degree of {polynomial_degree}, appears to be overly complex for the amount or nature of the training data. "
                f"While it might fit the training data reasonably well (Training RMSE: {train_rmse/1000:.2f}k{price_unit_raw}), its performance on unseen test data is substantially worse "
                f"(Test RMSE: {test_rmse/1000:.2f}k{price_unit_raw}). The Test/Train MSE ratio of {error_ratio_mse:.2f} highlights this gap.\n\n"
                f"This suggests the model has learned the noise and specific quirks of your training set, rather than the general underlying pattern. In AI, this is like a system that memorizes its training examples but cannot handle slight variations or new scenarios. It lacks true generalization, which is crucial for robust AI systems, especially in safety-critical applications where unexpected inputs can occur.\n\n"
                f"**Recommendation**: Reduce model complexity (lower the polynomial degree). Alternatively, gathering more diverse training data or employing regularization techniques (not covered in this basic module) could also help mitigate overfitting."
            )
            st.warning(textual_diagnosis)
        elif test_rmse < (0.05 * (np.mean(y_test) if y_test is not None and y_test.size >0 else (train_rmse if train_rmse >0 else 1)) ) and model_type != "real" and noise_level < 0.05: # Very low test error on low-noise synthetic
             textual_diagnosis = (
                f"**Diagnosis: Excellent Fit on Low-Noise Data**\n\n"
                f"The model demonstrates very low error on both training (RMSE: {train_rmse/1000:.2f}k{price_unit_raw}) and test sets (RMSE: {test_rmse/1000:.2f}k{price_unit_raw}). "
                f"For this synthetic data with low or no noise, this indicates that the model's complexity (degree {polynomial_degree}) is well-suited to capturing the true underlying function. "
                f"The Test/Train MSE ratio of {error_ratio_mse:.2f} is also close to 1, indicating good generalization.\n\n"
                f"This is an ideal scenario, often achievable when the true data generating process is known and noise is minimal. However, achieving such perfect alignment is rare with real-world data, which is typically much noisier and more complex."
             )
             st.success(textual_diagnosis)
        else:
            textual_diagnosis = (
                f"**Diagnosis: Evaluating the Balance**\n\n"
                f"Your model (degree {polynomial_degree}) shows a Training RMSE of {train_rmse/1000:.2f}k{price_unit_raw} and a Test RMSE of {test_rmse/1000:.2f}k{price_unit_raw}. "
                f"The Test/Train MSE ratio is {error_ratio_mse:.2f}. \n\n"
                f"Here's how to interpret this: \n"
                f"- If the Test RMSE is relatively low and not drastically higher than the Training RMSE, your model might have found a reasonable balance between bias and variance. This is often the goal in practical AI applications – a model that generalizes well, even if not perfectly.\n"
                f"- If both errors are high, the model might still be too simple (underfitting) for a very complex true pattern, or the inherent noise level in the data makes high accuracy impossible (the irreducible error is large).\n"
                f"- If the Test RMSE is significantly higher than Training RMSE (e.g., ratio > 2-3), it's leaning towards overfitting, even if not flagged by the stricter rule above.\n\n"
                f"The 'best' model complexity is the one that yields the lowest error on *unseen test data*. Continuously monitor this as you adjust complexity. Achieving this balance is a core challenge in developing reliable AI, ensuring models are not just good on paper (training scores) but effective in real-world deployment."
            )
            st.info(textual_diagnosis)

    # --- Section 5: Key Takeaways ---
    st.header("💡 5. Core Ideas & Takeaways")
    with st.container(border=True):
        st.markdown("""
        Understanding the bias-variance tradeoff is more than an academic exercise; it's fundamental to building effective and reliable AI systems. Here are the overarching lessons from this module, with connections to broader AI challenges:

        **1. Model Complexity: The Double-Edged Sword of AI Power**

        Every AI model, from simple regression to vast neural networks, has a certain capacity or complexity. If a model is too simple for the data's inherent structure (e.g., using a linear model for a highly non-linear problem like visual object recognition), it will exhibit **high bias (underfitting)**. It makes strong, often incorrect, assumptions and fails to learn the true patterns, leading to poor performance everywhere. This is akin to an AI that oversimplifies a complex ethical dilemma.

        Conversely, if a model is too complex relative to the amount and quality of training data (e.g., an enormous language model trained on a very small, niche dataset), it can exhibit **high variance (overfitting)**. It might "memorize" the training data, including its noise and idiosyncrasies, performing exceptionally well on it but failing catastrophically when faced with slightly new, unseen data. This lack of generalization is a major safety concern in AI, as an overfitted model might be brittle and unreliable in real-world scenarios that differ even slightly from its training conditions (e.g. out-of-distribution robustness). The quest in AI is to find models that are powerful enough to capture complex realities but are also robust generalizers.

        **2. Data: The Fuel and Foundation of Generalization**

        The characteristics of your data are paramount. 
        - **Quantity**: More high-quality, representative training data generally allows for more complex models to be trained without severe overfitting. For many cutting-edge AI systems, the sheer volume of data has been a key driver of performance improvements.
        - **Quality & Noise**: The "irreducible error" reminds us that all data has limits. If data is inherently noisy or measurements are imprecise, even the best model will have some error. Understanding and quantifying this noise is crucial. In AI, this relates to data cleanliness, label accuracy, and recognizing the limitations of what can be learned from imperfect information.
        - **Representation & Diversity**: If the training data doesn't accurately represent the full spectrum of scenarios the AI will encounter in the real world, the model will likely fail when it sees underrepresented or novel inputs. This is a huge challenge in AI fairness and robustness – ensuring training data is diverse and covers edge cases. Performance on a test set is the truest measure of generalization, but even the test set must be representative of the deployment environment.

        **3. Navigating the Tradeoff: Practical AI Engineering**

        Successfully managing bias and variance involves several strategies common in AI development:
        - **Iterative Model Selection**: Start with simpler models and gradually increase complexity, always evaluating performance on a validation or test set that was not used during training. This mimics the empirical approach often taken in tuning AI architectures.
        - **Regularization**: Techniques common in machine learning (like L1/L2 penalties, or dropout in neural networks) are designed to constrain model complexity and prevent overfitting, effectively adding a bit of bias to reduce a lot of variance.
        - **Cross-Validation**: This provides a more robust estimate of how a model is likely to perform on unseen data by training and testing on multiple different subsets of the available data. It's a staple for reliable hyperparameter tuning in AI.
        - **Domain Knowledge & Feature Engineering**: Understanding the problem domain can guide the choice of appropriate model types and features, helping to inject useful "bias" that steers the model towards better solutions. In AI, this is related to choosing appropriate architectures or pre-training strategies that align with the task.

        Ultimately, the "No Free Lunch" theorem in machine learning suggests that no single model or technique is universally best for all problems. The art and science of AI involve careful experimentation, rigorous evaluation, and a deep understanding of these fundamental tradeoffs to build systems that are not only accurate but also robust, reliable, and safe when deployed in the complex real world.
        """)

if __name__ == '__main__':
    show_module1()