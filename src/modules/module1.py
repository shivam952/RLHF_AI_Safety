import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

from .utils import get_data_path

DATA_PATH = get_data_path()

# --- Data Generation and Loading ---
def calculate_true_prices(
    X_values: np.ndarray, 
    model_type: str, 
    min_val: int, 
    max_val: int, 
    base_price_per_unit: float = 2000.0,
    curvature_strength: float = 2.0  # New parameter to control curve intensity
) -> np.ndarray:
    """Calculates true prices for given X_values based on model_type."""
    # Ensure X_values is 2D if it's a single point for prediction game
    X_values = np.array(X_values).reshape(-1, 1)
    y_true = np.zeros(X_values.shape[0])
    
    # Normalize sizes for consistent behavior across different size ranges
    normalized_size = (X_values - min_val) / (max_val - min_val)
    
    if model_type == "quadratic":
        # Enhanced quadratic model with adjustable curvature
        quadratic_term = np.power(normalized_size[:, 0], curvature_strength)
        y_true = base_price_per_unit * X_values[:, 0] * (1 + 2 * quadratic_term)
    
    elif model_type == "inverse":
        # Enhanced inverse model with stronger diminishing returns
        safe_X_term = np.maximum(X_values[:, 0] / 100, 1e-6)
        diminishing_factor = np.power(safe_X_term, 0.5 / curvature_strength)
        y_true = base_price_per_unit * X_values[:, 0] / diminishing_factor
    
    elif model_type == "sinusoidal":
        # Enhanced sinusoidal model with more pronounced waves
        safe_normalized_size = np.maximum(normalized_size[:, 0], 1e-6)
        base_curve = base_price_per_unit * X_values[:, 0] * np.power(safe_normalized_size, 0.75)
        sinusoidal_variation = (0.3 * curvature_strength) * base_curve * np.sin(np.pi * 6 * normalized_size[:, 0])
        y_true = base_curve + sinusoidal_variation
    
    return np.maximum(y_true, 0)  # Ensure non-negative prices

def generate_housing_data(
    n_samples: int = 100,
    noise_level: float = 0.1,
    seed: int = 42,
    model_type: str = "quadratic",
    min_size_sqm: int = 50,
    max_size_sqm: int = 250,
    proportional_noise: bool = True,  # New parameter to control noise scaling
    curvature_strength: float = 2.0   # Controls curve intensity
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    X = np.random.uniform(min_size_sqm, max_size_sqm, (n_samples, 1))
    
    # True price calculation with adjustable curvature
    y_true_values = calculate_true_prices(
        X, model_type, min_size_sqm, max_size_sqm, 
        curvature_strength=curvature_strength
    )
    
    if noise_level > 0:
        if proportional_noise:
            # Noise scales with true values
            noise_std_dev_elementwise = noise_level * np.abs(y_true_values)
            noise = np.random.normal(loc=0, scale=noise_std_dev_elementwise, size=n_samples)
        else:
            # Constant noise level across all sizes
            avg_price = np.mean(y_true_values)
            constant_noise_level = noise_level * avg_price
            noise = np.random.normal(loc=0, scale=constant_noise_level, size=n_samples)
    else:
        noise = np.zeros(n_samples)
        
    y_noisy = y_true_values + noise
    y_noisy = np.maximum(y_noisy, 0)  # Ensure no negative prices
    
    return X, y_noisy, y_true_values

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

# --- Helper function for game's random size generation ---
def _get_new_random_game_size(
    X_train_data: np.ndarray | None,
    overall_min_feature_val: float,
    overall_max_feature_val: float
) -> float:
    """
    Determines a random house size for the game.
    It prioritizes the range of X_train_data if available and valid.
    If X_train_data's range is a single point, it attempts to use
    overall_min_feature_val and overall_max_feature_val if they provide a wider range.
    If all available ranges collapse to a single point, that point is returned.
    """

    current_min_bound = overall_min_feature_val
    current_max_bound = overall_max_feature_val

    if X_train_data is not None and X_train_data.size > 0:
        x_train_min = float(np.min(X_train_data))
        x_train_max = float(np.max(X_train_data))

        if x_train_min < x_train_max: # X_train offers a valid range
            current_min_bound = x_train_min
            current_max_bound = x_train_max
        elif x_train_min == x_train_max: # X_train is a single point
            # If X_train is a point, but overall_min/max_feature_val offer a wider range,
            # prefer the wider range to ensure "randomness".
            # Otherwise, current_min/max_bound will remain overall_min/max_feature_val.
            # If overall_min/max_feature_val are also a single point, that's what we'll use.
            if not (overall_min_feature_val < overall_max_feature_val): # overall is also a point
                 current_min_bound = x_train_min # stick to X_train's single point
                 current_max_bound = x_train_min
            # else: current_min_bound and current_max_bound are already overall_min/max_feature_val

    if current_min_bound >= current_max_bound:
        # If, after all logic, the range is still a single point or invalid
        return float(current_min_bound)
    else:
        # Use a different random generator for the game
        rng = np.random.default_rng()
        value = float(rng.uniform(current_min_bound, current_max_bound))
        print(f"Generated random size for game: {value} (min: {current_min_bound}, max: {current_max_bound})")
        return value


# --- Main Application ---
def show_module1():
    # --- Sidebar for Global Settings ---
    st.sidebar.header("Global Settings")
    user_seed = st.sidebar.number_input("Set Master Random Seed", value=42, step=1, min_value=0,
                                        help="Controls data generation for reproducibility.")

    # Initialize session state for the interactive game
    # These are fine
    if 'interactive_predictions' not in st.session_state:
        st.session_state.interactive_predictions = []
    if 'user_cumulative_abs_error' not in st.session_state:
        st.session_state.user_cumulative_abs_error = 0.0
    if 'model_cumulative_abs_error' not in st.session_state:
        st.session_state.model_cumulative_abs_error = 0.0
    if 'prediction_count' not in st.session_state:
        st.session_state.prediction_count = 0

    st.title("Module 1: Predicting House Prices")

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
            min_feature_val, max_feature_val = 50.0, 250.0 # Default for synthetic size (use float)
            

            if model_type == "real":
                noise_level = 0.0 
                st.caption("Noise level is for synthetic data. Real data has inherent noise.")
                proportional_noise = False
                curvature_strength = 1.0
            else:
                noise_level = st.slider(
                    "Noise Level (for synthetic data)", 
                    min_value=0.0, max_value=0.8, value=0.1, step=0.01,
                    help="Standard deviation of noise as a fraction of the true price (e.g., 0.1 = 10% noise). Set to 0 for no noise."
                )
                
                proportional_noise = st.checkbox(
                    "Proportional Noise", 
                    value=True,
                    help="If checked, noise scales with true prices. If unchecked, constant noise across all sizes."
                )
                
                curvature_strength = st.slider(
                    "Curve Intensity", 
                    min_value=0.5, max_value=5.0, value=2.0, step=0.1,
                    help="Controls how pronounced the curve is. Higher values create more dramatic curves."
                )

        with col2:
            n_samples = st.slider(
                "Number of Training Data Points", 
                min_value=2, max_value=200, value=50,
                help="More data can help, but real-world data is often limited or costly."
            )

            max_allowed_degree_for_samples = n_samples - 1 if n_samples > 0 else 0 # Ensure positive
            
            if n_samples <= 1 : 
                 polynomial_degree = 1 # Should not happen with min_value=2 for n_samples
                 st.markdown(f"ℹ️ With only {n_samples} data sample, polynomial degree is limited.")
            elif n_samples == 2: 
                polynomial_degree = 1
                st.markdown(f"ℹ️ With {n_samples} data samples, the polynomial degree is fixed at {polynomial_degree} (a straight line).")
            else:
                slider_max_degree = min(50, max_allowed_degree_for_samples if max_allowed_degree_for_samples > 0 else 1)
                polynomial_degree = st.slider(
                    "Model Complexity (Polynomial Degree)",
                    min_value=1,
                    max_value=slider_max_degree, 
                    value=1, # Default to 1
                    help=f"Degree of the polynomial. Max sensible for {n_samples} samples: {max_allowed_degree_for_samples} (UI capped at {slider_max_degree})."
                )
            
        
        X_train, y_train, y_true_train_points = None, None, None
        unit_label, price_unit_raw = "sq m", "€" 

        if model_type == "real":
            X_train_full, y_train_full, _ = load_real_housing_data()
            unit_label, price_unit_raw = "sq ft", "$"
            if X_train_full.size == 0:
                st.error("Failed to load real housing data. Cannot proceed with training.")
                # Critical error, stop rendering this section if data is essential
                st.stop() # Added st.stop() to halt execution here
            
            min_feature_val, max_feature_val = float(np.min(X_train_full)), float(np.max(X_train_full))

            np.random.seed(user_seed) 
            if n_samples <= len(X_train_full):
                indices = np.random.choice(len(X_train_full), n_samples, replace=False)
                X_train, y_train = X_train_full[indices], y_train_full[indices]
            else:
                X_train, y_train = X_train_full, y_train_full
                st.warning(f"Requested {n_samples} samples, but real dataset only has {len(X_train_full)}. Using all available.")
        else:
            X_train, y_train, y_true_train_points = generate_housing_data(
                n_samples=n_samples, 
                noise_level=noise_level, 
                seed=user_seed, 
                model_type=model_type, 
                min_size_sqm=int(min_feature_val), 
                max_size_sqm=int(max_feature_val),
                proportional_noise=proportional_noise,
                curvature_strength=curvature_strength
            )
        
        # model = make_pipeline(
        #     PolynomialFeatures(degree=polynomial_degree, include_bias=False),
        #     LinearRegression(fit_intercept=True)
        # )

        model = make_pipeline(
            PolynomialFeatures(degree=polynomial_degree, include_bias=True),
            LinearRegression()
        )
        
        fit_successful = False
        train_rmse, min_abs_train_error, max_abs_train_error = 0.0, 0.0, 0.0
        train_mse_for_ratio = 1.0 

        if X_train is not None and X_train.size > 0 and y_train is not None and y_train.size > 0:
            try:
                model.fit(X_train, y_train)
                fit_successful = True
                y_train_pred = model.predict(X_train)
                train_mse_for_ratio = mean_squared_error(y_train, y_train_pred)
                train_rmse = np.sqrt(train_mse_for_ratio) if train_mse_for_ratio >=0 else 0.0 # ensure non-negative for sqrt
                
                abs_train_errors = np.abs(y_train - y_train_pred)
                min_abs_train_error = np.min(abs_train_errors) if abs_train_errors.size > 0 else 0.0
                max_abs_train_error = np.max(abs_train_errors) if abs_train_errors.size > 0 else 0.0
            except ValueError as ve:
                if "Sample wise sse will be returned if scalar an array" in str(ve): 
                     st.error(f"Error fitting model: This can happen if all X values are identical with a high polynomial degree. Try different data or lower degree. Details: {ve}")
                else:
                    st.error(f"Error fitting model: {ve}")
            except Exception as e:
                st.error(f"An unexpected error occurred during model fitting: {e}")
        else:
            st.warning("Training data is not available. Cannot fit the model.")

        if fit_successful:
            st.markdown("#### Training Performance Metrics")
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Training RMSE (in k{price_unit_raw})", f"{train_rmse/1000:.2f}")
            c2.metric(f"Min Abs Error (in k{price_unit_raw})", f"{min_abs_train_error/1000:.2f}")
            c3.metric(f"Max Abs Error (in k{price_unit_raw})", f"{max_abs_train_error/1000:.2f}")

            X_min_viz, X_max_viz = (np.min(X_train), np.max(X_train)) if X_train.size > 0 else (min_feature_val, max_feature_val)
            if X_min_viz == X_max_viz : X_max_viz = X_min_viz + 1 
            X_smooth_viz = np.linspace(X_min_viz, X_max_viz, 300).reshape(-1, 1)
            y_smooth_viz = model.predict(X_smooth_viz)
            
            fig_train_plot = go.Figure()
            fig_train_plot.add_trace(go.Scatter(x=X_train.flatten(), y=y_train, mode='markers', name='Training Data', marker=dict(color='blue')))
            fig_train_plot.add_trace(go.Scatter(x=X_smooth_viz.flatten(), y=y_smooth_viz.flatten(), mode='lines', name='Model Prediction', line=dict(color='red', width=2)))
            
            y_data_for_range = y_train if y_train is not None else np.array([])
            if y_smooth_viz.size > 0: y_data_for_range = np.concatenate((y_data_for_range, y_smooth_viz.flatten()))
            plot_y_min = 0
            plot_y_max = np.max(y_data_for_range) * 1.1 if y_data_for_range.size > 0 else 1000

            fig_train_plot.update_layout(height=400, title="Training Data vs. Model Prediction",
                                         xaxis_title=f"House Size ({unit_label})", yaxis_title=f"House Price ({price_unit_raw})",
                                         yaxis_range=[plot_y_min, plot_y_max])
            st.plotly_chart(fig_train_plot, use_container_width=True)
            
            num_params = polynomial_degree + 1
            if num_params == n_samples and model_type != "real":
                interp_type = "noiseless" if noise_level == 0 else "noisy"
                if train_rmse < 1e-1: 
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
            # Initialize additional session state variables for the game
            if 'current_random_size' not in st.session_state:
                st.session_state.current_random_size = _get_new_random_game_size(X_train, min_feature_val, max_feature_val)
            if 'user_predictions' not in st.session_state:
                st.session_state.user_predictions = []
            if 'model_predictions' not in st.session_state:
                st.session_state.model_predictions = []
            if 'true_prices' not in st.session_state:
                st.session_state.true_prices = []
            if 'history_sizes' not in st.session_state:
                st.session_state.history_sizes = []

            # Simplified display of the current random size
            st.markdown(f"### 🎯 Predict the price for different houses")

            st.metric("Predict Price for House:", f"{st.session_state.current_random_size:.2f} {unit_label}", delta=None, delta_color="normal")

            fig_history = go.Figure()

            # Determine plot range for model prediction line based on history and current point
            # Add model prediction line if there's history or it's the first point to predict
            # This ensures the line is drawn even for the very first prediction point.
            plot_points_x = list(st.session_state.history_sizes) + [st.session_state.current_random_size]
            if plot_points_x: # Ensure there are points to define a range
                X_min_plot = min(plot_points_x) - 10
                X_max_plot = max(plot_points_x) + 10
                if X_min_plot < X_max_plot: # Ensure valid range for linspace
                    X_smooth_game = np.linspace(min_feature_val, max_feature_val, 300).reshape(-1, 1)
                    try:
                        y_smooth_game = model.predict(X_smooth_game)
                        fig_history.add_trace(go.Scatter(
                            x=X_smooth_game.flatten(), y=y_smooth_game.flatten(), mode='lines',
                            name='Model Prediction Line', line=dict(color='red', width=2, dash='dash')
                        ))
                    except Exception as e:
                        st.warning(f"Could not draw model prediction line: {e}")
                elif len(plot_points_x) == 1: # Single point case
                     # Draw model's prediction for this single point if linspace is not possible
                    try:
                        y_single_point_model = model.predict(np.array([[plot_points_x[0]]]))[0]
                        fig_history.add_trace(go.Scatter(
                            x=[plot_points_x[0]], y=[y_single_point_model], mode='markers',
                            name='Model Prediction at Point', marker=dict(color='red', size=8, symbol='x')
                        ))
                    except Exception as e:
                         st.warning(f"Could not draw model prediction for single point: {e}")


            fig_history.add_trace(go.Scatter(
                x=[st.session_state.current_random_size], 
                y=[0], 
                mode='markers',
                name='Current Point (Predict This)', 
                marker=dict(color='orange', size=15, symbol='diamond', line=dict(width=2, color='black'))
            ))

            for i, size_val in enumerate(st.session_state.history_sizes): # Renamed size to size_val
                fig_history.add_trace(go.Scatter(
                    x=[size_val], y=[st.session_state.user_predictions[i]], mode='markers',
                    name='Your Prediction', marker=dict(color='blue', size=10),
                    showlegend=i==0 
                ))
                fig_history.add_trace(go.Scatter(
                    x=[size_val], y=[st.session_state.model_predictions[i]], mode='markers',
                    name='Model Prediction', marker=dict(color='red', size=10),
                    showlegend=i==0 
                ))
                if st.session_state.true_prices[i] is not None:
                    fig_history.add_trace(go.Scatter(
                        x=[size_val], y=[st.session_state.true_prices[i]], mode='markers',
                        name='True Price', marker=dict(color='green', size=10),
                        showlegend=i==0 
                    ))

            y_min_plot_game, y_max_plot_game = 0, (np.mean(y_train) * 2 if y_train is not None and y_train.size >0 else 100000.0) # Default y_max
            if len(st.session_state.history_sizes) > 0:
                all_y_values = (
                    st.session_state.user_predictions + 
                    st.session_state.model_predictions + 
                    [p for p in st.session_state.true_prices if p is not None]
                )
                if all_y_values: # Ensure not empty
                    y_min_plot_game = 0 
                    y_max_plot_game = max(all_y_values) * 1.1 
            fig_history.update_layout(yaxis_range=[y_min_plot_game, y_max_plot_game])


            fig_history.update_layout(
                title='Prediction Game: Your Guesses vs. Model',
                xaxis_title=f'House Size ({unit_label})',
                yaxis_title=f'House Price ({price_unit_raw})',
                xaxis_range=[min_feature_val, max_feature_val],
                height=400
            )
            st.plotly_chart(fig_history, use_container_width=True)

            input_col, button_col = st.columns(2)
            with input_col:
                user_predicted_price = st.number_input(
                    f"Your Price Prediction (k{price_unit_raw}):", 
                    min_value=0.0, 
                    # value=float(np.mean(y_train) if y_train is not None and y_train.size > 0 else 50000.0),
                    step=1000.0,
                    key=f"user_price_prediction_{st.session_state.current_random_size}" # Make key dynamic if needed
                )*1e3
            with button_col:
                st.markdown("<br/>", unsafe_allow_html=True) 
                submit_button_pressed = st.button("Submit My Prediction & See Results", use_container_width=True, type="primary")

            if submit_button_pressed:
                current_size_submitted = st.session_state.current_random_size # Use the size that was displayed
                model_predicted_price = model.predict(np.array([[current_size_submitted]]))[0]
                
                true_price_for_input = None
                if model_type != "real":
                    true_price_for_input = calculate_true_prices(
                        np.array([[current_size_submitted]]), model_type, int(min_feature_val), int(max_feature_val)
                    )[0]
                
                st.session_state.history_sizes.append(current_size_submitted)
                st.session_state.user_predictions.append(user_predicted_price)
                st.session_state.model_predictions.append(model_predicted_price)
                st.session_state.true_prices.append(true_price_for_input)
                
                # Generate a new random size for the *next* prediction round
                st.session_state.current_random_size = _get_new_random_game_size(X_train, min_feature_val, max_feature_val)
                
                st.markdown("---")
                st.markdown(f"#### Results for house size: {current_size_submitted:.2f} {unit_label}")
                
                res_c1, res_c2, res_c3 = st.columns(3)
                
                # Determine reference for error calculation
                reference_price_user = true_price_for_input if true_price_for_input is not None else model_predicted_price
                reference_price_model = true_price_for_input if true_price_for_input is not None else user_predicted_price # Comparing model to user if true is unknown
                                    
                user_error = np.abs(user_predicted_price - reference_price_user)
                model_error_val = np.abs(model_predicted_price - reference_price_model) # Renamed model_error to model_error_val
                
                res_c1.metric(f"Your Guess (k{price_unit_raw})", f"{user_predicted_price/1000:.2f}", 
                            delta=f"{-user_error/1000:.2f}k vs {'True' if true_price_for_input is not None else 'Model'}", 
                            delta_color="inverse")
                res_c2.metric(f"Model's Guess (k{price_unit_raw})", f"{model_predicted_price/1000:.2f}", 
                            delta=f"{-model_error_val/1000:.2f}k vs {'True' if true_price_for_input is not None else 'You'}", 
                            delta_color="inverse")
                
                if true_price_for_input is not None:
                    res_c3.metric(f"Actual Price (k{price_unit_raw})", f"{true_price_for_input/1000:.2f}")
                else:
                    res_c3.info("True price for this specific game point is unknown (real data). Comparison is against model/user.")
                
                st.rerun() # Rerun to update the displayed current_random_size and plot

            if len(st.session_state.history_sizes) > 0:
                st.markdown("---")
                
                true_for_rmse_calc = []
                user_preds_for_rmse = []
                model_preds_for_rmse = []

                # Determine comparison baseline for RMSE
                # If true prices are available (synthetic data), use them
                if not all(p is None for p in st.session_state.true_prices):
                    comparison_baseline = "True Prices"
                    for i, tp in enumerate(st.session_state.true_prices):
                        if tp is not None:
                            true_for_rmse_calc.append(tp)
                            user_preds_for_rmse.append(st.session_state.user_predictions[i])
                            model_preds_for_rmse.append(st.session_state.model_predictions[i])
                else: # For real data, true game prices are unknown, compare user to model
                    comparison_baseline = "Model's Predictions"
                    true_for_rmse_calc = st.session_state.model_predictions # Model is the "truth"
                    user_preds_for_rmse = st.session_state.user_predictions
                    model_preds_for_rmse = st.session_state.model_predictions


                if len(true_for_rmse_calc) > 0:

                    st.markdown(f"#### Last Prediction")

                    prices_c1, prices_c2, prices_c3 = st.columns(3)
                    prices_c1.metric(f"True Price (k{price_unit_raw})", f"{true_for_rmse_calc[-1]/1000:.2f}")
                    prices_c2.metric("Your Price (k{price_unit_raw})", f"{user_preds_for_rmse[-1]/1000:.2f}")
                    prices_c3.metric("Model Price (k{price_unit_raw})", f"{model_preds_for_rmse[-1]/1000:.2f}")
                
                    st.markdown(f"#### Overall Prediction Performance (vs. {comparison_baseline})")
                    
                    user_rmse = np.sqrt(mean_squared_error(true_for_rmse_calc, user_preds_for_rmse))
                    # Model RMSE is 0 if comparing model against itself
                    model_rmse = np.sqrt(mean_squared_error(true_for_rmse_calc, model_preds_for_rmse)) 
                                        
                    score_c1, score_c2 = st.columns(2)
                    score_c1.metric(f"Your RMSE (k{price_unit_raw})", f"{user_rmse/1000:.2f}")
                    score_c2.metric(f"Model's RMSE (k{price_unit_raw})", f"{model_rmse/1000:.2f}")
                    
                    # Adjusted balloon logic: only if comparing against true prices and model_rmse is not effectively zero
                    if comparison_baseline == "True Prices" and user_rmse < model_rmse and not np.isclose(model_rmse, 0):
                        # st.balloons() # <-- Removed balloons as requested
                        st.success("You're outperforming the model against true prices! 🎉")
                    elif model_rmse < user_rmse : # Handles both "True Prices" and "Model's Predictions" baseline
                        st.info("The model is currently more accurate. Keep trying!")
                    elif np.isclose(user_rmse, model_rmse):
                         st.info("You and the model are performing similarly!")
                    # else: user_rmse is likely higher or model_rmse was zero


                st.markdown("#### Prediction History Table")
                history_df_data = {
                    'Size': st.session_state.history_sizes,
                    'Your Prediction': [f"{p/1000:.2f}k" for p in st.session_state.user_predictions],
                    'Model Prediction': [f"{p/1000:.2f}k" for p in st.session_state.model_predictions],
                    'True Price': [f"{p/1000:.2f}k" if p is not None else "Unknown" for p in st.session_state.true_prices]
                }

                user_errors_display = []
                model_errors_display = []

                for i, tp_hist in enumerate(st.session_state.true_prices):
                    user_pred_hist = st.session_state.user_predictions[i]
                    model_pred_hist = st.session_state.model_predictions[i]
                    
                    ref_price_hist = tp_hist if tp_hist is not None else model_pred_hist # For user error against true or model
                    user_errors_display.append(f"{abs(user_pred_hist - ref_price_hist)/1000:.2f}k")

                    ref_price_model_hist = tp_hist if tp_hist is not None else user_pred_hist # For model error against true or user
                    model_errors_display.append(f"{abs(model_pred_hist - ref_price_model_hist)/1000:.2f}k")

                history_df_data['Your Error'] = user_errors_display
                history_df_data['Model Error'] = model_errors_display
                history_df = pd.DataFrame(history_df_data)
                
                st.dataframe(history_df, use_container_width=True)

            if st.button("Reset Prediction Game", use_container_width=True):
                st.session_state.history_sizes = []
                st.session_state.user_predictions = []
                st.session_state.model_predictions = []
                st.session_state.true_prices = []
                st.session_state.current_random_size = _get_new_random_game_size(X_train, min_feature_val, max_feature_val)
                if 'single_point_warning' in st.session_state: # Clean up warning state on reset
                    del st.session_state.single_point_warning
                st.rerun()

    # --- Section 4: Model Evaluation on Unseen Data ---
    # (Rest of the code remains the same)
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
        if not fit_successful: # Ensure this check uses the correct fit_successful from section 2
            st.warning("Train a model (Step 2) before evaluating on a test set.")
            # return # Replaced by st.stop() for clarity that execution of this section stops
            st.stop()


        test_size = st.slider(
            "Number of Test Data Points", min_value=5, max_value=200, value=100, key="test_size_slider",
            help="How many *new, unseen* data points to use for final evaluation."
        )
        
        X_test, y_test, y_true_test_points = None, None, None
        if model_type == "real":
            # Need to ensure X_train_full is available here. It's defined in section 2.
            # This assumes X_train_full was loaded. If not, load_real_housing_data() should be called,
            # or ensure it's passed or accessible if Section 2 failed to load it but Section 4 is reached.
            # For simplicity, we assume X_train_full is populated if model_type is real and fit was successful.
            if 'X_train_full' not in locals() and 'X_train_full' not in globals():
                 # Attempt to load if not available, though ideally it's from Section 2's scope
                 _X_train_full_temp, _y_train_full_temp, _ = load_real_housing_data()
                 if _X_train_full_temp.size == 0:
                     st.error("Real data not loaded, cannot generate a real test set.")
                     st.stop()
                 X_train_full_ref = _X_train_full_temp # Use temp if loaded here
                 y_train_full_ref = _y_train_full_temp
            else:
                 X_train_full_ref = X_train_full # Use from Section 2
                 y_train_full_ref = y_train_full


            if X_train_full_ref.size > 0:
                all_indices = np.arange(len(X_train_full_ref))
                np.random.seed(user_seed + 1) 
                
                # Ensure test indices are different from training indices if X_train was sampled
                # This is a simplified approach. For robust splitting, sklearn.model_selection.train_test_split
                # should be used on X_train_full *before* section 2's X_train sampling.
                # Given current structure, we just sample differently.
                
                num_available_for_test = len(X_train_full_ref)
                # If X_train (from Section 2) exists and was sampled from X_train_full_ref, try to get disjoint set
                # This is complex without knowing original training indices. Simplest: sample with different seed.
                # The current code already uses user_seed + 1 for test data.

                actual_test_size = min(test_size, num_available_for_test)
                if test_size > num_available_for_test:
                    st.warning(f"Requested {test_size} test samples, but only {num_available_for_test} available in the full real dataset. Using {num_available_for_test}.")

                if actual_test_size > 0 :
                    test_indices = np.random.choice(all_indices, actual_test_size, replace=False if actual_test_size <= num_available_for_test else True)
                    X_test, y_test = X_train_full_ref[test_indices], y_train_full_ref[test_indices]
                    y_true_test_points = y_test # For real data, observed y is the "true" point
                else:
                    st.error("Cannot generate test set, not enough data points available.")
                    st.stop()
            else:
                st.error("Real data not loaded (X_train_full_ref is empty), cannot generate a real test set.")
                st.stop()
        else: # Synthetic data
            # Use the min_feature_val and max_feature_val from Section 2 context
            X_test, y_test, y_true_test_points = generate_housing_data(
                n_samples=test_size, noise_level=noise_level, seed=user_seed + 1, 
                model_type=model_type, min_size_sqm=int(min_feature_val), max_size_sqm=int(max_feature_val),
                proportional_noise=proportional_noise,
                curvature_strength=curvature_strength
            )

        if X_test is None or X_test.size == 0 or y_test is None or y_test.size == 0:
            st.warning("Test data is not available for evaluation.")
            st.stop()


        y_test_pred = model.predict(X_test)
        test_mse_for_ratio = mean_squared_error(y_test, y_test_pred)
        test_rmse = np.sqrt(test_mse_for_ratio) if test_mse_for_ratio >=0 else 0.0
        abs_test_errors = np.abs(y_test - y_test_pred)
        min_abs_test_error = np.min(abs_test_errors) if abs_test_errors.size > 0 else 0.0
        max_abs_test_error = np.max(abs_test_errors) if abs_test_errors.size > 0 else 0.0
        
        st.markdown("#### Test Performance Metrics")
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric(f"Training RMSE (k{price_unit_raw})", f"{train_rmse/1000:.2f}") # train_rmse is from Section 2
        tc2.metric(f"Test RMSE (k{price_unit_raw})", f"{test_rmse/1000:.2f}")
        tc3.metric(f"Max Abs Error (k{price_unit_raw})", f"{max_abs_test_error/1000:.2f}")

        error_ratio_mse = (test_mse_for_ratio / train_mse_for_ratio) if train_mse_for_ratio > 1e-12 else float('inf')
        tc4.metric("Test/Train MSE Ratio", f"{error_ratio_mse:.2f}" if error_ratio_mse != float('inf') else "Inf (Train MSE near zero)")
        
        fig_test_plot = go.Figure()
        fig_test_plot.add_trace(go.Scatter(x=X_test.flatten(), y=y_test, mode='markers', name='Test Data', marker=dict(color='purple')))
        
        # Determine combined range for smooth plot
        X_combined_min_val = min_feature_val # Default to overall min
        X_combined_max_val = max_feature_val # Default to overall max

        if X_train is not None and X_train.size > 0 and X_test is not None and X_test.size > 0:
            X_combined_min_val = min(np.min(X_train), np.min(X_test))
            X_combined_max_val = max(np.max(X_train), np.max(X_test))
        elif X_test is not None and X_test.size > 0:
            X_combined_min_val = np.min(X_test)
            X_combined_max_val = np.max(X_test)
        elif X_train is not None and X_train.size > 0:
            X_combined_min_val = np.min(X_train)
            X_combined_max_val = np.max(X_train)
        
        if X_combined_min_val == X_combined_max_val: X_combined_max_val = X_combined_min_val + 1

        X_smooth_test_viz = np.linspace(X_combined_min_val, X_combined_max_val, 300).reshape(-1, 1)
        y_smooth_test_viz = model.predict(X_smooth_test_viz)
        fig_test_plot.add_trace(go.Scatter(x=X_smooth_test_viz.flatten(), y=y_smooth_test_viz.flatten(), mode='lines', name='Model Prediction', line=dict(color='red', width=2)))

        if model_type != "real":
            # For synthetic, plot true function over the combined range
            X_for_true_func_plot_test = np.array([[X_combined_min_val], [X_combined_max_val]]) # Use range for get_true_function
            X_true_func_test_viz, y_true_func_test_viz = get_true_function_visualization_points(
                X_for_true_func_plot_test, model_type, int(min_feature_val), int(max_feature_val)
            )
            if X_true_func_test_viz.size > 0 :
                fig_test_plot.add_trace(go.Scatter(x=X_true_func_test_viz.flatten(), y=y_true_func_test_viz.flatten(), mode='lines', name='True Underlying Function', line=dict(color='green', dash='dash', width=2)))
        
        y_data_for_test_range_plot = y_test if y_test is not None else np.array([])
        if y_smooth_test_viz.size > 0: y_data_for_test_range_plot = np.concatenate((y_data_for_test_range_plot, y_smooth_test_viz.flatten()))
        if y_true_test_points is not None and model_type != "real" and y_true_func_test_viz.size > 0 : # Add true function points to range if synthetic
            y_data_for_test_range_plot = np.concatenate((y_data_for_test_range_plot, y_true_func_test_viz.flatten()))

        test_plot_y_min_val = 0
        test_plot_y_max_val = np.max(y_data_for_test_range_plot) * 1.1 if y_data_for_test_range_plot.size > 0 else 1000

        fig_test_plot.update_layout(height=400, title="Test Data vs. Model Prediction",
                               xaxis_title=f"House Size ({unit_label})", yaxis_title=f"House Price ({price_unit_raw})",
                               yaxis_range=[test_plot_y_min_val, test_plot_y_max_val])
        st.plotly_chart(fig_test_plot, use_container_width=True)
        
        st.markdown("#### Interpreting Model Performance:")
        textual_diagnosis = ""
        underlying_is_complex = model_type in ["inverse", "sinusoidal", "real"] # Real data is also complex

        if polynomial_degree == 1 and underlying_is_complex and train_rmse > (0.2 * (np.mean(y_train) if y_train is not None and y_train.size >0 else 1)): # Added condition for high train_rmse
            textual_diagnosis = (
                f"**Diagnosis: Likely High Bias (Underfitting)**\n\n"
                f"Your model is a straight line (degree {polynomial_degree}), but the data has a more complex pattern. "
                f"The model is too simple to capture these nuances, resulting in significant errors on both training and test data.\n\n"
                f"**Recommendation**: Increase the model complexity by choosing a higher polynomial degree."
            )
            st.error(textual_diagnosis)
            
        elif error_ratio_mse > 3.0 and polynomial_degree > (3 if not underlying_is_complex else 5) and test_rmse > (0.1 * (np.mean(y_test) if y_test is not None and y_test.size > 0 else 1)): # Added condition for high test_rmse
            textual_diagnosis = (
                f"**Diagnosis: Likely High Variance (Overfitting)**\n\n"
                f"The model (degree {polynomial_degree}) appears overly complex for the training data. "
                f"While it may fit the training data well (low Training RMSE), its performance on unseen test data is substantially worse (high Test RMSE and Test/Train Ratio > 3). "
                f"The model has likely learned noise and specific quirks from the training set rather than the general underlying pattern.\n\n"
                f"**Recommendation**: Reduce model complexity (lower polynomial degree), gather more diverse training data if possible, or consider regularization techniques (not covered in this module)."
            )
            st.warning(textual_diagnosis)
            
        elif test_rmse < (0.05 * (np.mean(y_test) if y_test is not None and y_test.size >0 else (train_rmse if train_rmse >0 else 1))) and model_type != "real" and noise_level < 0.05:
            textual_diagnosis = (
                f"**Diagnosis: Excellent Fit on Low-Noise Data**\n\n"
                f"The model demonstrates very low error on both training and test sets (Test RMSE is less than 5% of the average test price). "
                f"For this synthetic data with low noise, this indicates that the model's complexity (degree {polynomial_degree}) "
                f"is well-suited to capturing the true underlying function, and it generalizes well."
            )
            st.success(textual_diagnosis)
            
        else: # General case for balanced or other scenarios
            textual_diagnosis = (
                f"**Diagnosis: Evaluating the Balance**\n\n"
                f"Your model's performance (Degree {polynomial_degree}): Training RMSE: {train_rmse/1000:.2f}k, Test RMSE: {test_rmse/1000:.2f}k, Test/Train MSE Ratio: {error_ratio_mse:.2f}.\n\n"
                f"- A Test/Train MSE ratio near 1.0 and low Test RMSE suggests good generalization.\n"
                f"- If both Training and Test RMSE are high, the model might still be too simple (underfitting) for the underlying data complexity, even if the ratio is good.\n"
                f"- If the Test RMSE is significantly higher than Training RMSE (e.g., ratio > 2-3), it might be overfitting, especially if Training RMSE is very low.\n"
                f"- If the true data is very noisy (high `noise_level` for synthetic, or inherently for real data), even an optimal model will have some irreducible error reflected in both RMSE values.\n\n"
                f"The 'best' model complexity aims for the lowest possible Test RMSE, indicating good predictive power on unseen data. Consider the interplay of model complexity, data noise, and the amount of training data."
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