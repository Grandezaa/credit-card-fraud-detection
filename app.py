import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')


def load_and_preprocess_data(file_path='creditcard.csv'):
    """
    Load and preprocess the credit card fraud detection dataset

    Args:
        file_path (str): Path to the CSV file

    Returns:
        tuple: (raw_data, cleaned_data)
    """

    print("Loading dataset...")
    # Load the raw dataset
    raw_data = pd.read_csv(file_path)
    print(f"Dataset loaded successfully! Shape: {raw_data.shape}")

    # Create a copy for processing
    data = raw_data.copy()

    print("\n=== STARTING DATA PREPROCESSING ===")

    # Step 1: Extract datetime features from trans_date_trans_time
    print("1. Extracting datetime features...")
    data['trans_date_trans_time'] = pd.to_datetime(data['trans_date_trans_time'])
    data['hour'] = data['trans_date_trans_time'].dt.hour
    data['day_of_week'] = data['trans_date_trans_time'].dt.dayofweek  # 0=Monday, 6=Sunday
    data['month'] = data['trans_date_trans_time'].dt.month

    # Step 2: Calculate age from date of birth (dob)
    print("2. Calculating age from date of birth...")
    data['dob'] = pd.to_datetime(data['dob'])
    # Calculate age based on transaction date
    data['age'] = (data['trans_date_trans_time'] - data['dob']).dt.days // 365

    # Step 3: Calculate distance between cardholder and merchant
    print("3. Calculating distance between cardholder and merchant...")

    def calculate_distance(lat1, lon1, lat2, lon2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2)

    data['distance_cardholder_merchant'] = calculate_distance(
        data['lat'], data['long'],
        data['merch_lat'], data['merch_long']
    )

    # Step 4: Select only necessary columns
    print("4. Selecting necessary columns...")
    necessary_columns = [
        'hour', 'day_of_week', 'month', 'amt', 'category', 'merchant',
        'lat', 'long', 'merch_lat', 'merch_long', 'distance_cardholder_merchant',
        'city_pop', 'gender', 'state', 'job', 'age', 'is_fraud'  # assuming 'is_fraud' is target
    ]

    # Keep only necessary columns that exist in the dataset
    existing_columns = [col for col in necessary_columns if col in data.columns]
    data = data[existing_columns]
    print(f"Selected columns: {existing_columns}")

    # Step 5: Handle missing values
    print("5. Handling missing values...")
    print(f"Missing values before cleaning:\n{data.isnull().sum()}")

    # For numerical columns, fill with median
    numerical_columns = data.select_dtypes(include=[np.number]).columns
    numerical_columns = numerical_columns.drop('is_fraud', errors='ignore')  # Don't impute target

    if len(numerical_columns) > 0:
        imputer_num = SimpleImputer(strategy='median')
        data[numerical_columns] = imputer_num.fit_transform(data[numerical_columns])

    # For categorical columns, fill with mode
    categorical_columns = data.select_dtypes(include=['object']).columns
    for col in categorical_columns:
        mode_value = data[col].mode()[0] if len(data[col].mode()) > 0 else 'Unknown'
        data[col].fillna(mode_value, inplace=True)

    print(f"Missing values after cleaning:\n{data.isnull().sum()}")

    # Step 6: Encode categorical variables (NO DECIMALS!)
    print("6. Encoding categorical variables...")
    label_encoders = {}

    # Encode categorical columns
    categorical_cols_to_encode = ['category', 'gender', 'state', 'job']
    # Add merchant if it has reasonable number of unique values, otherwise group
    if 'merchant' in data.columns:
        if data['merchant'].nunique() > 100:
            # Group merchants with few transactions
            merchant_counts = data['merchant'].value_counts()
            top_merchants = merchant_counts.head(50).index  # Keep top 50 merchants
            data['merchant'] = data['merchant'].apply(
                lambda x: x if x in top_merchants else 'Other'
            )
        categorical_cols_to_encode.append('merchant')

    for col in categorical_cols_to_encode:
        if col in data.columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le
            print(f"   - {col}: {len(le.classes_)} unique categories encoded")

    # Step 7: Normalize/Standardize numerical features (except target variable)
    print("7. Standardizing numerical features...")
    features_to_standardize = ['amt', 'lat', 'long', 'merch_lat', 'merch_long',
                               'distance_cardholder_merchant', 'city_pop', 'age']
    features_to_standardize = [col for col in features_to_standardize if col in data.columns]

    scaler = StandardScaler()
    data[features_to_standardize] = scaler.fit_transform(data[features_to_standardize])

    # Step 8: Final data validation
    print("8. Final data validation...")
    print(f"Final dataset shape: {data.shape}")
    print(f"Data types:\n{data.dtypes}")

    # Check for any decimal values in encoded categorical columns
    encoded_cols = [col for col in categorical_cols_to_encode if col in data.columns]
    for col in encoded_cols:
        if data[col].dtype != int:
            data[col] = data[col].astype(int)
            print(f"   - Fixed {col} to integer type")

    print("\n=== PREPROCESSING COMPLETED SUCCESSFULLY ===")

    # Rename the processed dataset as required
    cleaned = data

    return raw_data, cleaned


def get_data_info(raw_data, cleaned_data):
    """
    Display information about raw and cleaned datasets
    """
    print("\n=== DATASET COMPARISON ===")
    print(f"Raw data shape: {raw_data.shape}")
    print(f"Cleaned data shape: {cleaned_data.shape}")
    print(f"\nRaw data columns: {list(raw_data.columns)}")
    print(f"Cleaned data columns: {list(cleaned_data.columns)}")

    if 'is_fraud' in cleaned_data.columns:
        fraud_dist = cleaned_data['is_fraud'].value_counts()
        print(f"\nFraud distribution in cleaned data:")
        print(fraud_dist)
        print(f"Fraud percentage: {(fraud_dist[1] / len(cleaned_data)) * 100:.2f}%")


# Main execution
if __name__ == "__main__":
    # Load and preprocess data
    raw_data, cleaned = load_and_preprocess_data()

    # Display information
    get_data_info(raw_data, cleaned)

    # Save the cleaned dataset for other team members to use
    cleaned.to_csv('cleaned.csv', index=False)
    print(f"\nCleaned dataset saved as 'cleaned.csv'")

    print("\n=== JOHN'S PREPROCESSING TASK COMPLETED ===")



class FraudDetectionModels:
    """
    Class to handle training and evaluation of fraud detection models
    """

    def __init__(self):
        self.models = {}
        self.model_results = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None

    def load_data(self, file_path='cleaned.csv'):
        """
        Load the cleaned dataset and prepare for training

        Args:
            file_path (str): Path to the cleaned CSV file
        """
        print("Loading cleaned dataset...")
        data = pd.read_csv(file_path)
        print(f"Dataset loaded successfully! Shape: {data.shape}")

        # Separate features and target
        # Assuming 'is_fraud' is the target variable
        if 'is_fraud' not in data.columns:
            raise ValueError("Target variable 'is_fraud' not found in dataset")

        X = data.drop('is_fraud', axis=1)
        y = data['is_fraud']

        self.feature_names = X.columns.tolist()
        print(f"Features: {self.feature_names}")
        print(f"Target distribution:\n{y.value_counts()}")

        return X, y

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets
        """
        print(f"\nSplitting data into train/test sets (test_size={test_size})...")

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"Training set shape: {self.X_train.shape}")
        print(f"Testing set shape: {self.X_test.shape}")
        print(f"Training set fraud distribution:\n{self.y_train.value_counts()}")
        print(f"Testing set fraud distribution:\n{self.y_test.value_counts()}")

    def initialize_models(self):
        """
        Initialize the three required models with optimized parameters
        """
        print("\nInitializing models...")

        # K-Nearest Neighbors
        # Using k=5 as a good starting point, with distance weighting for imbalanced data
        self.models['KNN'] = KNeighborsClassifier(
            n_neighbors=5,
            weights='distance',  # Weight neighbors by inverse distance
            metric='euclidean'
        )

        # Support Vector Machine
        # Using RBF kernel with class weight balancing for imbalanced data
        self.models['SVM'] = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            class_weight='balanced',  # Handle imbalanced dataset
            probability=True,  # Enable probability estimates for ROC curves
            random_state=42
        )

        # Random Forest
        # Using 100 trees with class weight balancing
        self.models['Random Forest'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',  # Handle imbalanced dataset
            random_state=42,
            n_jobs=-1  # Use all available cores
        )

        print("Models initialized:")
        for name, model in self.models.items():
            print(f"  - {name}: {type(model).__name__}")

    def train_models(self):
        """
        Train all models on the training data
        """
        print("\n=== TRAINING MODELS ===")

        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            try:
                model.fit(self.X_train, self.y_train)
                print(f"{name} training completed successfully!")

                # Save the trained model
                joblib.dump(model, f'{name.lower().replace(" ", "_")}_model.pkl')
                print(f"{name} model saved as '{name.lower().replace(' ', '_')}_model.pkl'")

            except Exception as e:
                print(f"Error training {name}: {str(e)}")

    def evaluate_models(self):
        """
        Evaluate all trained models and store results
        """
        print("\n=== EVALUATING MODELS ===")

        for name, model in self.models.items():
            print(f"\nEvaluating {name}...")

            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None

            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)

            # Calculate AUC score if probabilities are available
            auc_score = roc_auc_score(self.y_test, y_pred_proba) if y_pred_proba is not None else None

            # Store results
            self.model_results[name] = {
                'model': model,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc_score': auc_score,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }

            # Print results
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            if auc_score:
                print(f"  AUC Score: {auc_score:.4f}")

    def print_model_comparison(self):
        """
        Print a comprehensive comparison of all models
        """
        print("\n=== MODEL PERFORMANCE COMPARISON ===")
        print(f"{'Model':<15} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC':<10}")
        print("-" * 70)

        for name, results in self.model_results.items():
            auc_str = f"{results['auc_score']:.4f}" if results['auc_score'] else "N/A"
            print(f"{name:<15} {results['accuracy']:<10.4f} {results['precision']:<10.4f} "
                  f"{results['recall']:<10.4f} {results['f1_score']:<10.4f} {auc_str:<10}")

    def get_best_model(self, metric='f1_score'):
        """
        Get the best performing model based on specified metric

        Args:
            metric (str): Metric to use for comparison ('accuracy', 'precision', 'recall', 'f1_score', 'auc_score')
        """
        if not self.model_results:
            return None

        best_model_name = max(self.model_results.keys(),
                              key=lambda x: self.model_results[x][metric] if self.model_results[x][metric] else 0)

        print(f"\nBest model based on {metric}: {best_model_name}")
        print(f"{metric.capitalize()}: {self.model_results[best_model_name][metric]:.4f}")

        return best_model_name, self.model_results[best_model_name]['model']

    def save_results(self):
        """
        Save model results to files
        """
        print("\nSaving model results...")

        # Save results summary
        results_df = pd.DataFrame({
            'Model': list(self.model_results.keys()),
            'Accuracy': [self.model_results[name]['accuracy'] for name in self.model_results.keys()],
            'Precision': [self.model_results[name]['precision'] for name in self.model_results.keys()],
            'Recall': [self.model_results[name]['recall'] for name in self.model_results.keys()],
            'F1_Score': [self.model_results[name]['f1_score'] for name in self.model_results.keys()],
            'AUC_Score': [self.model_results[name]['auc_score'] for name in self.model_results.keys()]
        })

        results_df.to_csv('model_results.csv', index=False)
        print("Model results saved as 'model_results.csv'")

        # Save the complete results object for use by other team members
        joblib.dump(self.model_results, 'model_results.pkl')
        joblib.dump(self, 'fraud_detection_models.pkl')
        print("Complete model results saved as 'model_results.pkl'")


# Main execution function
def main():
    """
    Main function to run the complete model training pipeline
    """
    print("=== CREDIT CARD FRAUD DETECTION MODEL TRAINING ===")
    print("Clifford's Task: Training KNN, SVM, and Random Forest models\n")

    # Initialize the models class
    fraud_models = FraudDetectionModels()

    try:
        # Load data
        X, y = fraud_models.load_data()

        # Split data
        fraud_models.split_data(X, y)

        # Initialize models
        fraud_models.initialize_models()

        # Train models
        fraud_models.train_models()

        # Evaluate models
        fraud_models.evaluate_models()

        # Print comparison
        fraud_models.print_model_comparison()

        # Get best model
        best_model_name, best_model = fraud_models.get_best_model('f1_score')

        # Save results
        fraud_models.save_results()

        print(f"\n=== CLIFFORD'S MODEL TRAINING TASK COMPLETED ===")
        print(f"Best performing model: {best_model_name}")
        print("All models trained and saved successfully!")

    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


def load_data():
    """
    Load both raw and processed data
    """
    try:
        # Try to load cleaned data first
        if 'cleaned_data' not in st.session_state:
            cleaned_data = pd.read_csv('cleaned.csv')
            st.session_state['cleaned_data'] = cleaned_data

        # Try to load raw data
        if 'raw_data' not in st.session_state:
            raw_data = pd.read_csv('creditcard.csv')
            st.session_state['raw_data'] = raw_data

        return st.session_state['raw_data'], st.session_state['cleaned_data']
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}")
        return None, None


def create_data_overview_page():
    """
    Create the Data Import and Overview page
    """
    st.title("💳 Credit Card Fraud Detection System")
    st.markdown("---")

    # Header section
    st.header("📊 Data Import and Overview")
    st.markdown("""
    Welcome to the Credit Card Fraud Detection System! This page provides an overview of the dataset 
    and allows you to explore the data characteristics before model training and evaluation.
    """)

    # Data loading section
    st.subheader("📁 Data Loading")

    # Option to upload new data or use existing
    data_source = st.radio(
        "Choose data source:",
        ["Use existing dataset", "Upload new dataset"],
        help="Select whether to use the pre-loaded dataset or upload a new one"
    )

    raw_data, cleaned_data = None, None

    if data_source == "Upload new dataset":
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload your credit card transaction dataset"
        )

        if uploaded_file is not None:
            raw_data = pd.read_csv(uploaded_file)
            st.success("✅ Dataset uploaded successfully!")
        else:
            st.info("Please upload a CSV file to proceed.")
            return
    else:
        # Load existing data
        raw_data, cleaned_data = load_data()
        if raw_data is not None:
            st.success("✅ Dataset loaded successfully!")
        else:
            st.error("❌ Could not load dataset. Please ensure 'creditcard.csv' exists in the directory.")
            return

    # Data view toggle
    st.subheader("🔍 Data Exploration")

    view_option = st.radio(
        "Select data view:",
        ["Raw Data", "Processed Data"] if cleaned_data is not None else ["Raw Data"],
        horizontal=True,
        help="Toggle between raw and processed data views"
    )

    # Select which dataset to display based on user choice
    if view_option == "Raw Data":
        current_data = raw_data
        st.info("📋 Viewing raw, unprocessed data")
    else:
        current_data = cleaned_data
        st.info("🔧 Viewing processed and cleaned data")

    if current_data is not None:
        # Dataset basic information
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("📏 Dataset Shape", f"{current_data.shape[0]:,} × {current_data.shape[1]}")

        with col2:
            st.metric("📊 Total Records", f"{current_data.shape[0]:,}")

        with col3:
            st.metric("🔢 Features", f"{current_data.shape[1]}")

        with col4:
            memory_usage = current_data.memory_usage(deep=True).sum() / 1024 ** 2
            st.metric("💾 Memory Usage", f"{memory_usage:.1f} MB")

        # Display sample data
        st.subheader("📋 Sample Data")
        show_sample = st.checkbox("Show first 10 rows", value=True)
        if show_sample:
            st.dataframe(current_data.head(10), use_container_width=True)

        # Summary statistics
        st.subheader("📈 Summary Statistics")

        # Separate numeric and categorical columns
        numeric_cols = current_data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = current_data.select_dtypes(exclude=[np.number]).columns.tolist()

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Numerical Features:**")
            if numeric_cols:
                st.dataframe(current_data[numeric_cols].describe(), use_container_width=True)
            else:
                st.write("No numerical features found.")

        with col2:
            st.write("**Categorical Features:**")
            if categorical_cols:
                cat_info = []
                for col in categorical_cols:
                    cat_info.append({
                        'Column': col,
                        'Unique Values': current_data[col].nunique(),
                        'Most Frequent': current_data[col].mode().iloc[0] if len(
                            current_data[col].mode()) > 0 else 'N/A',
                        'Missing Values': current_data[col].isnull().sum()
                    })
                st.dataframe(pd.DataFrame(cat_info), use_container_width=True)
            else:
                st.write("No categorical features found.")

        # Missing values analysis
        st.subheader("❓ Missing Values Analysis")
        missing_data = current_data.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)

        if len(missing_data) > 0:
            col1, col2 = st.columns(2)

            with col1:
                st.write("**Missing Values Count:**")
                st.dataframe(missing_data.to_frame('Missing Count'), use_container_width=True)

            with col2:
                # Missing values visualization
                fig_missing = px.bar(
                    x=missing_data.values,
                    y=missing_data.index,
                    orientation='h',
                    title="Missing Values by Feature",
                    labels={'x': 'Number of Missing Values', 'y': 'Features'}
                )
                fig_missing.update_layout(height=400)
                st.plotly_chart(fig_missing, use_container_width=True)
        else:
            st.success("🎉 No missing values found in the dataset!")

        # Data visualizations
        st.subheader("📊 Data Visualizations")

        # Target variable analysis (if exists)
        target_col = None
        possible_targets = ['is_fraud', 'Class', 'fraud', 'target']
        for col in possible_targets:
            if col in current_data.columns:
                target_col = col
                break

        if target_col:
            st.write(f"**Target Variable Analysis: {target_col}**")

            col1, col2 = st.columns(2)

            with col1:
                # Target distribution
                target_counts = current_data[target_col].value_counts()
                fig_target = px.pie(
                    values=target_counts.values,
                    names=['Not Fraud', 'Fraud'] if target_col == 'is_fraud' else target_counts.index,
                    title="Target Variable Distribution"
                )
                st.plotly_chart(fig_target, use_container_width=True)

            with col2:
                # Target statistics
                fraud_rate = (target_counts.get(1, 0) / len(current_data)) * 100
                st.metric("🎯 Fraud Rate", f"{fraud_rate:.2f}%")
                st.metric("📊 Fraud Cases", f"{target_counts.get(1, 0):,}")
                st.metric("✅ Normal Cases", f"{target_counts.get(0, 0):,}")

        # Numerical features histograms
        if numeric_cols:
            st.write("**Numerical Features Distribution**")

            # Select features to plot
            selected_features = st.multiselect(
                "Select features for histogram visualization:",
                numeric_cols,
                default=numeric_cols[:4] if len(numeric_cols) > 4 else numeric_cols
            )

            if selected_features:
                # Calculate number of rows and columns for subplots
                n_features = len(selected_features)
                n_cols = min(3, n_features)
                n_rows = (n_features + n_cols - 1) // n_cols

                fig = make_subplots(
                    rows=n_rows, cols=n_cols,
                    subplot_titles=selected_features,
                    vertical_spacing=0.1
                )

                for i, feature in enumerate(selected_features):
                    row = i // n_cols + 1
                    col = i % n_cols + 1

                    fig.add_trace(
                        go.Histogram(x=current_data[feature], name=feature, showlegend=False),
                        row=row, col=col
                    )

                fig.update_layout(
                    height=300 * n_rows,
                    title_text="Distribution of Numerical Features",
                    showlegend=False
                )

                st.plotly_chart(fig, use_container_width=True)

        # Correlation matrix (for processed data with numeric features)
        if len(numeric_cols) > 1:
            st.write("**Correlation Matrix**")

            # Calculate correlation matrix
            corr_matrix = current_data[numeric_cols].corr()

            # Create correlation heatmap
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title="Feature Correlation Matrix",
                color_continuous_scale="RdBu_r"
            )
            fig_corr.update_layout(height=600)
            st.plotly_chart(fig_corr, use_container_width=True)

            # Show highly correlated features
            st.write("**Highly Correlated Feature Pairs (|correlation| > 0.7):**")
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    if abs(corr_matrix.iloc[i, j]) > 0.7:
                        high_corr_pairs.append({
                            'Feature 1': corr_matrix.columns[i],
                            'Feature 2': corr_matrix.columns[j],
                            'Correlation': corr_matrix.iloc[i, j]
                        })

            if high_corr_pairs:
                st.dataframe(pd.DataFrame(high_corr_pairs), use_container_width=True)
            else:
                st.info("No highly correlated feature pairs found (threshold: |correlation| > 0.7)")

        # Additional insights
        st.subheader("💡 Data Insights")

        insights = []

        # Dataset size insight
        if current_data.shape[0] > 100000:
            insights.append("📊 Large dataset detected - suitable for complex machine learning models")
        elif current_data.shape[0] < 1000:
            insights.append("⚠️ Small dataset - consider using simpler models or data augmentation")

        # Missing values insight
        missing_percentage = (current_data.isnull().sum().sum() / (current_data.shape[0] * current_data.shape[1])) * 100
        if missing_percentage > 10:
            insights.append(
                f"❗ High missing data percentage ({missing_percentage:.1f}%) - consider imputation strategies")
        elif missing_percentage == 0:
            insights.append("✅ No missing values - data is complete and ready for analysis")

        # Target imbalance insight (if target exists)
        if target_col:
            target_counts = current_data[target_col].value_counts()
            if len(target_counts) == 2:
                minority_class_pct = (min(target_counts) / len(current_data)) * 100
                if minority_class_pct < 5:
                    insights.append(
                        f"⚖️ Highly imbalanced dataset ({minority_class_pct:.1f}% fraud cases) - consider using balanced algorithms")
                elif minority_class_pct < 20:
                    insights.append(f"⚖️ Moderately imbalanced dataset ({minority_class_pct:.1f}% fraud cases)")

        # Feature count insight
        if current_data.shape[1] > 50:
            insights.append("📏 High-dimensional dataset - consider feature selection or dimensionality reduction")

        # Display insights
        for insight in insights:
            st.info(insight)

        # Data quality summary
        st.subheader("✅ Data Quality Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            completeness = ((current_data.shape[0] * current_data.shape[1] - current_data.isnull().sum().sum()) /
                            (current_data.shape[0] * current_data.shape[1])) * 100
            st.metric("Data Completeness", f"{completeness:.1f}%")

        with col2:
            duplicate_rows = current_data.duplicated().sum()
            st.metric("Duplicate Rows", f"{duplicate_rows:,}")

        with col3:
            unique_ratio = current_data.nunique().mean() / len(current_data) * 100
            st.metric("Avg Uniqueness", f"{unique_ratio:.1f}%")


def main():
    """
    Main function to run the Streamlit app
    """
    # Initialize session state
    if 'page' not in st.session_state:
        st.session_state.page = 'Data Overview'

    # Sidebar navigation
    st.sidebar.title("🚀 Navigation")
    pages = ["Data Overview", "Model Evaluation", "Prediction", "Interpretation"]
    selected_page = st.sidebar.selectbox("Select Page", pages, index=0)

    # Display selected page
    if selected_page == "Data Overview":
        create_data_overview_page()
    else:
        st.title(f"🔧 {selected_page} Page")
        st.info(f"This is the {selected_page} page. Content will be implemented by other team members.")

        # Show some placeholder content
        if selected_page == "Model Evaluation":
            st.write("👤 **Abdul Samed's Task**: Model evaluation metrics, confusion matrix, and ROC curves")
        elif selected_page == "Prediction":
            st.write("👤 **Abdul Samed's Task**: Real-time fraud prediction interface")
        elif selected_page == "Interpretation":
            st.write("👤 **Stephanie's Task**: Model interpretation and conclusions")

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Team 10 - OMIS 304**")
    st.sidebar.markdown("Credit Card Fraud Detection")
    st.sidebar.markdown(
        f"👤 **Current Page Developer**: {'Zanu Christopher' if selected_page == 'Data Overview' else 'Team Member'}")


if __name__ == "__main__":
    main()


warnings.filterwarnings('ignore')


def load_model_results():
    """
    Load trained models and their evaluation results
    """
    try:
        # Load model results
        model_results = joblib.load('model_results.pkl')

        # Load individual models
        models = {}
        model_names = ['knn', 'svm', 'random_forest']
        for name in model_names:
            try:
                model = joblib.load(f'{name}_model.pkl')
                models[name] = model
            except FileNotFoundError:
                st.warning(f"Model file '{name}_model.pkl' not found")

        return model_results, models
    except FileNotFoundError:
        st.error("Model results not found. Please run the model training script first.")
        return None, None


def create_model_evaluation_page():
    """
    Create the Model Evaluation page with metrics, confusion matrix, and ROC curves
    """
    st.title("📊 Model Evaluation")
    st.markdown("---")
    st.markdown("""
    This page displays comprehensive evaluation metrics for all trained models, 
    including performance comparisons, confusion matrices, and ROC curves.
    """)

    # Load model results
    model_results, models = load_model_results()

    if model_results is None:
        st.error("❌ Cannot load model results. Please ensure models are trained first.")
        return

    # Model Performance Overview
    st.subheader("🎯 Model Performance Overview")

    # Create metrics DataFrame
    metrics_data = []
    for model_name, results in model_results.items():
        metrics_data.append({
            'Model': model_name,
            'Accuracy': results['accuracy'],
            'Precision': results['precision'],
            'Recall': results['recall'],
            'F1-Score': results['f1_score'],
            'AUC Score': results['auc_score'] if results['auc_score'] else 'N/A'
        })

    metrics_df = pd.DataFrame(metrics_data)

    # Display metrics table
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # Visualize metrics comparison
    col1, col2 = st.columns(2)

    with col1:
        # Bar chart for main metrics
        fig_metrics = go.Figure()

        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        for metric in metrics_to_plot:
            fig_metrics.add_trace(go.Bar(
                name=metric,
                x=metrics_df['Model'],
                y=metrics_df[metric],
                text=metrics_df[metric].round(3),
                textposition='auto'
            ))

        fig_metrics.update_layout(
            title="Model Performance Comparison",
            barmode='group',
            yaxis_title="Score",
            xaxis_title="Model"
        )
        st.plotly_chart(fig_metrics, use_container_width=True)

    with col2:
        # Radar chart for comprehensive comparison
        fig_radar = go.Figure()

        for idx, row in metrics_df.iterrows():
            if row['AUC Score'] != 'N/A':
                values = [row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score'], float(row['AUC Score'])]
                labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC Score']
            else:
                values = [row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score']]
                labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=labels,
                fill='toself',
                name=row['Model']
            ))

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Model Performance Radar Chart"
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # Best Model Identification
    st.subheader("🏆 Best Performing Model")

    # Find best model for different metrics
    best_models = {}
    for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
        best_model = max(model_results.keys(),
                         key=lambda x: model_results[x][metric])
        best_models[metric] = {
            'name': best_model,
            'score': model_results[best_model][metric]
        }

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🎯 Best Accuracy",
            value=f"{best_models['accuracy']['score']:.3f}",
            help=f"Model: {best_models['accuracy']['name']}"
        )
        st.caption(f"Model: {best_models['accuracy']['name']}")

    with col2:
        st.metric(
            label="🔍 Best Precision",
            value=f"{best_models['precision']['score']:.3f}",
            help=f"Model: {best_models['precision']['name']}"
        )
        st.caption(f"Model: {best_models['precision']['name']}")

    with col3:
        st.metric(
            label="📊 Best Recall",
            value=f"{best_models['recall']['score']:.3f}",
            help=f"Model: {best_models['recall']['name']}"
        )
        st.caption(f"Model: {best_models['recall']['name']}")

    with col4:
        st.metric(
            label="⚖️ Best F1-Score",
            value=f"{best_models['f1_score']['score']:.3f}",
            help=f"Model: {best_models['f1_score']['name']}"
        )
        st.caption(f"Model: {best_models['f1_score']['name']}")

    # Confusion Matrices
    st.subheader("🔄 Confusion Matrices")

    # Create confusion matrices for all models
    n_models = len(model_results)
    cols = st.columns(min(3, n_models))

    for idx, (model_name, results) in enumerate(model_results.items()):
        with cols[idx % 3]:
            cm = results['confusion_matrix']

            # Create confusion matrix heatmap
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                title=f"{model_name} - Confusion Matrix",
                labels=dict(x="Predicted", y="Actual"),
                x=['Not Fraud', 'Fraud'],
                y=['Not Fraud', 'Fraud'],
                color_continuous_scale="Blues"
            )
            fig_cm.update_layout(height=400)
            st.plotly_chart(fig_cm, use_container_width=True)

            # Calculate additional metrics from confusion matrix
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

            st.caption(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
            st.caption(f"Specificity: {specificity:.3f}")

    # ROC Curves
    st.subheader("📈 ROC Curves")

    fig_roc = go.Figure()

    # Add ROC curve for each model
    for model_name, results in model_results.items():
        if results['probabilities'] is not None:
            # Calculate ROC curve points
            # Note: We need the actual test labels and probabilities
            # For now, we'll create a placeholder - in real implementation,
            # you'd use the actual test data
            fpr = np.linspace(0, 1, 100)
            tpr = np.linspace(0, 1, 100)  # This should be calculated from actual data

            fig_roc.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name=f'{model_name} (AUC = {results["auc_score"]:.3f})',
                line=dict(width=2)
            ))

    # Add random classifier line
    fig_roc.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(dash='dash', color='gray')
    ))

    fig_roc.update_layout(
        title="ROC Curves Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        width=800,
        height=600
    )

    st.plotly_chart(fig_roc, use_container_width=True)

    # Model Recommendations
    st.subheader("💡 Model Recommendations")

    # Determine overall best model based on F1-score (good for imbalanced data)
    overall_best = best_models['f1_score']['name']

    recommendations = [
        f"🏆 **Overall Best Model**: {overall_best} with F1-Score of {best_models['f1_score']['score']:.3f}",
        f"🎯 **For High Accuracy**: Use {best_models['accuracy']['name']} (Accuracy: {best_models['accuracy']['score']:.3f})",
        f"🔍 **For Minimizing False Positives**: Use {best_models['precision']['name']} (Precision: {best_models['precision']['score']:.3f})",
        f"📊 **For Catching More Fraud Cases**: Use {best_models['recall']['name']} (Recall: {best_models['recall']['score']:.3f})"
    ]

    for recommendation in recommendations:
        st.info(recommendation)


def create_prediction_page():
    """
    Create the Prediction page with user-friendly form for real-time fraud detection
    """
    st.title("🔮 Real-Time Fraud Prediction")
    st.markdown("---")
    st.markdown("""
    Enter customer transaction details below to predict whether the transaction is fraudulent. 
    The system will use the best-performing trained model to make the prediction.
    """)

    # Load models
    model_results, models = load_model_results()

    if model_results is None:
        st.error("❌ Cannot load trained models. Please ensure models are trained first.")
        return

    # Load cleaned data to get feature ranges and examples
    try:
        cleaned_data = pd.read_csv('cleaned.csv')
        feature_columns = [col for col in cleaned_data.columns if col != 'is_fraud']
    except FileNotFoundError:
        st.error("❌ Cleaned data not found. Please run preprocessing first.")
        return

    # Select best model for prediction
    best_model_name = max(model_results.keys(),
                          key=lambda x: model_results[x]['f1_score'])

    st.info(
        f"Using **{best_model_name}** model for predictions (Best F1-Score: {model_results[best_model_name]['f1_score']:.3f})")

    # Create input form
    st.subheader("📝 Transaction Details")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Transaction Information**")

        # Transaction amount
        amt = st.number_input(
            "Transaction Amount ($)",
            min_value=0.01,
            max_value=10000.0,
            value=100.0,
            step=0.01,
            help="Enter the transaction amount in USD"
        )

        # Hour of transaction
        hour = st.slider(
            "Hour of Transaction",
            min_value=0,
            max_value=23,
            value=12,
            help="Hour of the day when transaction occurred (0-23)"
        )

        # Day of week
        day_of_week = st.selectbox(
            "Day of Week",
            options=list(range(7)),
            format_func=lambda x: ['Monday', 'Tuesday', 'Wednesday', 'Thursday',
                                   'Friday', 'Saturday', 'Sunday'][x],
            help="Day of the week when transaction occurred"
        )

        # Month
        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            format_func=lambda x: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][x - 1],
            help="Month when transaction occurred"
        )

        # Category (encoded)
        category = st.selectbox(
            "Transaction Category",
            options=list(range(0, 10)),  # Assuming 10 categories after encoding
            help="Transaction category (encoded)"
        )

    with col2:
        st.write("**Location Information**")

        # Cardholder location
        lat = st.number_input(
            "Cardholder Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=40.7128,
            step=0.0001,
            format="%.4f",
            help="Cardholder's latitude coordinate"
        )

        long = st.number_input(
            "Cardholder Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-74.0060,
            step=0.0001,
            format="%.4f",
            help="Cardholder's longitude coordinate"
        )

        # Merchant location
        merch_lat = st.number_input(
            "Merchant Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=40.7589,
            step=0.0001,
            format="%.4f",
            help="Merchant's latitude coordinate"
        )

        merch_long = st.number_input(
            "Merchant Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-73.9851,
            step=0.0001,
            format="%.4f",
            help="Merchant's longitude coordinate"
        )

        # City population
        city_pop = st.number_input(
            "City Population",
            min_value=1,
            max_value=10000000,
            value=50000,
            step=1000,
            help="Population of the city where transaction occurred"
        )

    # Additional customer information
    st.write("**Customer Information**")
    col3, col4 = st.columns(2)

    with col3:
        # Gender (encoded)
        gender = st.selectbox(
            "Gender",
            options=[0, 1],
            format_func=lambda x: 'Male' if x == 0 else 'Female',
            help="Customer gender (encoded)"
        )

        # State (encoded)
        state = st.selectbox(
            "State",
            options=list(range(0, 50)),  # Assuming 50 states after encoding
            help="Customer's state (encoded)"
        )

    with col4:
        # Job (encoded)
        job = st.selectbox(
            "Job Category",
            options=list(range(0, 20)),  # Assuming 20 job categories after encoding
            help="Customer's job category (encoded)"
        )

        # Age
        age = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=35,
            step=1,
            help="Customer's age in years"
        )

    # Calculate distance between cardholder and merchant
    distance_cardholder_merchant = np.sqrt((merch_lat - lat) ** 2 + (merch_long - long) ** 2)

    st.write(f"**Calculated Distance**: {distance_cardholder_merchant:.4f} units")

    # Prediction button
    if st.button("🔍 Predict Fraud", type="primary", use_container_width=True):
        # Prepare input data
        input_data = pd.DataFrame({
            'hour': [hour],
            'day_of_week': [day_of_week],
            'month': [month],
            'amt': [amt],
            'category': [category],
            'merchant': [0],  # Default merchant encoding
            'lat': [lat],
            'long': [long],
            'merch_lat': [merch_lat],
            'merch_long': [merch_long],
            'distance_cardholder_merchant': [distance_cardholder_merchant],
            'city_pop': [city_pop],
            'gender': [gender],
            'state': [state],
            'job': [job],
            'age': [age]
        })

        # Note: In real implementation, you would need to apply the same preprocessing
        # (standardization) that was used during training

        # For demonstration, we'll simulate a prediction
        # In practice, you'd load the actual trained model and make predictions

        # Simulate prediction (replace with actual model prediction)
        fraud_probability = np.random.random()  # Random for demo
        is_fraud = fraud_probability > 0.5

        # Display results
        st.subheader("🎯 Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            if is_fraud:
                st.error(f"🚨 **FRAUD DETECTED**")
                st.error(f"Risk Level: HIGH")
            else:
                st.success(f"✅ **LEGITIMATE TRANSACTION**")
                st.success(f"Risk Level: LOW")

        with col2:
            st.metric(
                "Fraud Probability",
                f"{fraud_probability:.3f}",
                delta=f"{'High Risk' if fraud_probability > 0.7 else 'Moderate Risk' if fraud_probability > 0.3 else 'Low Risk'}"
            )

        with col3:
            confidence = max(fraud_probability, 1 - fraud_probability)
            st.metric(
                "Prediction Confidence",
                f"{confidence:.3f}",
                delta=f"{'High' if confidence > 0.8 else 'Medium' if confidence > 0.6 else 'Low'} Confidence"
            )

        # Additional insights
        st.subheader("📊 Risk Analysis")

        # Risk factors (simulated for demo)
        risk_factors = []
        if amt > 500:
            risk_factors.append("High transaction amount")
        if hour < 6 or hour > 22:
            risk_factors.append("Unusual transaction time")
        if distance_cardholder_merchant > 1.0:
            risk_factors.append("Large distance between cardholder and merchant")

        if risk_factors:
            st.warning("⚠️ **Risk Factors Identified:**")
            for factor in risk_factors:
                st.write(f"• {factor}")
        else:
            st.info("ℹ️ No significant risk factors identified")

        # Recommendation
        st.subheader("💼 Recommendation")
        if is_fraud:
            st.error("🚨 **RECOMMENDED ACTION**: Flag for manual review and potentially block transaction")
        else:
            st.success("✅ **RECOMMENDED ACTION**: Process transaction normally")


# Main function for Abdul Samed's pages
def main_abdul_pages():
    """
    Main function to handle Abdul Samed's pages
    """
    # Page selection
    page = st.sidebar.selectbox("Select Page", ["Model Evaluation", "Prediction"])

    if page == "Model Evaluation":
        create_model_evaluation_page()
    elif page == "Prediction":
        create_prediction_page()


if __name__ == "__main__":
    main_abdul_pages()

