import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class FraudDetectionModel:
    def _init_(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def load_kaggle_dataset(self, csv_file_path, target_column='Class'):
        """Load and prepare Kaggle fraud detection dataset"""
        try:
            # Load the CSV file
            print(f" Loading dataset from: {csv_file_path}")
            df = pd.read_csv(csv_file_path)
            
            print(f" Dataset loaded successfully!")
            print(f"   - Total samples: {len(df)}")
            print(f"   - Features: {len(df.columns)-1}")
            print(f"   - Columns: {list(df.columns)}")
            
            # Check for missing values
            missing_values = df.isnull().sum().sum()
            if missing_values > 0:
                print(f"  Found {missing_values} missing values - will handle them")
                df = df.fillna(df.median())  # Fill with median for numeric columns
            
            # Check target distribution
            if target_column in df.columns:
                fraud_count = df[target_column].value_counts()
                print(f"   - Class distribution:")
                for class_name, count in fraud_count.items():
                    percentage = (count / len(df)) * 100
                    label = "Fraudulent" if class_name == 1 else "Legitimate"
                    print(f"     {label}: {count} ({percentage:.1f}%)")
            else:
                print(f" Target column '{target_column}' not found!")
                print(f"Available columns: {list(df.columns)}")
                return None
                
            return df
            
        except FileNotFoundError:
            print(f" File not found: {csv_file_path}")
            print("Make sure the file path is correct!")
            return None
        except Exception as e:
            print(f" Error loading dataset: {e}")
            return None

    def generate_sample_data(self, n_samples=10000):
        """Generate realistic transaction data for training (fallback method)"""
        print("🔧 Using generated sample data (for demo purposes)")
        np.random.seed(42)
        
        # Generate legitimate transactions (90% of data)
        n_legitimate = int(n_samples * 0.9)
        
        # Legitimate transactions characteristics
        legitimate_data = {
            'amount': np.random.lognormal(mean=3, sigma=1.5, size=n_legitimate),
            'hour': np.random.choice(range(6, 23), size=n_legitimate, p=[0.05, 0.08, 0.1, 0.12, 0.12, 0.1, 0.08, 0.06, 0.05, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.03]),
            'day_of_week': np.random.choice(range(7), size=n_legitimate),
            'merchant_category': np.random.choice(range(1, 15), size=n_legitimate),
            'days_since_last_transaction': np.random.exponential(scale=2, size=n_legitimate),
            'avg_amount_last_10': np.random.lognormal(mean=3, sigma=1, size=n_legitimate)
        }
        
        # Generate fraudulent transactions (10% of data)
        n_fraud = n_samples - n_legitimate
        
        # Fraudulent transactions characteristics (unusual patterns)
        fraud_data = {
            'amount': np.concatenate([
                np.random.lognormal(mean=6, sigma=1, size=n_fraud//2),  # Very high amounts
                np.random.uniform(1, 10, size=n_fraud//2)  # Very small amounts
            ]),
            'hour': np.random.choice(range(24), size=n_fraud, p=[0.08, 0.08, 0.08, 0.08, 0.08, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08]),
            'day_of_week': np.random.choice(range(7), size=n_fraud),
            'merchant_category': np.random.choice(range(1, 15), size=n_fraud),
            'days_since_last_transaction': np.random.exponential(scale=0.1, size=n_fraud),  # Very frequent
            'avg_amount_last_10': np.random.lognormal(mean=2, sigma=2, size=n_fraud)
        }
        
        # Combine data
        data = {}
        for key in legitimate_data.keys():
            data[key] = np.concatenate([legitimate_data[key], fraud_data[key]])
        
        # Create labels (0 = legitimate, 1 = fraudulent)
        data['is_fraud'] = np.concatenate([
            np.zeros(n_legitimate), 
            np.ones(n_fraud)
        ])
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Add some engineered features
        df['amount_z_score'] = (df['amount'] - df['avg_amount_last_10']) / (df['avg_amount_last_10'] + 1)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['hour'] <= 6) | (df['hour'] >= 22)).astype(int)
        
        # Shuffle the data
        df = df.sample(frac=1).reset_index(drop=True)
        
        return df
    
    def train_model(self, df, target_column='is_fraud'):
        """Train the fraud detection model with flexible column handling"""
        try:
            # Handle different target column names (common in Kaggle datasets)
            possible_targets = ['Class', 'is_fraud', 'fraud', 'target', 'label', 'isFraud']
            
            if target_column not in df.columns:
                # Try to find the target column automatically
                for possible_target in possible_targets:
                    if possible_target in df.columns:
                        target_column = possible_target
                        print(f"🎯 Found target column: '{target_column}'")
                        break
                else:
                    print("❌ Could not find target column!")
                    print(f"Available columns: {list(df.columns)}")
                    return None
            
            # Separate features and target
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # Handle non-numeric features (convert categorical to numeric)
            numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_columns = X.select_dtypes(exclude=[np.number]).columns.tolist()
            
            if categorical_columns:
                print(f"🔧 Converting categorical columns: {categorical_columns}")
                X = pd.get_dummies(X, columns=categorical_columns, drop_first=True)
            
            print(f"🔍 Training with {X.shape[1]} features on {X.shape[0]} samples")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            print("🧠 Training Random Forest model...")
            self.model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred = self.model.predict(X_test_scaled)
            
            # Store for evaluation
            self.X_test = X_test_scaled
            self.y_test = y_test
            self.y_pred = y_pred
            self.feature_columns = X.columns.tolist()
            self.is_trained = True
            
            accuracy = accuracy_score(y_test, y_pred)
            print(f"✅ Model trained successfully! Accuracy: {accuracy:.3f}")
            
            return accuracy
            
        except Exception as e:
            print(f"❌ Error during training: {e}")
            return None
    
    def predict_transaction(self, transaction_data):
        """Predict if a single transaction is fraudulent"""
        if not self.is_trained:
            return "Model not trained yet!"
        
        # Convert to DataFrame if it's a dictionary
        if isinstance(transaction_data, dict):
            transaction_df = pd.DataFrame([transaction_data])
        else:
            transaction_df = transaction_data
        
        # Add engineered features
        transaction_df['amount_z_score'] = (transaction_df['amount'] - transaction_df['avg_amount_last_10']) / (transaction_df['avg_amount_last_10'] + 1)
        transaction_df['is_weekend'] = (transaction_df['day_of_week'] >= 5).astype(int)
        transaction_df['is_night'] = ((transaction_df['hour'] <= 6) | (transaction_df['hour'] >= 22)).astype(int)
        
        # Select features and scale
        X = transaction_df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0]
        
        result = "SUSPICIOUS" if prediction == 1 else "LEGITIMATE"
        confidence = probability[1] if prediction == 1 else probability[0]
        
        return result, confidence
    
    def plot_model_performance(self):
        """Visualize model performance"""
        if not self.is_trained:
            print("Model not trained yet!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.y_pred)
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[0,0], cmap='Blues')
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_xlabel('Predicted')
        axes[0,0].set_ylabel('Actual')
        
        # Feature Importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        axes[0,1].barh(feature_importance['feature'], feature_importance['importance'])
        axes[0,1].set_title('Feature Importance')
        
        # Prediction Distribution
        probabilities = self.model.predict_proba(self.X_test)[:, 1]
        axes[1,0].hist(probabilities[self.y_test == 0], alpha=0.7, label='Legitimate', bins=50)
        axes[1,0].hist(probabilities[self.y_test == 1], alpha=0.7, label='Fraudulent', bins=50)
        axes[1,0].set_xlabel('Fraud Probability')
        axes[1,0].set_ylabel('Count')
        axes[1,0].set_title('Prediction Distribution')
        axes[1,0].legend()
        
        # Accuracy Score
        accuracy = accuracy_score(self.y_test, self.y_pred)
        axes[1,1].text(0.5, 0.6, f'Accuracy: {accuracy:.3f}', 
                      fontsize=20, ha='center', va='center')
        axes[1,1].text(0.5, 0.4, f'Total Samples: {len(self.y_test)}', 
                      fontsize=14, ha='center', va='center')
        axes[1,1].text(0.5, 0.3, f'Fraud Cases: {sum(self.y_test)}', 
                      fontsize=14, ha='center', va='center')
        axes[1,1].set_xlim(0, 1)
        axes[1,1].set_ylim(0, 1)
        axes[1,1].set_title('Model Statistics')
        axes[1,1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed classification report
        print("\nDetailed Classification Report:")
        print(classification_report(self.y_test, self.y_pred, 
                                  target_names=['Legitimate', 'Fraudulent']))

# Main execution with Kaggle dataset support
if __name__ == "__main__":
    print("🤖 Fraud Detection AI Model - Kaggle Dataset Ready")
    print("=" * 60)
    
    # Initialize model
    fraud_detector = FraudDetectionModel()
    
    # Method 1: Load your Kaggle CSV file
    print("📁 OPTION 1: Load Kaggle CSV Dataset")
    print("=" * 40)
    
    # CHANGE THIS PATH TO YOUR KAGGLE CSV FILE
    kaggle_csv_path = "your_fraud_dataset.csv"  # ← PUT YOUR CSV FILE PATH HERE
    
    # Try to load Kaggle dataset first
    df = fraud_detector.load_kaggle_dataset(kaggle_csv_path, target_column='Class')
    
    # If Kaggle dataset not found, use generated sample data
    if df is None:
        print("\n📊 OPTION 2: Using Generated Sample Data (Demo)")
        print("=" * 50)
        df = fraud_detector.generate_sample_data(10000)
        print(f"✅ Generated {len(df)} transactions")
        print(f"   - Legitimate: {len(df[df['is_fraud'] == 0])}")
        print(f"   - Fraudulent: {len(df[df['is_fraud'] == 1])}")
    
    # Train the model (works with both Kaggle data and generated data)
    print("\n🧠 Training the AI model...")
    accuracy = fraud_detector.train_model(df)
    
    if accuracy is not None:
        # Show model performance
        print("\n📈 Model Performance Analysis:")
        fraud_detector.plot_model_performance()
        
        print("\n🎉 Fraud Detection Model Ready!")
        print("You can now use fraud_detector.predict_transaction() to check new transactions.")
    else:
        print("❌ Model training failed. Please check your data.")
    
    # EXAMPLE: How to use with different Kaggle datasets
    print("\n" + "="*60)
    print("📚 HOW TO USE WITH YOUR KAGGLE DATASETS")
    print("="*60)
    print("""
    STEP 1: Download your fraud detection dataset from Kaggle
    
    STEP 2: Update the file path in the code:
    kaggle_csv_path = "path/to/your/dataset.csv"
    
    STEP 3: Common Kaggle fraud datasets and their target columns:
    
    📋 Popular Kaggle Fraud Datasets:
    ┌─────────────────────────────────────┬────────────────┐
    │ Dataset Name                        │ Target Column  │
    ├─────────────────────────────────────┼────────────────┤
    │ Credit Card Fraud Detection         │ 'Class'        │
    │ IEEE-CIS Fraud Detection            │ 'isFraud'      │
    │ Synthetic Financial Dataset         │ 'is_fraud'     │
    │ Bank Account Fraud Dataset          │ 'fraud'        │
    │ ULB Machine Learning Group          │ 'Class'        │
    └─────────────────────────────────────┴────────────────┘
    
    STEP 4: The model will automatically:
    ✅ Detect the target column
    ✅ Handle missing values
    ✅ Convert categorical features to numbers
    ✅ Scale all features properly
    ✅ Show you the results
    
    EXAMPLE USAGE:
    python
    # Initialize
    fraud_detector = FraudDetectionModel()
    
    # Load your CSV
    df = fraud_detector.load_kaggle_dataset("your_dataset.csv")
    
    # Train
    fraud_detector.train_model(df)
    
    # Use it!
    result, confidence = fraud_detector.predict_transaction(new_data)
    
    """)