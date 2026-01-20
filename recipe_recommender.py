import pandas as pd
import numpy as np
import ast
import json
import re
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. DATA LOADER SPECIFIC TO YOUR DATASET
# ============================================

def load_and_inspect_dataset(file_path='recipes/recipes.csv'):
    """
    Load and inspect your specific dataset
    """
    print("Loading your recipes dataset...")
    
    try:
        # Try to load the data
        df = pd.read_csv(file_path)
        print(f"[OK] Dataset loaded successfully!")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.columns.tolist()}")
        
        # Show data types and sample
        print("\n[INFO] Data types:")
        print(df.dtypes.head(15))
        
        print("\n[INFO] Sample data (first row):")
        for col in df.columns[:8]:  # Show first 8 columns
            sample_val = df.iloc[0][col]
            if isinstance(sample_val, str) and len(sample_val) > 100:
                sample_val = sample_val[:100] + "..."
            print(f"  {col}: {sample_val}")
        
        # Check for missing values
        print("\n[WARNING] Missing values per column:")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        missing_info = pd.DataFrame({
            'Missing_Count': missing,
            'Percentage': missing_pct
        })
        print(missing_info[missing_info['Missing_Count'] > 0])
        
        return df
        
    except Exception as e:
        print(f"[ERROR] Error loading dataset: {e}")
        print("\nTrying alternative loading methods...")
        
        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'ISO-8859-1']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"[OK] Success with {encoding} encoding!")
                return df
            except:
                continue
        
        # Try reading as raw text to see format
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_lines = [next(f) for _ in range(5)]
            print("\nFirst 5 lines of raw file:")
            for i, line in enumerate(first_lines):
                print(f"{i}: {line[:200]}")
        except:
            pass
        
        return None

# ============================================
# 2. SAFE DATA PARSER FOR YOUR FORMAT
# ============================================

def safe_parse_column(value, col_name):
    """
    Safely parse columns that might contain lists/dictionaries
    """
    if pd.isna(value):
        if 'list' in col_name.lower() or col_name in ['ingredients', 'directions']:
            return []
        elif 'dict' in col_name.lower() or col_name in ['nutrition', 'timing']:
            return {}
        else:
            return value
    
    # If it's already a list/dict
    if isinstance(value, (list, dict)):
        return value
    
    value_str = str(value).strip()
    
    # Handle empty cases
    if not value_str or value_str in ['[]', '{}', 'nan', 'None']:
        if 'list' in col_name.lower():
            return []
        elif 'dict' in col_name.lower():
            return {}
        return value_str
    
    # Try different parsing methods
    parsing_methods = [
        # Method 1: Direct Python literal eval
        lambda x: ast.literal_eval(x),
        # Method 2: JSON parse (replace single quotes)
        lambda x: json.loads(x.replace("'", '"')),
        # Method 3: JSON parse with double quotes
        lambda x: json.loads(x),
        # Method 4: Handle as comma-separated string
        lambda x: [item.strip() for item in x.split(',') if item.strip()],
        # Method 5: Handle as newline-separated string
        lambda x: [item.strip() for item in x.split('\n') if item.strip()]
    ]
    
    for method in parsing_methods:
        try:
            result = method(value_str)
            # Validate result type
            if (('list' in col_name.lower() or col_name in ['ingredients', 'directions']) 
                and isinstance(result, list)):
                return result
            elif (('dict' in col_name.lower() or col_name in ['nutrition', 'timing']) 
                  and isinstance(result, dict)):
                return result
            elif col_name not in ['ingredients', 'directions', 'nutrition', 'timing']:
                return result
        except:
            continue
    
    # If all parsing fails, return as is
    print(f"[WARNING] Could not parse {col_name}, keeping as string: {value_str[:50]}...")
    return value_str

# ============================================
# 3. CLEAN INGREDIENTS FOR YOUR DATASET
# ============================================

def extract_and_clean_ingredients(ingredient_data):
    """
    Extract and clean ingredients from your dataset format
    Handles both string (comma-separated) and list formats
    """
    if isinstance(ingredient_data, list):
        # Already a list
        ingredients_list = ingredient_data
    elif isinstance(ingredient_data, str):
        # Split by comma (your dataset uses comma-separated strings)
        # Handle cases where commas might be inside parentheses
        ingredients_list = []
        current_ing = ""
        paren_count = 0
        
        for char in ingredient_data:
            if char == '(':
                paren_count += 1
                current_ing += char
            elif char == ')':
                paren_count -= 1
                current_ing += char
            elif char == ',' and paren_count == 0:
                if current_ing.strip():
                    ingredients_list.append(current_ing.strip())
                current_ing = ""
            else:
                current_ing += char
        
        # Add the last ingredient
        if current_ing.strip():
            ingredients_list.append(current_ing.strip())
        
        # If splitting didn't work well, try simple split
        if len(ingredients_list) < 2:
            ingredients_list = re.split(r',(?![^(]*\))', ingredient_data)
    else:
        ingredients_list = []
    
    # Clean each ingredient
    cleaned_ingredients = []
    for ing in ingredients_list:
        if isinstance(ing, str):
            # Convert to lowercase
            ing_lower = ing.lower().strip()
            
            # Remove measurements (e.g., "2 cups", "1 tbsp")
            ing_lower = re.sub(r'\d+\s*(cup|cups|tbsp|tsp|oz|lb|g|kg|ml|l|teaspoon|teaspoons|tablespoon|tablespoons|ounce|ounces|pound|pounds|clove|cloves|grams|gram|kilograms|kilogram|milliliters|milliliter|liters|liter)\b', '', ing_lower)
            # Remove standalone measurement words even without numbers (e.g., "cup butter" -> "butter")
            ing_lower = re.sub(r'\b(cup|cups|tbsp|tsp|teaspoon|teaspoons|tablespoon|tablespoons|ounce|ounces|oz|lb|pound|pounds|ml|l|liter|liters|gram|grams|kg|kilogram|kilograms|clove|cloves)\b', '', ing_lower)
            
            # Remove fractions and numbers at the start
            ing_lower = re.sub(r'^[\d\s½¼¾⅓⅔⅛⅜⅝⅞⁄]+', '', ing_lower)
            
            # Remove special characters but keep spaces
            ing_lower = re.sub(r'[^\w\s]', ' ', ing_lower)
            
            # Remove extra whitespace
            ing_lower = ' '.join(ing_lower.split())
            
            # Remove common stopwords
            stopwords = ['and', 'or', 'the', 'a', 'an', 'of', 'with', 'for', 'to', 'in', 'on', 'at', 'by', 'optional']
            words = [word for word in ing_lower.split() if word not in stopwords and len(word) > 2]
            
            if words:
                cleaned_ingredients.append(' '.join(words))
    
    return cleaned_ingredients

def create_ingredient_text(cleaned_ingredients):
    """
    Create a searchable text string from cleaned ingredients
    """
    return ' '.join(cleaned_ingredients)

# ============================================
# 4. MAIN PREPROCESSING FUNCTION
# ============================================

def preprocess_your_dataset(df):
    """
    Custom preprocessing for your specific dataset
    """
    print("\n" + "="*60)
    print("PREPROCESSING YOUR DATASET")
    print("="*60)
    
    df_clean = df.copy()
    
    # 1. Parse structured columns
    print("1. Parsing structured columns...")
    
    # Check which columns exist in your dataset
    columns_to_parse = []
    for col in ['ingredients', 'directions', 'nutrition', 'timing']:
        if col in df_clean.columns:
            columns_to_parse.append(col)
            print(f"   - Found column: {col}")
    
    # Parse each column
    for col in columns_to_parse:
        df_clean[f'{col}_parsed'] = df_clean[col].apply(
            lambda x: safe_parse_column(x, col)
        )
        # Sample check
        sample_val = df_clean.iloc[0][f'{col}_parsed']
        if isinstance(sample_val, (list, dict)):
            print(f"   [OK] {col}: parsed as {type(sample_val).__name__} with {len(sample_val)} items")
        else:
            print(f"   [WARNING] {col}: kept as {type(sample_val).__name__}")
    
    # 2. Clean and extract ingredients
    print("\n2. Cleaning ingredients...")
    if 'ingredients' in df_clean.columns:
        # Your dataset has ingredients as comma-separated strings
        df_clean['ingredients_cleaned'] = df_clean['ingredients'].apply(
            extract_and_clean_ingredients
        )
        df_clean['ingredients_text'] = df_clean['ingredients_cleaned'].apply(
            create_ingredient_text
        )
        avg_ing_count = df_clean['ingredients_cleaned'].apply(len).mean()
        print(f"   [OK] Ingredients cleaned. Average {avg_ing_count:.1f} ingredients per recipe")
        print(f"   Sample: {df_clean.iloc[0]['ingredients_text'][:100]}...")
    
    # 3. Handle time columns - convert to minutes
    print("\n3. Processing time columns...")
    time_columns = ['prep_time', 'cook_time', 'total_time']
    
    def parse_time_to_minutes(time_str):
        """Convert time strings like '30 mins', '1 hrs' to minutes"""
        if pd.isna(time_str) or time_str == '':
            return None
        
        time_str = str(time_str).lower().strip()
        total_minutes = 0
        
        # Extract hours
        hour_match = re.search(r'(\d+)\s*hrs?', time_str)
        if hour_match:
            total_minutes += int(hour_match.group(1)) * 60
        
        # Extract minutes
        min_match = re.search(r'(\d+)\s*mins?', time_str)
        if min_match:
            total_minutes += int(min_match.group(1))
        
        # If no pattern matched but there's a number, assume it's minutes
        if total_minutes == 0:
            numbers = re.findall(r'\d+', time_str)
            if numbers:
                total_minutes = int(numbers[0])
        
        return total_minutes if total_minutes > 0 else None
    
    for col in time_columns:
        if col in df_clean.columns:
            df_clean[f'{col}_minutes'] = df_clean[col].apply(parse_time_to_minutes)
            # Fill missing values with median
            median_time = df_clean[f'{col}_minutes'].median()
            df_clean[f'{col}_minutes'] = df_clean[f'{col}_minutes'].fillna(median_time)
            print(f"   [OK] {col}: converted to minutes (median: {median_time:.0f} min)")
    
    # Calculate total_time if not present
    if 'total_time_minutes' not in df_clean.columns:
        if 'prep_time_minutes' in df_clean.columns and 'cook_time_minutes' in df_clean.columns:
            df_clean['total_time_minutes'] = df_clean['prep_time_minutes'] + df_clean['cook_time_minutes']
            print(f"   [OK] Calculated total_time from prep + cook")
    
    # Use total_time_minutes as total_time for compatibility
    if 'total_time_minutes' in df_clean.columns:
        df_clean['total_time'] = df_clean['total_time_minutes']
    
    # 4. Handle ratings
    if 'rating' in df_clean.columns:
        df_clean['rating'] = pd.to_numeric(df_clean['rating'], errors='coerce')
        median_rating = df_clean['rating'].median()
        df_clean['rating'] = df_clean['rating'].fillna(median_rating)
        print(f"   [OK] Rating: filled {df_clean['rating'].isnull().sum()} missing values with median {median_rating:.1f}")
    
    # 5. Create recipe ID
    if 'recipe_id' not in df_clean.columns:
        df_clean['recipe_id'] = range(1, len(df_clean) + 1)
    
    # 6. Calculate recipe complexity
    print("\n4. Calculating recipe complexity...")
    def calculate_complexity(row):
        complexity = 0
        
        # Based on ingredient count
        if 'ingredients_cleaned' in row:
            ing_count = len(row['ingredients_cleaned'])
            if ing_count > 15:
                complexity += 2
            elif ing_count > 8:
                complexity += 1
        
        # Based on cooking time
        if 'total_time' in row and not pd.isna(row['total_time']):
            total_time = row['total_time']
            if total_time > 60:
                complexity += 2
            elif total_time > 30:
                complexity += 1
        
        # Based on directions (if available)
        if 'directions_parsed' in row:
            if isinstance(row['directions_parsed'], list):
                dir_count = len(row['directions_parsed'])
            elif isinstance(row['directions_parsed'], str):
                # Count sentences or steps
                dir_count = len(re.split(r'[.!?]\s+', row['directions_parsed']))
            else:
                dir_count = 0
            
            if dir_count > 10:
                complexity += 2
            elif dir_count > 5:
                complexity += 1
        
        return min(complexity, 5)  # Cap at 5
    
    df_clean['complexity'] = df_clean.apply(calculate_complexity, axis=1)
    print(f"   [OK] Complexity scores calculated (range: {df_clean['complexity'].min()}-{df_clean['complexity'].max()})")
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE!")
    print(f"Processed {len(df_clean)} recipes")
    print("="*60)
    
    return df_clean

# ============================================
# 5. RECOMMENDATION SYSTEM FOR YOUR DATA
# ============================================

class SimpleRecipeRecommender:
    def __init__(self, df_processed=None):
        """
        Simple recommender for your dataset
        Can be initialized with data or loaded from saved model
        """
        self.df = df_processed
        self.vectorizer = None
        self.ingredient_vectors = None
        
        if df_processed is not None:
            # Check if we have ingredient text
            if 'ingredients_text' not in self.df.columns:
                print("[WARNING] Warning: No ingredient text found. Creating from available data...")
                self._create_ingredient_text()
            
            # Build the vectorizer
            self._build_vectorizer()
    
    def _create_ingredient_text(self):
        """Create ingredient text from available columns"""
        if 'ingredients_cleaned' in self.df.columns:
            self.df['ingredients_text'] = self.df['ingredients_cleaned'].apply(
                lambda x: ' '.join(x) if isinstance(x, list) else str(x)
            )
        elif 'ingredients' in self.df.columns:
            self.df['ingredients_text'] = self.df['ingredients'].apply(
                lambda x: str(x)[:500]  # Limit length
            )
        else:
            # Use recipe name as fallback
            self.df['ingredients_text'] = self.df['recipe_name']
    
    def _build_vectorizer(self):
        """Build TF-IDF vectorizer for ingredient matching"""
        print("Building ingredient vectorizer...")
        
        # Get all ingredient texts
        texts = self.df['ingredients_text'].fillna('').tolist()
        
        # Create vectorizer with recipe-specific parameters
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),  # Single words and pairs
            min_df=2,  # Ignore words that appear in less than 2 recipes
            max_df=0.8,  # Ignore words that appear in more than 80% of recipes
            max_features=5000  # Limit vocabulary size
        )
        
        # Fit and transform
        self.ingredient_vectors = self.vectorizer.fit_transform(texts)
        print(f"[OK] Vectorizer built. Vocabulary size: {len(self.vectorizer.vocabulary_)}")
    
    def preprocess_user_input(self, user_input):
        """
        Preprocess user's ingredient input
        """
        if isinstance(user_input, str):
            # Split by commas, semicolons, or newlines
            ingredients = re.split(r'[,;\n]', user_input)
        elif isinstance(user_input, list):
            ingredients = user_input
        else:
            return ""
        
        # Clean each ingredient
        cleaned = []
        for ing in ingredients:
            if isinstance(ing, str):
                ing_clean = ing.lower().strip()
                # Remove measurements and special chars
                ing_clean = re.sub(r'\d+\s*(cup|tbsp|tsp|oz|lb|g|kg|ml|l)s?\b', '', ing_clean)
                ing_clean = re.sub(r'[^\w\s]', ' ', ing_clean)
                ing_clean = ' '.join(ing_clean.split())
                if ing_clean and len(ing_clean) > 2:
                    cleaned.append(ing_clean)
        
        return ' '.join(cleaned)
    
    def find_recipes(self, user_ingredients, top_n=10, filters=None):
        """
        Find recipes matching user ingredients
        """
        print(f"\n[SEARCH] Searching for: {user_ingredients}")
        
        # Preprocess user input
        user_text = self.preprocess_user_input(user_ingredients)
        print(f"   Processed to: {user_text}")
        
        if not user_text:
            print("[WARNING] No valid ingredients found. Please try again.")
            return pd.DataFrame()
        
        # Transform user input
        user_vector = self.vectorizer.transform([user_text])
        
        # Calculate similarities
        similarities = cosine_similarity(user_vector, self.ingredient_vectors).flatten()
        
        # Create results dataframe
        results = self.df.copy()
        results['match_score'] = similarities
        
        # Apply filters if provided
        if filters:
            if 'max_time' in filters:
                if 'total_time' in results.columns:
                    results = results[results['total_time'] <= filters['max_time']]
            
            if 'max_complexity' in filters:
                if 'complexity' in results.columns:
                    results = results[results['complexity'] <= filters['max_complexity']]
            
            if 'min_rating' in filters:
                if 'rating' in results.columns:
                    results = results[results['rating'] >= filters['min_rating']]
        
        # Sort by match score
        results = results.sort_values('match_score', ascending=False).head(top_n)
        
        # Calculate additional metrics
        if len(results) > 0:
            # Calculate ingredient overlap percentage
            user_words = set(user_text.split())
            
            def calculate_overlap(row):
                if 'ingredients_text' in row:
                    recipe_words = set(row['ingredients_text'].split())
                    if user_words and recipe_words:
                        overlap = len(user_words.intersection(recipe_words))
                        total_unique = len(user_words.union(recipe_words))
                        return overlap / total_unique if total_unique > 0 else 0
                return 0
            
            results['ingredient_overlap'] = results.apply(calculate_overlap, axis=1)
            
            # Calculate final score (weighted combination)
            results['final_score'] = (
                results['match_score'] * 0.7 +
                results['ingredient_overlap'] * 0.2 +
                (results['rating'] / 5.0 * 0.1 if 'rating' in results.columns else 0)
            )
        
        return results
    
    def recommend_simple(self, user_ingredients, max_additional=5):
        """
        Find recipes requiring few additional ingredients
        """
        user_text = self.preprocess_user_input(user_ingredients)
        user_words = set(user_text.split())
        
        if not user_words:
            print("[WARNING] Could not process ingredients.")
            return pd.DataFrame()
        
        print(f"\n[INFO] Finding recipes needing <={max_additional} extra ingredients...")
        
        # Calculate additional ingredients needed
        def count_additional(row):
            if 'ingredients_text' in row:
                recipe_words = set(row['ingredients_text'].split())
                additional = recipe_words - user_words
                return len([w for w in additional if len(w) > 3])  # Count only substantial words
            
            return 999  # High number if we can't calculate
        
        results = self.df.copy()
        results['additional_needed'] = results.apply(count_additional, axis=1)
        
        # Filter and sort
        simple_recipes = results[results['additional_needed'] <= max_additional].copy()
        simple_recipes = simple_recipes.sort_values(['additional_needed', 'rating'], 
                                                   ascending=[True, False])
        
        return simple_recipes.head(10)
    
    def save_model(self, filepath='trained_recipe_model.pkl'):
        """
        Save the trained model to disk
        """
        print(f"\n[SAVE] Saving model to {filepath}...")
        model_data = {
            'vectorizer': self.vectorizer,
            'ingredient_vectors': self.ingredient_vectors,
            'df': self.df
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"[OK] Model saved successfully!")
        print(f"  - Vectorizer: {type(self.vectorizer).__name__}")
        print(f"  - Recipes: {len(self.df)}")
        print(f"  - Vocabulary size: {len(self.vectorizer.vocabulary_)}")
    
    @classmethod
    def load_model(cls, filepath='trained_recipe_model.pkl'):
        """
        Load a trained model from disk
        """
        print(f"\n[LOAD] Loading model from {filepath}...")
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        # Create new instance
        recommender = cls()
        recommender.vectorizer = model_data['vectorizer']
        recommender.ingredient_vectors = model_data['ingredient_vectors']
        recommender.df = model_data['df']
        
        print(f"[OK] Model loaded successfully!")
        print(f"  - Recipes: {len(recommender.df)}")
        print(f"  - Vocabulary size: {len(recommender.vectorizer.vocabulary_)}")
        
        return recommender

# ============================================
# 6. TRAINING FUNCTION
# ============================================

def train_model(data_path='recipes/recipes.csv', save_path='trained_recipe_model.pkl', save_processed_data=True):
    """
    Train the recipe recommendation model on your dataset
    
    Args:
        data_path: Path to your recipes.csv file
        save_path: Path where to save the trained model
        save_processed_data: Whether to save the processed dataset as CSV
    """
    print("="*70)
    print("TRAINING RECIPE RECOMMENDATION MODEL")
    print("="*70)
    
    # Step 1: Load your data
    df = load_and_inspect_dataset(data_path)
    
    if df is None:
        print("\n[ERROR] Could not load dataset. Please check the file path.")
        return None
    
    # Step 2: Preprocess
    df_processed = preprocess_your_dataset(df)
    
    # Step 3: Initialize and train recommender
    print("\n" + "="*70)
    print("TRAINING RECOMMENDER SYSTEM")
    print("="*70)
    recommender = SimpleRecipeRecommender(df_processed)
    
    # Step 4: Save the model
    recommender.save_model(save_path)
    
    # Step 5: Optionally save processed data
    if save_processed_data:
        processed_data_path = 'processed_recipes.csv'
        df_processed.to_csv(processed_data_path, index=False)
        print(f"\n[OK] Processed data saved as '{processed_data_path}'")
    
    print("\n" + "="*70)
    print("[SUCCESS] TRAINING COMPLETE!")
    print("="*70)
    print(f"\nModel saved to: {save_path}")
    print(f"Total recipes trained: {len(df_processed)}")
    print(f"\nTo use the model:")
    print(f"  from recipe_recommender import SimpleRecipeRecommender")
    print(f"  recommender = SimpleRecipeRecommender.load_model('{save_path}')")
    print(f"  results = recommender.find_recipes('chicken, rice, vegetables')")
    
    return recommender

# ============================================
# 7. TEST WITH YOUR DATASET
# ============================================

def run_full_pipeline():
    """
    Run the complete pipeline on your dataset
    """
    print("="*70)
    print("RECIPE RECOMMENDATION SYSTEM - CUSTOMIZED FOR YOUR DATASET")
    print("="*70)
    
    # Step 1: Load your data
    df = load_and_inspect_dataset('recipes/recipes.csv')
    
    if df is None:
        print("\n[ERROR] Could not load dataset. Please check:")
        print("   1. The file 'recipes/recipes.csv' exists")
        print("   2. You have permission to read the file")
        print("   3. The file is not corrupted")
        return None, None
    
    # Step 2: Preprocess
    df_processed = preprocess_your_dataset(df)
    
    # Step 3: Initialize recommender
    print("\n" + "="*70)
    print("INITIALIZING RECOMMENDER SYSTEM")
    print("="*70)
    recommender = SimpleRecipeRecommender(df_processed)
    
    # Step 4: Test with examples
    print("\n" + "="*70)
    print("TESTING THE SYSTEM")
    print("="*70)
    
    test_cases = [
        ("chicken, rice, vegetables", {}),
        ("pasta, tomato, cheese", {"max_time": 30}),
        ("eggs, milk, flour", {"max_complexity": 2}),
        ("beef, potatoes, carrots", {"min_rating": 4.0})
    ]
    
    for ingredients, filters in test_cases:
        print(f"\n[TEST] Test: '{ingredients}'")
        if filters:
            print(f"   Filters: {filters}")
        
        results = recommender.find_recipes(ingredients, top_n=3, filters=filters)
        
        if len(results) > 0:
            print("   Top matches:")
            for idx, row in results.iterrows():
                recipe_name = row.get('recipe_name', 'Unnamed Recipe')
                print(f"   • {recipe_name}")
                print(f"     Score: {row.get('final_score', 0):.3f}", end="")
                if 'total_time' in row and not pd.isna(row['total_time']):
                    print(f" | Time: {row['total_time']:.0f} min", end="")
                if 'rating' in row and not pd.isna(row['rating']):
                    print(f" | Rating: {row['rating']:.1f}/5", end="")
                if 'ingredient_overlap' in row:
                    print(f" | Overlap: {row['ingredient_overlap']:.1%}", end="")
                print()
        else:
            print("   No matches found.")
        
        print("   " + "-"*50)
    
    # Step 5: Test minimal ingredient recipes
    print("\n" + "="*70)
    print("FINDING RECIPES WITH MINIMAL EXTRA INGREDIENTS")
    print("="*70)
    
    test_ingredients = "chicken, rice, onion"
    simple_recipes = recommender.recommend_simple(test_ingredients, max_additional=3)
    
    if len(simple_recipes) > 0:
        print(f"\nTop recipes needing ≤3 extra ingredients for '{test_ingredients}':")
        for idx, row in simple_recipes.iterrows():
            print(f"   • {row.get('recipe_name', 'Unnamed Recipe')}")
            print(f"     Extra needed: {row['additional_needed']}", end="")
            if 'total_time' in row and not pd.isna(row['total_time']):
                print(f" | Time: {row['total_time']:.0f} min", end="")
            if 'rating' in row and not pd.isna(row['rating']):
                print(f" | Rating: {row['rating']:.1f}/5", end="")
            print()
    else:
        print("No simple recipes found.")
    
    return recommender, df_processed

# ============================================
# 8. INTERACTIVE MODE
# ============================================

def interactive_mode(recommender):
    """
    Interactive command-line interface
    """
    print("\n" + "="*70)
    print("=== INTERACTIVE RECIPE FINDER ===")
    print("="*70)
    print("Enter ingredients you have (comma-separated)")
    print("Examples: 'chicken, rice, onion' or 'pasta, tomato, cheese'")
    print("Type 'quit' to exit")
    print("="*70)
    
    while True:
        user_input = input("\n[INPUT] Your ingredients: ").strip()
        
        if user_input.lower() == 'quit':
            print("Happy cooking!")
            break
        
        if not user_input:
            print("Please enter some ingredients.")
            continue
        
        # Ask about filters
        print("\nOptional filters (press Enter to skip):")
        
        filters = {}
        
        max_time = input("Maximum cooking time (minutes): ").strip()
        if max_time:
            try:
                filters['max_time'] = int(max_time)
            except:
                print("Invalid time. Skipping this filter.")
        
        max_complexity = input("Maximum complexity (0-5, lower is simpler): ").strip()
        if max_complexity:
            try:
                filters['max_complexity'] = int(max_complexity)
            except:
                print("Invalid complexity. Skipping this filter.")
        
        min_rating = input("Minimum rating (0-5): ").strip()
        if min_rating:
            try:
                filters['min_rating'] = float(min_rating)
            except:
                print("Invalid rating. Skipping this filter.")
        
        # Get recommendations
        print(f"\n[SEARCH] Searching for recipes with: {user_input}")
        
        results = recommender.find_recipes(
            user_input, 
            top_n=8, 
            filters=filters if filters else None
        )
        
        if len(results) == 0:
            print("\n[ERROR] No recipes found matching your criteria.")
            print("Try using fewer filters or different ingredients.")
            continue
        
        print(f"\n[SUCCESS] Found {len(results)} matching recipes:")
        print("="*70)
        
        for i, (idx, row) in enumerate(results.iterrows(), 1):
            print(f"\n{i}. {row.get('recipe_name', 'Unnamed Recipe')}")
            print(f"   [SCORE] Match score: {row.get('final_score', 0):.3f}")
            
            if 'total_time' in row and not pd.isna(row['total_time']):
                print(f"   [TIME] Time: {row['total_time']:.0f} min")
            
            if 'servings' in row and not pd.isna(row['servings']):
                print(f"   [SERVINGS] Servings: {row['servings']}")
            
            if 'rating' in row and not pd.isna(row['rating']):
                print(f"   [RATING] Rating: {row['rating']:.1f}/5")
            
            if 'complexity' in row and not pd.isna(row['complexity']):
                print(f"   [COMPLEXITY] Complexity: {row['complexity']}/5")
            
            if 'ingredient_overlap' in row and not pd.isna(row['ingredient_overlap']):
                print(f"   [MATCH] Ingredient match: {row['ingredient_overlap']:.1%}")
            
            # Show sample ingredients
            if 'ingredients_cleaned' in row and isinstance(row['ingredients_cleaned'], list):
                sample_ing = ', '.join(row['ingredients_cleaned'][:4])
                if len(row['ingredients_cleaned']) > 4:
                    sample_ing += f"... (+{len(row['ingredients_cleaned']) - 4} more)"
                print(f"   [INGREDIENTS] Ingredients: {sample_ing}")
        
        # Ask if user wants simple recipes
        print("\n" + "="*70)
        find_simple = input("\nFind recipes needing few extra ingredients? (yes/no): ").strip().lower()
        
        if find_simple in ['yes', 'y']:
            max_extra = input("Maximum extra ingredients (default 3): ").strip()
            max_extra = int(max_extra) if max_extra.isdigit() else 3
            
            simple_results = recommender.recommend_simple(user_input, max_additional=max_extra)
            
            if len(simple_results) > 0:
                print(f"\n[INFO] Recipes needing <={max_extra} extra ingredients:")
                for idx, row in simple_results.iterrows():
                    print(f"   • {row.get('recipe_name', 'Unnamed Recipe')}")
                    print(f"     Extra needed: {row['additional_needed']}", end="")
                    if 'total_time' in row and not pd.isna(row['total_time']):
                        print(f" | Time: {row['total_time']:.0f} min", end="")
                    if 'rating' in row and not pd.isna(row['rating']):
                        print(f" | Rating: {row['rating']:.1f}/5", end="")
                    print()
            else:
                print("No simple recipes found.")
        
        print("\n" + "="*70)

# ============================================
# 9. MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    import sys
    
    print("="*70)
    print("RECIPE RECOMMENDATION SYSTEM")
    print("="*70)
    
    # Check if user wants to train or load model
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        # Train mode
        train_model()
    elif len(sys.argv) > 1 and sys.argv[1] == 'load':
        # Load existing model
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'trained_recipe_model.pkl'
        try:
            recommender = SimpleRecipeRecommender.load_model(model_path)
            
            # Start interactive mode
            start_interactive = input("\nStart interactive mode? (yes/no): ").strip().lower()
            if start_interactive in ['yes', 'y']:
                interactive_mode(recommender)
        except FileNotFoundError:
            print(f"\n[ERROR] Model file not found: {model_path}")
            print("Please train the model first by running: python recipe_recommender.py train")
    else:
        # Default: Run full pipeline (train and test)
        recommender, processed_data = run_full_pipeline()
        
        if recommender is not None:
            # Ask if user wants to save the model
            save_model = input("\n[SAVE] Save trained model? (yes/no): ").strip().lower()
            if save_model in ['yes', 'y']:
                model_path = input("Model file path (default: trained_recipe_model.pkl): ").strip()
                if not model_path:
                    model_path = 'trained_recipe_model.pkl'
                recommender.save_model(model_path)
            
            # Start interactive mode
            start_interactive = input("\nStart interactive mode? (yes/no): ").strip().lower()
            if start_interactive in ['yes', 'y']:
                interactive_mode(recommender)
            
            # Save results
            save_results = input("\nSave processed data? (yes/no): ").strip().lower()
            if save_results in ['yes', 'y']:
                processed_data.to_csv('processed_recipes.csv', index=False)
                print("[OK] Data saved as 'processed_recipes.csv'")
            
            print("\n" + "="*70)
            print("SYSTEM READY!")
            print("="*70)
            print("\nQuick usage:")
            print("1. recommender.find_recipes('your ingredients')")
            print("2. recommender.recommend_simple('ingredients') for minimal extra ingredients")
            print("3. interactive_mode(recommender) for interactive use")
            print("\nExample:")
            print("  results = recommender.find_recipes('chicken, rice, vegetables', top_n=5)")
            print("  print(results[['recipe_name', 'match_score', 'total_time']])")
        else:
            print("\n[ERROR] System initialization failed. Please check your dataset.")
