"""
Interactive test script - Input your ingredients and get recipe recommendations
"""

from recipe_recommender import SimpleRecipeRecommender
import pandas as pd

def main():
    """
    Interactive recipe finder
    """
    print("="*70)
    print("INTERACTIVE RECIPE RECOMMENDATION TEST")
    print("="*70)
    
    # Load the model
    print("\n[LOAD] Loading trained model...")
    try:
        recommender = SimpleRecipeRecommender.load_model('trained_recipe_model.pkl')
        print("[OK] Model loaded successfully!")
    except FileNotFoundError:
        print("[ERROR] Model file not found! Please train the model first:")
        print("        Run: python recipe_recommender.py train")
        return
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return
    
    print("\n" + "="*70)
    print("Ready to find recipes!")
    print("="*70)
    
    while True:
        print("\n" + "-"*70)
        
        # Get ingredients from user
        print("\nEnter the ingredients you have (comma-separated):")
        print("Example: chicken, rice, vegetables")
        print("Type 'quit' to exit")
        
        user_input = input("\nYour ingredients: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using the recipe recommender!")
            break
        
        if not user_input:
            print("[WARNING] Please enter some ingredients.")
            continue
        
        # Ask about filters
        print("\nOptional filters (press Enter to skip):")
        
        filters = {}
        
        max_time = input("Maximum cooking time in minutes (e.g., 30): ").strip()
        if max_time:
            try:
                filters['max_time'] = int(max_time)
            except ValueError:
                print("[WARNING] Invalid time. Skipping this filter.")
        
        max_complexity = input("Maximum complexity (0-5, lower is simpler, e.g., 2): ").strip()
        if max_complexity:
            try:
                filters['max_complexity'] = int(max_complexity)
            except ValueError:
                print("[WARNING] Invalid complexity. Skipping this filter.")
        
        min_rating = input("Minimum rating (0-5, e.g., 4.0): ").strip()
        if min_rating:
            try:
                filters['min_rating'] = float(min_rating)
            except ValueError:
                print("[WARNING] Invalid rating. Skipping this filter.")
        
        # Ask how many results
        num_results = input("How many recipes to show (default 5): ").strip()
        try:
            top_n = int(num_results) if num_results else 5
        except ValueError:
            top_n = 5
        
        # Search for recipes
        print(f"\n[SEARCH] Searching for recipes with: {user_input}")
        if filters:
            print(f"[FILTERS] Applied filters: {filters}")
        
        try:
            # Precompute user words for matching display
            user_words = set(recommender.preprocess_user_input(user_input).split())

            results = recommender.find_recipes(
                user_input,
                top_n=top_n,
                filters=filters if filters else None
            )
            
            if len(results) == 0:
                print("\n[WARNING] No recipes found matching your criteria.")
                print("Try:")
                print("  - Using fewer filters")
                print("  - Using different ingredient names")
                print("  - Checking spelling")
                continue
            
            # Display results
            print(f"\n[SUCCESS] Found {len(results)} matching recipes:")
            print("="*70)
            
            for i, (idx, row) in enumerate(results.iterrows(), 1):
                print(f"\n{i}. {row.get('recipe_name', 'Unnamed Recipe')}")
                print(f"   [SCORE] Match Score: {row.get('final_score', 0):.3f}")

                # Show exactly which ingredients matched instead of just a percentage
                matched_ingredients = []
                missing_ingredients = []

                # Use cleaned ingredient phrases when available to avoid word-level noise
                if 'ingredients_cleaned' in row and isinstance(row['ingredients_cleaned'], list):
                    recipe_phrases = row['ingredients_cleaned']
                    for phrase in recipe_phrases:
                        # Phrase is considered matched if any user word appears in it
                        phrase_words = set(str(phrase).split())
                        if phrase_words & user_words:
                            matched_ingredients.append(phrase)
                        else:
                            missing_ingredients.append(phrase)
                elif 'ingredients_text' in row and isinstance(row['ingredients_text'], str):
                    recipe_words = set(row['ingredients_text'].split())
                    matched_ingredients = sorted(recipe_words.intersection(user_words))
                    missing_ingredients = sorted(recipe_words - user_words)

                if matched_ingredients:
                    print(f"   [MATCHED INGREDIENTS] {', '.join(matched_ingredients)}")
                else:
                    print("   [MATCHED INGREDIENTS] None")

                if missing_ingredients:
                    print(f"   [MISSING INGREDIENTS] {', '.join(missing_ingredients)}")
                else:
                    print("   [MISSING INGREDIENTS] None")

                # Show nutrition details prominently
                if 'nutrition_parsed' in row and isinstance(row['nutrition_parsed'], list) and len(row['nutrition_parsed']) > 0:
                    print(f"   [NUTRITION] {'; '.join(map(str, row['nutrition_parsed']))}")
                elif 'nutrition' in row and not pd.isna(row['nutrition']):
                    print(f"   [NUTRITION] {row['nutrition']}")
                
                if 'total_time' in row and not pd.isna(row['total_time']):
                    print(f"   [TIME] Cooking Time: {row['total_time']:.0f} minutes")
                
                if 'servings' in row and not pd.isna(row['servings']):
                    print(f"   [SERVINGS] Serves: {row['servings']}")
                
                if 'rating' in row and not pd.isna(row['rating']):
                    print(f"   [RATING] Rating: {row['rating']:.1f}/5")
                
                if 'complexity' in row and not pd.isna(row['complexity']):
                    print(f"   [COMPLEXITY] Complexity: {row['complexity']}/5")
                
                # Show ingredients
                if 'ingredients_cleaned' in row and isinstance(row['ingredients_cleaned'], list):
                    print(f"   [INGREDIENTS] {', '.join(row['ingredients_cleaned'][:5])}")
                    if len(row['ingredients_cleaned']) > 5:
                        print(f"                ... and {len(row['ingredients_cleaned']) - 5} more")
            
            # Ask if user wants simple recipes
            print("\n" + "-"*70)
            find_simple = input("\nFind recipes needing few extra ingredients? (yes/no): ").strip().lower()
            
            if find_simple in ['yes', 'y']:
                max_extra = input("Maximum extra ingredients needed (default 3): ").strip()
                try:
                    max_extra = int(max_extra) if max_extra else 3
                except ValueError:
                    max_extra = 3
                
                simple_results = recommender.recommend_simple(user_input, max_additional=max_extra)
                
                if len(simple_results) > 0:
                    print(f"\n[INFO] Recipes needing <={max_extra} extra ingredients:")
                    print("-"*70)
                    for idx, (row_idx, row) in enumerate(simple_results.iterrows(), 1):
                        print(f"\n{idx}. {row.get('recipe_name', 'Unnamed Recipe')}")
                        print(f"   Extra ingredients needed: {row['additional_needed']}")
                        if 'total_time' in row and not pd.isna(row['total_time']):
                            print(f"   Time: {row['total_time']:.0f} min")
                        if 'rating' in row and not pd.isna(row['rating']):
                            print(f"   Rating: {row['rating']:.1f}/5")
                else:
                    print("[WARNING] No simple recipes found.")
        
        except Exception as e:
            print(f"\n[ERROR] An error occurred: {e}")
            import traceback
            traceback.print_exc()
        
        # Ask if user wants to continue
        print("\n" + "="*70)
        continue_search = input("\nSearch for more recipes? (yes/no): ").strip().lower()
        if continue_search not in ['yes', 'y']:
            print("\nThank you for using the recipe recommender!")
            break

if __name__ == "__main__":
    main()
