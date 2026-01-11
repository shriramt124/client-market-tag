

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from datetime import datetime
import re
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_FILE = 'NPD tag_Shriram.xlsx'
OUTPUT_FILE = f'NPD_SMART_TAGGED_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'

# AI similarity threshold (only used AFTER keyword match)
AI_CONFIRMATION_THRESHOLD = 0.35  # Lower because we already filtered by keywords

# Model
MODEL_NAME = 'all-MiniLM-L6-v2'

# ============================================================================
# CATEGORY DEFINITIONS - Keywords that define each category
# A product MUST contain at least one of these keywords to be considered
# ============================================================================

CATEGORY_KEYWORDS = {
    # Coffee & Tea Related
    'Drip Coffee Machines': [
        'coffee maker', 'coffee machine', 'drip coffee', 'filter coffee',
        'espresso machine', 'espresso maker', 'cappuccino machine', 
        'latte machine', 'nespresso', 'dolce gusto', 'coffee brewer',
        'bean to cup', 'coffee pot', 'percolator'
    ],
    'Single Serve Machines': [
        'nespresso', 'dolce gusto', 'single serve', 'pod coffee', 
        'capsule coffee', 'k-cup', 'coffee pod'
    ],
    'Tea & Coffee': [
        'tea powder', 'coffee powder', 'instant coffee', 'tea bags',
        'green tea', 'black tea', 'chai powder', 'matcha powder',
        'coffee beans', 'ground coffee', 'tea leaves'
    ],
    'Electric Blade Grinders': [
        'coffee grinder', 'spice grinder', 'blade grinder', 'bean grinder',
        'electric grinder', 'grinding machine'
    ],
    'Handheld Milk Frothers': [
        'milk frother', 'frother', 'milk foam', 'foam maker',
        'milk steamer', 'aeroccino', 'latte art'
    ],
    
    # Blenders
    'Hand Blenders': [
        'hand blender', 'immersion blender', 'stick blender', 'handheld blender'
    ],
    'Countertop Blenders': [
        'countertop blender', 'blender', 'smoothie maker', 'smoothie blender',
        'nutribullet', 'nutri bullet', 'ninja blender', 'vitamix'
    ],
    'Mini Blenders': [
        'mini blender', 'personal blender', 'portable blender', 'travel blender'
    ],
    
    # Cooking Appliances
    'Air Fryers': [
        'air fryer', 'airfryer', 'air fry', 'hot air fryer', 
        'oil free fryer', 'air crisp'
    ],
    'Fryer Accessories': [
        'air fryer liner', 'fryer basket', 'fryer accessory', 'fryer pan',
        'air fryer paper', 'fryer rack'
    ],
    'Electric Pressure Cookers': [
        'pressure cooker', 'instant pot', 'instapot', 'electric pressure',
        'multi cooker', 'programmable pressure'
    ],
    'Electric Multi-Cookers': [
        'multi cooker', 'multicooker', 'multi-cooker', 'slow cooker',
        'all-in-one cooker'
    ],
    'Rice Cookers': [
        'rice cooker', 'rice maker', 'rice steamer', 'rice pot'
    ],
    
    # Toasters & Ovens
    'Toasters': [
        'toaster', 'bread toaster', 'pop-up toaster', 'popup toaster',
        '2 slice toaster', '4 slice toaster'
    ],
    'Toaster Ovens': [
        'toaster oven', 'oven toaster', 'convection oven', 'mini oven',
        'countertop oven', 'baking oven'
    ],
    
    # Waffle & Breakfast
    'Waffle Makers': [
        'waffle maker', 'waffle iron', 'waffle machine', 'belgian waffle'
    ],
    'Waffle Makers & Irons': [
        'waffle maker', 'waffle iron', 'pancake maker'
    ],
    'Egg Cookers': [
        'egg cooker', 'egg boiler', 'egg steamer', 'egg maker'
    ],
    'Popcorn Poppers': [
        'popcorn maker', 'popcorn popper', 'popcorn machine'
    ],
    
    # Food Processors
    'Full Size Food Processors': [
        'food processor', 'food chopper', 'vegetable processor'
    ],
    'Mini Food Processors & Choppers': [
        'mini chopper', 'mini processor', 'small chopper', 'garlic chopper',
        'onion chopper', 'vegetable chopper'
    ],
    'Choppers': [
        'chopper', 'food chopper', 'vegetable chopper', 'onion chopper'
    ],
    
    # Juicers
    'Single Auger Masticating Juicers': [
        'juicer', 'masticating juicer', 'slow juicer', 'cold press juicer',
        'juice extractor', 'citrus juicer'
    ],
    
    # Kettles
    'Electric Kettles': [
        'electric kettle', 'water kettle', 'tea kettle', 'cordless kettle',
        'hot water kettle', 'kettle'
    ],
    
    # Steamers & Irons
    'Vertical Steamers': [
        'garment steamer', 'clothes steamer', 'vertical steamer', 
        'fabric steamer', 'handheld steamer'
    ],
    'Steam Irons': [
        'steam iron', 'iron', 'pressing iron', 'clothes iron'
    ],
    
    # Ice & Cold
    'Ice Cream Machines': [
        'ice cream maker', 'ice cream machine', 'gelato maker', 'frozen dessert'
    ],
    'Ice Cube Makers': [
        'ice maker', 'ice cube maker', 'ice machine', 'portable ice'
    ],
    
    # Mixers
    'Stand Mixers': [
        'stand mixer', 'kitchen mixer', 'dough mixer', 'cake mixer',
        'electric mixer', 'planetary mixer'
    ],
    
    # Scales
    'Digital Scales': [
        'kitchen scale', 'digital scale', 'food scale', 'weighing scale'
    ],
    'Baby Kitchen Scales': [
        'baby scale', 'infant scale'
    ],
    
    # Soda
    'Soda Makers': [
        'soda maker', 'sparkling water maker', 'carbonator', 'sodastream'
    ],
    'Soda Maker Accessories': [
        'soda bottle', 'co2 cylinder', 'carbonating bottle', 'sodastream bottle',
        'gas cylinder', 'co2 cartridge'
    ],
    
    # Purifiers
    'HEPA Air Purifiers': [
        'air purifier', 'air purifiers', 'hepa filter', 'hepa air', 
        'air cleaner', 'purifier', 'air filter', 'room purifier',
        'levoit', 'coway', 'winix', 'honeywell purifier'
    ],
    
    # Cookware & Kitchen
    'Frying Pans': [
        'frying pan', 'fry pan', 'skillet', 'saute pan', 'non-stick pan'
    ],
    'Pot & Pan Sets': [
        'pot set', 'pan set', 'cookware set', 'pots and pans'
    ],
    'Container Sets': [
        'container set', 'food container', 'storage container', 
        'lunch box', 'meal prep container', 'airtight container'
    ],
    'Block Sets': [
        'knife set', 'knife block', 'cutlery set', 'kitchen knife'
    ],
    'Graters': [
        'grater', 'cheese grater', 'vegetable grater', 'box grater'
    ],
    'Filters': [
        'water filter', 'coffee filter', 'filter cartridge'
    ],
    'Parchments': [
        'parchment paper', 'baking paper', 'air fryer liner', 'baking liner',
        'silicone mat'
    ]
}

# Products containing these words should NEVER be tagged
ABSOLUTE_EXCLUSIONS = [
    # Electronics
    'laptop', 'phone', 'iphone', 'samsung galaxy', 'smartphone', 'tablet', 
    'ipad', 'computer', 'pc', 'monitor', 'keyboard', 'mouse', 'headphone', 
    'earbuds', 'airpods', 'speaker', 'bluetooth speaker', 'router', 'modem',
    'tv', 'television', 'camera', 'dslr', 'gopro', 'drone', 'gaming',
    'playstation', 'xbox', 'nintendo', 'console',
    
    # Large Appliances (not what client sells)
    'washing machine', 'dryer', 'dishwasher', 'refrigerator', 'fridge',
    'air conditioner', 'ac unit', 'heater', 'ceiling fan',
    
    # Fashion & Accessories
    'handbag', 'purse', 'wallet', 'luggage', 'backpack', 'suitcase',
    'watch', 'smartwatch', 'jewelry', 'necklace', 'bracelet', 'ring',
    'shoes', 'sneakers', 'boots', 'sandals', 'clothing', 'shirt', 'pants',
    'dress', 'jacket', 'sunglasses',
    
    # Beauty & Personal Care
    'perfume', 'cologne', 'makeup', 'lipstick', 'mascara', 'foundation',
    'skincare', 'moisturizer', 'shampoo', 'conditioner', 'toothpaste',
    'toothbrush', 'razor', 'trimmer', 'hair dryer', 'straightener',
    
    # Drinks & Bottles (NOT coffee makers)
    'tumbler', 'water bottle', 'flask', 'thermos', 'sports bottle',
    'stanley cup', 'quencher', 'hydration',
    
    # Furniture & Home
    'furniture', 'bed', 'mattress', 'sofa', 'couch', 'chair', 'table',
    'desk', 'shelf', 'cabinet', 'lamp', 'curtain', 'rug', 'carpet',
    
    # Books & Media
    'book', 'kindle', 'e-reader', 'notebook', 'diary', 'planner',
    
    # Automotive
    'car', 'automotive', 'vehicle', 'tire', 'motor', 'engine',
    
    # Toys & Games
    'toy', 'doll', 'lego', 'puzzle', 'board game',
    
    # Pet
    'pet food', 'dog food', 'cat food', 'pet toy',
    
    # Baby (non-kitchen)
    'diaper', 'stroller', 'car seat', 'baby clothes'
]

# ============================================================================
# SMART TAGGER CLASS
# ============================================================================

class SmartProductTagger:
    def __init__(self):
        self.model = None
        self.client_df = None
        self.market_df = None
        self.category_embeddings = {}
        self.stats = {
            'total': 0,
            'tagged': 0,
            'excluded': 0,
            'by_category': {}
        }
        
    def load_data(self):
        """Load data from Excel"""
        print("=" * 80)
        print("STEP 1: Loading Data")
        print("=" * 80)
        
        self.client_df = pd.read_excel(INPUT_FILE, sheet_name='Client')
        self.market_df = pd.read_excel(INPUT_FILE, sheet_name='Market Data')
        
        self.stats['total'] = len(self.market_df)
        
        print(f"✓ Client products: {len(self.client_df)}")
        print(f"✓ Market products: {len(self.market_df)}")
        
        # Get unique categories from client
        self.client_categories = self.client_df['Category'].unique().tolist()
        print(f"✓ Client categories: {len(self.client_categories)}")
        
    def load_model(self):
        """Load AI model for similarity confirmation"""
        print("\n" + "=" * 80)
        print("STEP 2: Loading AI Model")
        print("=" * 80)
        
        self.model = SentenceTransformer(MODEL_NAME)
        print("✓ Model loaded")
        
    def prepare_embeddings(self):
        """Prepare embeddings for client products by category"""
        print("\n" + "=" * 80)
        print("STEP 3: Preparing Category Embeddings")
        print("=" * 80)
        
        for category in tqdm(self.client_categories, desc="Processing"):
            products = self.client_df[self.client_df['Category'] == category]['Title'].tolist()
            
            if products:
                embeddings = self.model.encode(products, show_progress_bar=False)
                self.category_embeddings[category] = {
                    'titles': products,
                    'embeddings': embeddings,
                    'centroid': np.mean(embeddings, axis=0)
                }
        
        print(f"✓ Prepared embeddings for {len(self.category_embeddings)} categories")
        
    def is_excluded(self, title):
        """Check if product should be excluded"""
        if pd.isna(title) or not isinstance(title, str):
            return True
            
        title_lower = title.lower()
        
        # Check each exclusion - but be careful not to exclude valid products
        for exclusion in ABSOLUTE_EXCLUSIONS:
            # Use word boundary check to avoid partial matches
            # e.g., 'fan' shouldn't exclude 'infant' 
            import re
            pattern = r'\b' + re.escape(exclusion) + r'\b'
            if re.search(pattern, title_lower):
                return True
        return False
    
    def find_matching_categories(self, title):
        """Find which categories this product might belong to based on keywords"""
        if pd.isna(title) or not isinstance(title, str):
            return []
            
        title_lower = title.lower()
        matching_categories = []
        
        for category, keywords in CATEGORY_KEYWORDS.items():
            # Only consider categories that the client actually has
            if category not in self.client_categories:
                continue
            
            matched = False
            for keyword in keywords:
                # Handle both singular and plural by checking if keyword root is present
                keyword_lower = keyword.lower()
                
                # Direct match
                if keyword_lower in title_lower:
                    matched = True
                    break
                
                # Handle plurals: if keyword ends with 's', also check without 's'
                if keyword_lower.endswith('s') and keyword_lower[:-1] in title_lower:
                    matched = True
                    break
                
                # Handle plurals: if keyword doesn't end with 's', also check with 's'
                if not keyword_lower.endswith('s') and (keyword_lower + 's') in title_lower:
                    matched = True
                    break
                    
            if matched:
                matching_categories.append(category)
        
        return matching_categories
    
    def get_ai_similarity(self, title, category):
        """Get AI similarity score for a product against a category"""
        if category not in self.category_embeddings:
            return 0.0
            
        # Get product embedding
        product_embedding = self.model.encode([title], show_progress_bar=False)[0]
        
        # Compare with category
        data = self.category_embeddings[category]
        
        # Max similarity with any product in category
        similarities = cosine_similarity([product_embedding], data['embeddings'])[0]
        max_sim = np.max(similarities)
        
        # Also compare with centroid
        centroid_sim = cosine_similarity([product_embedding], [data['centroid']])[0][0]
        
        # Combined score
        return 0.7 * max_sim + 0.3 * centroid_sim
    
    def tag_products(self):
        """Main tagging logic - Category First approach"""
        print("\n" + "=" * 80)
        print("STEP 4: Smart Tagging (Category-First Approach)")
        print("=" * 80)
        
        # Initialize columns
        self.market_df['Tagged_Client'] = None
        self.market_df['Tagged_Category'] = None
        self.market_df['Similarity_Score'] = 0.0
        self.market_df['Match_Method'] = None
        
        client_name = self.client_df['Client'].iloc[0]
        
        for idx, row in tqdm(self.market_df.iterrows(), 
                           total=len(self.market_df),
                           desc="Tagging"):
            
            title = row['Title']
            
            # Step 1: Check exclusions
            if self.is_excluded(title):
                self.stats['excluded'] += 1
                continue
            
            # Step 2: Find matching categories via keywords
            matching_cats = self.find_matching_categories(title)
            
            if not matching_cats:
                continue  # No keyword match = no tag
            
            # Step 3: Get AI similarity for each matching category
            best_category = None
            best_score = 0.0
            
            for category in matching_cats:
                score = self.get_ai_similarity(title, category)
                if score > best_score:
                    best_score = score
                    best_category = category
            
            # Step 4: Apply threshold and tag
            if best_score >= AI_CONFIRMATION_THRESHOLD and best_category:
                self.market_df.at[idx, 'Tagged_Client'] = client_name
                self.market_df.at[idx, 'Tagged_Category'] = best_category
                self.market_df.at[idx, 'Similarity_Score'] = round(best_score, 4)
                self.market_df.at[idx, 'Match_Method'] = 'Keyword + AI'
                
                self.stats['tagged'] += 1
                self.stats['by_category'][best_category] = \
                    self.stats['by_category'].get(best_category, 0) + 1
        
        print("✓ Tagging complete")
    
    def merge_to_original(self):
        """Merge tags to original columns"""
        print("\n" + "=" * 80)
        print("STEP 5: Merging Results")
        print("=" * 80)
        
        self.market_df['Client'] = self.market_df.apply(
            lambda r: r['Tagged_Client'] if pd.notna(r['Tagged_Client']) else r['Client'],
            axis=1
        )
        self.market_df['Category'] = self.market_df.apply(
            lambda r: r['Tagged_Category'] if pd.notna(r['Tagged_Category']) else r['Category'],
            axis=1
        )
        
        print("✓ Merged")
    
    def save_results(self):
        """Save to Excel"""
        print("\n" + "=" * 80)
        print("STEP 6: Saving Results")
        print("=" * 80)
        
        with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
            self.market_df.to_excel(writer, sheet_name='Market Data', index=False)
            self.client_df.to_excel(writer, sheet_name='Client', index=False)
            
            # Summary
            summary = pd.DataFrame({
                'Metric': ['Total Products', 'Products Tagged', 'Products Excluded', 
                          'Tagging Rate %'],
                'Value': [self.stats['total'], self.stats['tagged'], 
                         self.stats['excluded'],
                         round(100 * self.stats['tagged'] / self.stats['total'], 2)]
            })
            summary.to_excel(writer, sheet_name='Summary', index=False)
        
        print(f"✓ Saved to: {OUTPUT_FILE}")
    
    def print_summary(self):
        """Print results"""
        print("\n" + "=" * 80)
        print("TAGGING SUMMARY")
        print("=" * 80)
        
        print(f"\n📊 Statistics:")
        print(f"  • Total products: {self.stats['total']:,}")
        print(f"  • Tagged: {self.stats['tagged']:,}")
        print(f"  • Excluded: {self.stats['excluded']:,}")
        print(f"  • Rate: {100 * self.stats['tagged'] / self.stats['total']:.2f}%")
        
        print(f"\n📦 By Category:")
        for cat, count in sorted(self.stats['by_category'].items(), 
                                 key=lambda x: x[1], reverse=True):
            print(f"  • {cat}: {count}")
    
    def show_examples(self):
        """Show sample tagged products"""
        print("\n" + "=" * 80)
        print("SAMPLE TAGGED PRODUCTS")
        print("=" * 80)
        
        # Show coffee machines
        coffee = self.market_df[
            (self.market_df['Tagged_Client'].notna()) &
            (self.market_df['Title'].str.contains('coffee|espresso|nespresso', case=False, na=False))
        ][['Title', 'Tagged_Category', 'Similarity_Score']].head(10)
        
        if len(coffee) > 0:
            print("\n☕ Coffee/Espresso Machines Tagged:")
            for _, row in coffee.iterrows():
                print(f"  ✓ {row['Title'][:70]}...")
                print(f"    → {row['Tagged_Category']} ({row['Similarity_Score']:.3f})")
        
        # Show air fryers
        fryers = self.market_df[
            (self.market_df['Tagged_Client'].notna()) &
            (self.market_df['Tagged_Category'] == 'Air Fryers')
        ][['Title', 'Similarity_Score']].head(5)
        
        if len(fryers) > 0:
            print("\n🍟 Air Fryers Tagged:")
            for _, row in fryers.iterrows():
                print(f"  ✓ {row['Title'][:70]}... ({row['Similarity_Score']:.3f})")
    
    def verify_no_false_positives(self):
        """Check that we didn't tag wrong products"""
        print("\n" + "=" * 80)
        print("VERIFICATION - Checking for False Positives")
        print("=" * 80)
        
        # Check if any tumblers were tagged
        tagged = self.market_df[self.market_df['Tagged_Client'].notna()]
        
        false_positive_keywords = ['tumbler', 'handbag', 'laptop', 'phone', 
                                   'watch', 'luggage', 'perfume']
        
        for keyword in false_positive_keywords:
            matches = tagged[tagged['Title'].str.contains(keyword, case=False, na=False)]
            if len(matches) > 0:
                print(f"⚠️  WARNING: Found {len(matches)} {keyword} products tagged!")
                for _, row in matches.head(3).iterrows():
                    print(f"    - {row['Title'][:60]}... [{row['Tagged_Category']}]")
            else:
                print(f"✓ No {keyword} products tagged (correct!)")
    
    def run(self):
        """Execute full pipeline"""
        print("\n" + "=" * 80)
        print("SMART PRODUCT TAGGER - Category-First Approach")
        print("=" * 80)
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        self.load_data()
        self.load_model()
        self.prepare_embeddings()
        self.tag_products()
        self.merge_to_original()
        self.save_results()
        self.print_summary()
        self.show_examples()
        self.verify_no_false_positives()
        
        print(f"\n✅ Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)


if __name__ == "__main__":
    tagger = SmartProductTagger()
    tagger.run()
