
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

# File paths
INPUT_FILE = 'NPD tag_Shriram.xlsx'
OUTPUT_FILE = f'NPD_tag_TAGGED_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'

# Similarity thresholds - BALANCED for accuracy
HIGH_CONFIDENCE_THRESHOLD = 0.70    # Auto-tag with high confidence  
MEDIUM_CONFIDENCE_THRESHOLD = 0.58  # Tag but mark for review (catches related coffee machines)
MIN_THRESHOLD = 0.52                # Minimum to consider

# Model configuration
MODEL_NAME = 'all-MiniLM-L6-v2'  # Fast and efficient sentence transformer model

# Negative keywords - products containing these should NOT be tagged
NEGATIVE_KEYWORDS = [
    'laptop', 'phone', 'iphone', 'samsung galaxy', 'tablet', 'ipad',
    'computer', 'monitor', 'keyboard', 'mouse', 'headphone', 'earbuds',
    'tv', 'television', 'camera', 'speaker', 'router', 'modem',
    'washing machine', 'dryer', 'dishwasher', 'refrigerator', 'fridge',
    'ac unit', 'air conditioner', 'heater', 'fan', 'vacuum cleaner',
    'furniture', 'bed', 'sofa', 'chair', 'table', 'desk',
    'clothing', 'shoes', 'bag', 'wallet', 'watch',
    'toy', 'game console', 'playstation', 'xbox', 'nintendo',
    'book', 'kindle', 'e-reader', 'notebook',
    'car', 'automotive', 'motor', 'vehicle',
    'beauty', 'makeup', 'skincare', 'perfume', 'shampoo', 'toothpaste'
]

# ============================================================================
# MAIN CLASS
# ============================================================================

class AIProductTagger:
    def __init__(self, input_file, output_file):
        self.input_file = input_file
        self.output_file = output_file
        self.model = None
        self.client_df = None
        self.market_df = None
        self.category_embeddings = {}
        self.stats = {
            'total_market_products': 0,
            'products_tagged': 0,
            'high_confidence': 0,
            'medium_confidence': 0,
            'by_category': {}
        }
        
    def load_data(self):
        """Load both sheets from Excel file"""
        print("=" * 80)
        print("STEP 1: Loading Data")
        print("=" * 80)
        
        self.client_df = pd.read_excel(self.input_file, sheet_name='Client')
        self.market_df = pd.read_excel(self.input_file, sheet_name='Market Data')
        
        print(f"✓ Client products loaded: {len(self.client_df)}")
        print(f"✓ Market products loaded: {len(self.market_df)}")
        print(f"✓ Client categories: {self.client_df['Category'].nunique()}")
        
        self.stats['total_market_products'] = len(self.market_df)
        
    def load_model(self):
        """Load the sentence transformer model"""
        print("\n" + "=" * 80)
        print("STEP 2: Loading AI Model")
        print("=" * 80)
        
        print(f"Loading model: {MODEL_NAME}")
        print("(This may take a minute on first run...)")
        self.model = SentenceTransformer(MODEL_NAME)
        print("✓ Model loaded successfully")
        
    def prepare_client_embeddings(self):
        """Generate embeddings for client products grouped by category"""
        print("\n" + "=" * 80)
        print("STEP 3: Preparing Client Product Embeddings")
        print("=" * 80)
        
        categories = self.client_df['Category'].unique()
        
        for category in tqdm(categories, desc="Processing categories"):
            # Get all products in this category
            category_products = self.client_df[
                self.client_df['Category'] == category
            ]['Title'].tolist()
            
            # Generate embeddings
            embeddings = self.model.encode(
                category_products,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            # Store embeddings and titles
            self.category_embeddings[category] = {
                'titles': category_products,
                'embeddings': embeddings,
                'avg_embedding': np.mean(embeddings, axis=0)  # Category centroid
            }
            
        print(f"✓ Generated embeddings for {len(categories)} categories")
        
    def find_best_match(self, market_title):
        """
        Find the best matching category for a market product
        Returns: (category, similarity_score, confidence_level)
        """
        # Handle NaN or non-string titles
        if pd.isna(market_title) or not isinstance(market_title, str):
            return None, 0.0, 'No Match'
        
        # NEGATIVE FILTER: Check if product contains excluded keywords
        title_lower = market_title.lower()
        for negative_keyword in NEGATIVE_KEYWORDS:
            if negative_keyword in title_lower:
                return None, 0.0, 'No Match'  # Reject immediately
        
        # Generate embedding for market product
        market_embedding = self.model.encode(
            [market_title],
            show_progress_bar=False,
            convert_to_numpy=True
        )[0]
        
        best_category = None
        best_score = 0.0
        
        # Compare with each category
        for category, data in self.category_embeddings.items():
            # Method 1: Compare with category centroid (average)
            centroid_similarity = cosine_similarity(
                [market_embedding],
                [data['avg_embedding']]
            )[0][0]
            
            # Method 2: Compare with all products in category and take max
            all_similarities = cosine_similarity(
                [market_embedding],
                data['embeddings']
            )[0]
            max_similarity = np.max(all_similarities)
            
            # Use weighted combination - pure AI semantic similarity
            combined_score = 0.70 * max_similarity + 0.30 * centroid_similarity
            
            if combined_score > best_score:
                best_score = combined_score
                best_category = category
        
        # Determine confidence level
        if best_score >= HIGH_CONFIDENCE_THRESHOLD:
            confidence = 'High'
        elif best_score >= MEDIUM_CONFIDENCE_THRESHOLD:
            confidence = 'Medium'
        elif best_score >= MIN_THRESHOLD:
            confidence = 'Low'
        else:
            confidence = 'No Match'
            
        return best_category, best_score, confidence
    
    def tag_market_products(self):
        """Tag all market products using AI similarity matching"""
        print("\n" + "=" * 80)
        print("STEP 4: Tagging Market Products")
        print("=" * 80)
        
        # Initialize new columns
        self.market_df['Tagged_Client'] = None
        self.market_df['Tagged_Category'] = None
        self.market_df['Similarity_Score'] = 0.0
        self.market_df['Confidence'] = 'No Match'
        
        # Get client name from client sheet
        client_name = self.client_df['Client'].iloc[0]
        
        # Process each market product
        print(f"Processing {len(self.market_df)} market products...")
        
        for idx, row in tqdm(self.market_df.iterrows(), 
                            total=len(self.market_df),
                            desc="Tagging products"):
            
            market_title = row['Title']
            
            # Find best matching category
            category, score, confidence = self.find_best_match(market_title)
            
            # Update dataframe
            self.market_df.at[idx, 'Similarity_Score'] = round(score, 4)
            self.market_df.at[idx, 'Confidence'] = confidence
            
            # Only tag if above minimum threshold
            if score >= MEDIUM_CONFIDENCE_THRESHOLD:
                self.market_df.at[idx, 'Tagged_Client'] = client_name
                self.market_df.at[idx, 'Tagged_Category'] = category
                self.stats['products_tagged'] += 1
                
                # Update stats
                if confidence == 'High':
                    self.stats['high_confidence'] += 1
                elif confidence == 'Medium':
                    self.stats['medium_confidence'] += 1
                    
                # Category stats
                if category not in self.stats['by_category']:
                    self.stats['by_category'][category] = 0
                self.stats['by_category'][category] += 1
        
        print(f"✓ Tagging complete!")
        
    def merge_tags_to_original_columns(self):
        """Merge tagged columns into original Client and Category columns"""
        print("\n" + "=" * 80)
        print("STEP 5: Merging Tags to Original Columns")
        print("=" * 80)
        
        # Update original Client column where we have tags
        self.market_df['Client'] = self.market_df.apply(
            lambda row: row['Tagged_Client'] if pd.notna(row['Tagged_Client']) 
            else row['Client'], 
            axis=1
        )
        
        # Update original Category column where we have tags
        self.market_df['Category'] = self.market_df.apply(
            lambda row: row['Tagged_Category'] if pd.notna(row['Tagged_Category']) 
            else row['Category'], 
            axis=1
        )
        
        print("✓ Tags merged into original columns")
        
    def save_results(self):
        """Save tagged data to Excel"""
        print("\n" + "=" * 80)
        print("STEP 6: Saving Results")
        print("=" * 80)
        
        # Create Excel writer
        with pd.ExcelWriter(self.output_file, engine='openpyxl') as writer:
            # Save market data with all columns (including tagged columns for review)
            self.market_df.to_excel(writer, sheet_name='Market Data', index=False)
            
            # Save client data unchanged
            self.client_df.to_excel(writer, sheet_name='Client', index=False)
            
            # Create summary sheet
            summary_data = {
                'Metric': [
                    'Total Market Products',
                    'Products Tagged',
                    'Tagging Rate (%)',
                    'High Confidence Tags',
                    'Medium Confidence Tags',
                    '',
                    'Tags by Category:'
                ],
                'Value': [
                    self.stats['total_market_products'],
                    self.stats['products_tagged'],
                    round(100 * self.stats['products_tagged'] / 
                          self.stats['total_market_products'], 2),
                    self.stats['high_confidence'],
                    self.stats['medium_confidence'],
                    '',
                    ''
                ]
            }
            
            # Add category breakdown
            for category, count in sorted(self.stats['by_category'].items()):
                summary_data['Metric'].append(f"  {category}")
                summary_data['Value'].append(count)
            
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        print(f"✓ Results saved to: {self.output_file}")
        
    def print_summary(self):
        """Print summary statistics"""
        print("\n" + "=" * 80)
        print("TAGGING SUMMARY")
        print("=" * 80)
        
        print(f"\n📊 Overall Statistics:")
        print(f"  • Total market products: {self.stats['total_market_products']:,}")
        print(f"  • Products tagged: {self.stats['products_tagged']:,}")
        print(f"  • Tagging rate: {100 * self.stats['products_tagged'] / self.stats['total_market_products']:.2f}%")
        
        print(f"\n🎯 Confidence Breakdown:")
        print(f"  • High confidence (≥{HIGH_CONFIDENCE_THRESHOLD}): {self.stats['high_confidence']:,}")
        print(f"  • Medium confidence (≥{MEDIUM_CONFIDENCE_THRESHOLD}): {self.stats['medium_confidence']:,}")
        
        print(f"\n📦 Tags by Category:")
        for category, count in sorted(self.stats['by_category'].items(), 
                                      key=lambda x: x[1], 
                                      reverse=True):
            print(f"  • {category}: {count:,}")
        
        print("\n" + "=" * 80)
        
    def show_examples(self, n=5):
        """Show example tagged products"""
        print("\n" + "=" * 80)
        print(f"EXAMPLE TAGGED PRODUCTS (Top {n} by similarity)")
        print("=" * 80)
        
        # Get tagged products sorted by similarity
        tagged = self.market_df[
            self.market_df['Tagged_Client'].notna()
        ].sort_values('Similarity_Score', ascending=False).head(n)
        
        for idx, (_, row) in enumerate(tagged.iterrows(), 1):
            print(f"\n{idx}. {row['Title'][:80]}...")
            print(f"   Category: {row['Tagged_Category']}")
            print(f"   Similarity: {row['Similarity_Score']:.4f}")
            print(f"   Confidence: {row['Confidence']}")
        
        print("\n" + "=" * 80)
        
    def run(self):
        """Execute the complete tagging pipeline"""
        print("\n" + "=" * 80)
        print("AI-BASED PRODUCT TAGGING SYSTEM")
        print("=" * 80)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Execute pipeline
        self.load_data()
        self.load_model()
        self.prepare_client_embeddings()
        self.tag_market_products()
        self.merge_tags_to_original_columns()
        self.save_results()
        
        # Show results
        self.print_summary()
        self.show_examples()
        
        print(f"\n✅ Process completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    tagger = AIProductTagger(INPUT_FILE, OUTPUT_FILE)
    tagger.run()
