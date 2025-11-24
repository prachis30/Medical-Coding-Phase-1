import pandas as pd
import re

def extract_keyword(description):
    """
    Extract keyword from description based on specified rules.
    """
    desc_lower = description.lower()
    
    # Rule 2: Check for "unspecified"
    if 'unspecified' in desc_lower:
        # Extract the main condition before "unspecified"
        match = re.search(r'^(.+?),?\s+unspecified', description, re.IGNORECASE)
        if match:
            condition = match.group(1).strip()
            return f"unspecified {condition.lower()}"
        return "unspecified"
    
    # Rule 1: Check for specific organisms or variants (Vibrio, biovar, etc.)
    # Look for scientific names (genus species) or biovar patterns
    organism_pattern = r'((?:Vibrio|Salmonella|Escherichia|Shigella|Yersinia)\s+\w+(?:\s+\w+)?)'
    organism_match = re.search(organism_pattern, description, re.IGNORECASE)
    if organism_match:
        return organism_match.group(1).strip()
    
    # Check for biovar specifically
    biovar_pattern = r'biovar\s+\w+'
    biovar_match = re.search(biovar_pattern, description, re.IGNORECASE)
    if biovar_match:
        return biovar_match.group(0).strip()
    
    # Rule 3: Check for disease types with single letters (e.g., "fever A", "hepatitis B")
    letter_pattern = r'(\w+\s+[A-Z])(?:\s|$|,)'
    letter_match = re.search(letter_pattern, description)
    if letter_match:
        return letter_match.group(1).strip()
    
    # Look for other significant terms (strain, serotype, type, variant)
    significant_pattern = r'((?:strain|serotype|type|variant)\s+\w+)'
    sig_match = re.search(significant_pattern, description, re.IGNORECASE)
    if sig_match:
        return sig_match.group(1).strip()
    
    # Rule 4: If no clear keyword, return the entire description
    return description.strip()

def process_csv(input_file, output_file):
    """
    Read CSV, extract keywords, and save updated CSV.
    """
    try:
        # Read the CSV file
        df = pd.read_csv(input_file)
        
        # Check if required columns exist
        if 'Code' not in df.columns or 'Description' not in df.columns:
            raise ValueError("CSV must contain 'Code' and 'Description' columns")
        
        # Apply keyword extraction to each description
        df['Keyword'] = df['Description'].apply(extract_keyword)
        
        # Save the updated CSV
        df.to_csv(output_file, index=False)
        
        print(f"✓ Successfully processed {len(df)} rows")
        print(f"✓ Output saved to: {output_file}")
        
        # Display sample results
        print("\nSample results (first 5 rows):")
        print(df[['Code', 'Description', 'Keyword']].head().to_string(index=False))
        
        return df
        
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found")
    except Exception as e:
        print(f"Error: {e}")

# Usage
if __name__ == "__main__":
    # Specify your input and output file paths
    input_file = "icd_codes_with_descriptions.csv"  # Change this to your input file path
    output_file = "output_with_keywords.csv"  # Change this to desired output path
    
    # Process the CSV
    process_csv(input_file, output_file)