import numpy as np

# Read the original file
data = np.loadtxt("./data/houses.txt", delimiter=',')

# Create a beautified version that's compatible with load_house_data()
# (which uses skiprows=1, so we'll add an empty first line or header)
output_lines = []

# Add empty first line (for skiprows=1 compatibility) OR add header
# Option 1: Empty line (maintains exact compatibility)
output_lines.append("")

# Option 2: Uncomment below to add header instead
# output_lines.append("Size (sqft),Bedrooms,Floors,Age (years),Price (1000s dollars)")

# Process each row - convert to readable format
for row in data:
    size = f"{row[0]:.0f}"
    bedrooms = f"{row[1]:.0f}"
    floors = f"{row[2]:.0f}"
    age = f"{row[3]:.0f}"
    price = f"{row[4]:.2f}"
    
    formatted_row = f"{size},{bedrooms},{floors},{age},{price}"
    output_lines.append(formatted_row)

# Backup original file first
import shutil
shutil.copy("./data/houses.txt", "./data/houses.txt.backup")
print("Original file backed up to: ./data/houses.txt.backup")

# Write beautified version
with open("./data/houses.txt", "w") as f:
    f.write("\n".join(output_lines))

print("Original houses.txt has been beautified!")
print(f"\nFirst 5 rows of new file:")
print("\n".join(output_lines[:6]))

