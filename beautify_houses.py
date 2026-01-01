import numpy as np

# Read the original file
data = np.loadtxt("./data/houses.txt", delimiter=',')

# Column names based on the dataset description
column_names = ["Size (sqft)", "Bedrooms", "Floors", "Age (years)", "Price (1000s dollars)"]

# Create a beautified version
output_lines = []

# Add header row
header = f"{'Size (sqft)':>12}  {'Bedrooms':>8}  {'Floors':>6}  {'Age (years)':>12}  {'Price (1000s)':>14}"
output_lines.append(header)
output_lines.append("-" * len(header))

# Process each row
for row in data:
    size = f"{row[0]:.0f}"
    bedrooms = f"{row[1]:.0f}"
    floors = f"{row[2]:.0f}"
    age = f"{row[3]:.0f}"
    price = f"{row[4]:.2f}"
    
    formatted_row = f"{size:>12}  {bedrooms:>8}  {floors:>6}  {age:>12}  {price:>14}"
    output_lines.append(formatted_row)

# Write to a beautified file
with open("./data/houses_beautified.txt", "w") as f:
    f.write("\n".join(output_lines))

print("Beautified file created: ./data/houses_beautified.txt")
print(f"\nFirst 5 rows:")
print("\n".join(output_lines[:7]))

