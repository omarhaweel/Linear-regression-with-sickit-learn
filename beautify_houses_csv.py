import numpy as np

# Read the original file
data = np.loadtxt("./data/houses.txt", delimiter=',')

# Column names
column_names = ["Size (sqft)", "Bedrooms", "Floors", "Age (years)", "Price (1000s dollars)"]

# Create CSV version with headers
output_lines = []

# Add header row
output_lines.append(",".join(column_names))

# Process each row - convert to readable format
for row in data:
    size = f"{row[0]:.0f}"
    bedrooms = f"{row[1]:.0f}"
    floors = f"{row[2]:.0f}"
    age = f"{row[3]:.0f}"
    price = f"{row[4]:.2f}"
    
    formatted_row = f"{size},{bedrooms},{floors},{age},{price}"
    output_lines.append(formatted_row)

# Write to CSV file
with open("./data/houses_beautified.csv", "w") as f:
    f.write("\n".join(output_lines))

print("CSV beautified file created: ./data/houses_beautified.csv")
print(f"\nFirst 5 rows:")
print("\n".join(output_lines[:6]))

