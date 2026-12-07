# ------------------------------------------------------------------
#   Group number : B24
#   Student ID   : 100426221
#   Partner IDs  : 100487430, 100476024.
# ------------------------------------------------------------------

import pandas as pd

features = pd.read_csv("hand_features.csv")

noise = features['detected'] == 0  # Finds where no hand is detected.
print('images where no hand is detected:', noise.sum()) # Prints number of undetected hands.
print(features.loc[noise, ['filename', 'label']]) # Prints which photo and letter this undetected hand is.

missed = features.loc[noise, ["filename", "label"]]

features = features[features["detected"] == 1].copy() # Only keeps rows where a hand is detected.


# Only looks at the columns which have the cordinates 
# by seeing if the first letter starts woth an x, y or z
# and ignores filename, label and detected.
coordinates = [column for column in features.columns if column[0] in "xyz"]

print("Rows:", len(features)) # How many rows.
print("Coordinate columns:", len(coordinates)) # How many columns.

# How many photos of each letter.
counts = features["label"].value_counts().sort_index()
print(counts)

# Smallest and largest value in each coordinate column.
ranges = features[coordinates].agg(["min", "max"])
print(ranges)

# Smallest and largest value in each column for each letter.
letter_ranges = features.groupby("label")[coordinates].agg(["min", "max"])
print(letter_ranges)

# Stores all this sorted data into describe_data.csv.
with open("describe_data.csv", "w") as file:
    file.write("rows," + str(len(features)) + "\n")
    file.write("coordinate_columns," + str(len(coordinates)) + "\n")

    file.write("\nimages where no hand was detected\n")
    missed.to_csv(file)

    file.write("\nphotos per letter\n")
    counts.to_csv(file)

    file.write("\nminimum and maximum of each landmark\n")
    ranges.to_csv(file)

    file.write("\nminimum and maximum for each letter\n")
    letter_ranges.to_csv(file)




