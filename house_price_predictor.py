# Step 1: Import the library we need
from sklearn.linear_model import LinearRegression

# Step 2: Create our training data (features)
# Each row = [house_size (sq ft), number_of_rooms, location_score (1-10)]
X_train = [
    [1400, 3, 6],
    [1600, 3, 7],
    [1700, 4, 8],
    [1875, 4, 9],
    [1100, 2, 4],
    [1550, 3, 6],
    [2350, 5, 9],
    [2450, 5, 10],
    [1200, 2, 5],
    [1800, 4, 7],
]

# Step 3: Create the target values (house prices in dollars)
y_train = [245000, 312000, 340000, 420000, 165000, 290000, 550000, 585000, 190000, 360000]

# Step 4: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)  # The model learns patterns from the data

# Step 5: Predict the price for a new house
new_house = [[2400, 4, 5]]
predicted_price = model.predict(new_house)

# Step 6: Display the result
print("===== House Price Prediction =====")
print(f"House Size:      {new_house[0][0]} sq ft")
print(f"Rooms:           {new_house[0][1]}")
print(f"Location Score:  {new_house[0][2]}")
print(f"Predicted house price: ${predicted_price[0]:,.2f}")
