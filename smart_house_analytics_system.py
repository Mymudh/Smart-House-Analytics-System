import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import matplotlib.animation as animation

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


data = {
    "Area":[1000,1500,1800,2400,3000,3500,4000,4500],
    "Bedrooms":[2,3,3,4,4,5,5,6],
    "Bathrooms":[1,2,2,3,3,4,4,5],
    "Price":[200000,300000,350000,500000,650000,800000,900000,1000000]
}
df = pd.DataFrame(data)

print(df)


sns.pairplot(df)
plt.show()

sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()


fig = px.scatter_3d(df, x='Area', y='Bedrooms', z='Price',
                    color='Price', size='Price',
                    title="Interactive 3D House Data")
fig.show()

fig, ax = plt.subplots()

def animate(i):
    ax.clear()
    ax.scatter(df["Area"][:i+1], df["Price"][:i+1])
    ax.plot(df["Area"][:i+1], df["Price"][:i+1])
    ax.set_title("Animated Price Growth")

ani = animation.FuncAnimation(fig, animate, frames=len(df), interval=500)
plt.show()


X = df[["Area","Bedrooms","Bathrooms"]]
y = df["Price"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(X_scaled,y,test_size=0.2,random_state=42)


rf = RandomForestRegressor()
rf.fit(X_train,y_train)
pred_rf = rf.predict(X_test)

print("Random Forest MSE:", mean_squared_error(y_test,pred_rf))


ann = Sequential([
    Dense(16, activation='relu', input_shape=(3,)),
    Dense(8, activation='relu'),
    Dense(1)
])

ann.compile(optimizer='adam', loss='mse')
ann.fit(X_train, y_train, epochs=100, verbose=0)

pred_ann = ann.predict(X_test)

print("ANN MSE:", mean_squared_error(y_test,pred_ann))

results = {
    "Random Forest": mean_squared_error(y_test,pred_rf),
    "ANN": mean_squared_error(y_test,pred_ann)
}

plt.bar(results.keys(), results.values())
plt.title("Model Comparison")
plt.show()


print("\nEnter house details:")
area = float(input("Area: "))
bed = int(input("Bedrooms: "))
bath = int(input("Bathrooms: "))

user = scaler.transform([[area,bed,bath]])
prediction = rf.predict(user)

print("\n🏠 Predicted Price:", int(prediction[0]))