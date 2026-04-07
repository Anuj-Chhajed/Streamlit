import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("📈 Linear Regression Visualizer")

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("Controls")

n_points = st.sidebar.slider("Number of Data Points", 10, 100, 50)
noise = st.sidebar.slider("Noise Level", 0.0, 20.0, 5.0)

m = st.sidebar.slider("Slope (m)", -10.0, 10.0, 1.0)
b = st.sidebar.slider("Intercept (b)", -20.0, 20.0, 0.0)

learning_rate = st.sidebar.slider("Learning Rate", 0.001, 0.1, 0.01)
iterations = st.sidebar.slider("Iterations", 10, 200, 50)

add_outliers = st.sidebar.checkbox("Add Outliers")

# -----------------------------
# Generate Data
# -----------------------------
np.random.seed(42)
X = np.linspace(0, 10, n_points)
y = 3 * X + 5 + np.random.randn(n_points) * noise

# Add outliers
if add_outliers:
    X[:5] = X[:5]
    y[:5] = y[:5] + 50

# -----------------------------
# Prediction Function
# -----------------------------
def predict(X, m, b):
    return m * X + b

# -----------------------------
# MSE Function
# -----------------------------
def compute_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# -----------------------------
# Plot Data + Line
# -----------------------------
st.subheader("📌 Data & Line Fit")

y_pred = predict(X, m, b)
mse = compute_mse(y, y_pred)

fig, ax = plt.subplots()
ax.scatter(X, y, label="Data")
ax.plot(X, y_pred, color="red", label="Line")

# Residuals
for i in range(len(X)):
    ax.plot([X[i], X[i]], [y[i], y_pred[i]], color="gray", linestyle="--")

ax.set_title(f"MSE = {mse:.2f}")
ax.legend()

st.pyplot(fig)

st.write("👉 Try changing slope & intercept to see how line fits data.")

# -----------------------------
# Gradient Descent
# -----------------------------
st.subheader("⚙️ Gradient Descent")

def gradient_descent(X, y, lr, iters):
    m = 0
    b = 0

    m_list = []
    b_list = []
    loss_list = []

    n = len(X)

    for _ in range(iters):
        y_pred = m * X + b

        dm = (-2/n) * np.sum(X * (y - y_pred))
        db = (-2/n) * np.sum(y - y_pred)

        m = m - lr * dm
        b = b - lr * db

        loss = compute_mse(y, y_pred)

        m_list.append(m)
        b_list.append(b)
        loss_list.append(loss)

    return m, b, m_list, b_list, loss_list

run_gd = st.button("Run Gradient Descent")

if run_gd:
    m_final, b_final, m_list, b_list, loss_list = gradient_descent(X, y, learning_rate, iterations)

    st.write(f"Final m: {m_final:.2f}, Final b: {b_final:.2f}")

    # Plot final fit
    fig2, ax2 = plt.subplots()
    ax2.scatter(X, y)
    ax2.plot(X, m_final * X + b_final, color="green")
    ax2.set_title("Final Fitted Line")

    st.pyplot(fig2)

    # Loss curve
    st.subheader("📉 Loss vs Iterations")
    fig3, ax3 = plt.subplots()
    ax3.plot(loss_list)
    ax3.set_xlabel("Iterations")
    ax3.set_ylabel("Loss")
    ax3.set_title("Convergence")

    st.pyplot(fig3)

# -----------------------------
# Learning Rate Experiment
# -----------------------------
st.subheader("🚀 Learning Rate Comparison")

if st.button("Compare Learning Rates"):
    lr_list = [0.001, 0.01, 0.1]

    fig4, ax4 = plt.subplots()

    for lr in lr_list:
        _, _, _, _, loss_list = gradient_descent(X, y, lr, 50)
        ax4.plot(loss_list, label=f"lr={lr}")

    ax4.legend()
    ax4.set_title("Learning Rate Effect")

    st.pyplot(fig4)