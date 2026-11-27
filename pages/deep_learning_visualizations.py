import numpy as np
import plotly.graph_objects as go
import streamlit as st


def _activate(values, activation):
    if activation == "ReLU":
        return np.maximum(0, values)
    if activation == "Sigmoid":
        return 1 / (1 + np.exp(-np.clip(values, -60, 60)))
    if activation == "Tanh":
        return np.tanh(values)
    return values


def render():
    st.title("Deep Learning Visualizations")
    st.write("Adjust a single artificial neuron and see how its inputs, weights, bias, and activation determine its output.")

    activation = st.selectbox("Activation function", ["ReLU", "Sigmoid", "Tanh", "Linear"], key="dl_viz_activation")
    st.latex(r"z = w_1x_1 + w_2x_2 + b \qquad \text{output} = f(z)")

    controls = st.columns(3)
    x1 = controls[0].slider("Input x₁", -3.0, 3.0, 1.0, 0.1, key="dl_viz_x1")
    x2 = controls[1].slider("Input x₂", -3.0, 3.0, 0.5, 0.1, key="dl_viz_x2")
    w1 = controls[2].slider("Weight w₁", -2.0, 2.0, 1.0, 0.1, key="dl_viz_w1")
    controls = st.columns(3)
    w2 = controls[0].slider("Weight w₂", -2.0, 2.0, -0.5, 0.1, key="dl_viz_w2")
    bias = controls[1].slider("Bias b", -3.0, 3.0, 0.0, 0.1, key="dl_viz_bias")

    z = w1 * x1 + w2 * x2 + bias
    output = float(_activate(np.array([z]), activation)[0])
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Weighted input z", f"{z:.3f}")
    metric2.metric(f"{activation} output", f"{output:.3f}")
    metric3.metric("Number of trainable parameters", "3", help="Two input weights and one bias.")

    input_range = np.linspace(-6, 6, 400)
    activation_values = _activate(input_range, activation)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=input_range, y=activation_values, mode="lines", name=activation))
    figure.add_trace(
        go.Scatter(x=[z], y=[output], mode="markers", marker={"size": 12}, name="Current neuron output")
    )
    figure.update_layout(
        title=f"{activation} activation",
        xaxis_title="Weighted input z",
        yaxis_title="Neuron output f(z)",
        height=400,
    )
    st.plotly_chart(figure, use_container_width=True)

    st.info(
        "A real network connects many neurons across layers. During training, "
        "backpropagation computes how weights and biases should change to reduce a loss."
    )
