import hashlib
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modules.sample_datasets import get_iris_dataframe


def _load_data(source, uploaded_file):
    if source == "Built-in iris data":
        return get_iris_dataframe()
    if uploaded_file is None:
        return None
    try:
        return pd.read_csv(uploaded_file)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read this CSV. Check that it is a valid, comma-separated text file. Details: {exc}")
        return None


def render():
    st.title("Deep Learning Lab")
    st.write(
        "Train a small multilayer perceptron (MLP) classifier, inspect its learning curve, "
        "and try a prediction. The lab uses scikit-learn so it runs with the project's existing dependencies."
    )
    st.info("This hands-on lab demonstrates a fully connected neural network on numeric data. It is not a GPU, CNN, or language-model training environment.")

    source = st.radio(
        "Dataset source",
        ["Built-in iris data", "Upload CSV"],
        horizontal=True,
        key="dl_lab_source",
    )
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], key="dl_lab_upload") if source == "Upload CSV" else None
    df = _load_data(source, uploaded_file)
    if df is None:
        if source == "Upload CSV" and uploaded_file is None:
            st.info("Upload a CSV containing numeric feature columns and a class column to begin.")
        return
    if df.empty or len(df.columns) < 2:
        st.error("The dataset must contain rows, at least one feature column, and a target column.")
        return

    st.subheader("Dataset")
    st.dataframe(df.head(10), use_container_width=True)
    target_options = df.columns.tolist()
    default_target = "species" if "species" in target_options else target_options[-1]
    target = st.selectbox("Class / target column", target_options, index=target_options.index(default_target), key="dl_lab_target")
    numeric_features = [
        column for column in df.select_dtypes(include=np.number).columns.tolist()
        if column != target
    ]
    features = st.multiselect(
        "Numeric input features",
        numeric_features,
        default=numeric_features[: min(4, len(numeric_features))],
        key="dl_lab_features",
    )
    if not features:
        st.warning("Choose at least one numeric input feature.")
        return

    st.subheader("Configure the network")
    layer_col1, layer_col2 = st.columns(2)
    layer_count = layer_col1.selectbox("Hidden layers", [1, 2], key="dl_lab_layer_count")
    layer_width = layer_col2.slider("Neurons in each hidden layer", 4, 64, 16, 4, key="dl_lab_layer_width")
    activation = st.selectbox("Hidden-layer activation", ["relu", "tanh", "logistic"], key="dl_lab_activation")
    epochs = st.slider("Maximum training epochs", 100, 1000, 300, 100, key="dl_lab_epochs")
    hidden_layers = (layer_width,) * layer_count

    data_signature = hashlib.sha256(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()
    ).hexdigest()
    settings = {
        "signature": data_signature,
        "target": target,
        "features": features,
        "hidden_layers": hidden_layers,
        "activation": activation,
        "epochs": epochs,
    }

    if st.button("Train neural network", type="primary", key="dl_lab_train"):
        work = df[features + [target]].dropna().copy()
        if len(work) < 10:
            st.error("At least ten complete rows are needed for a train/test split.")
            return
        if work[target].nunique() < 2:
            st.error("The target must contain at least two classes.")
            return

        X = work[features]
        y = work[target]
        class_counts = y.value_counts()
        stratify = y if class_counts.min() >= 2 else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.25,
                random_state=42,
                stratify=stratify,
            )
            if y_train.nunique() < 2:
                raise ValueError("The training split contains only one class. Provide more examples for each class.")

            model = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=hidden_layers,
                    activation=activation,
                    max_iter=epochs,
                    early_stopping=len(X_train) >= 50,
                    random_state=42,
                ),
            )
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            st.session_state.dl_lab_result = {
                "settings": settings,
                "model": model,
                "accuracy": accuracy_score(y_test, predictions),
                "confusion_matrix": confusion_matrix(y_test, predictions, labels=model.classes_),
                "classes": model.classes_,
                "loss_curve": model.named_steps["mlpclassifier"].loss_curve_,
                "converged": not any(
                    issubclass(item.category, ConvergenceWarning) for item in caught_warnings
                ),
                "test_rows": len(X_test),
            }
        except (ValueError, TypeError, FloatingPointError) as exc:
            st.error(f"Neural-network training failed: {exc}")
            return

    result = st.session_state.get("dl_lab_result")
    if not result:
        return
    if result["settings"] != settings:
        st.info("Dataset or network settings changed. Train the model again to refresh the results.")
        return

    st.subheader("Held-out evaluation")
    st.metric("Test accuracy", f"{result['accuracy']:.1%}")
    st.caption(f"Accuracy is measured on {result['test_rows']} held-out examples; it may vary with the dataset and split.")
    if result["converged"]:
        st.success("Training reached its stopping condition.")
    else:
        st.warning("Training reached the maximum epoch count before convergence. Try more epochs or a simpler network.")

    loss_figure = go.Figure()
    loss_figure.add_trace(
        go.Scatter(
            x=list(range(1, len(result["loss_curve"]) + 1)),
            y=result["loss_curve"],
            mode="lines",
            name="Training loss",
        )
    )
    loss_figure.update_layout(
        title="Training loss by epoch",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        height=380,
    )
    st.plotly_chart(loss_figure, use_container_width=True)
    st.caption("A decreasing training loss alone does not establish good generalization; check the held-out evaluation too.")

    st.write("**Confusion matrix** — rows are actual classes; columns are predicted classes.")
    st.dataframe(
        pd.DataFrame(
            result["confusion_matrix"],
            index=result["classes"],
            columns=result["classes"],
        ),
        use_container_width=True,
    )

    st.subheader("Try a prediction")
    input_values = {}
    columns = st.columns(min(3, len(features)))
    for index, feature in enumerate(features):
        with columns[index % len(columns)]:
            input_values[feature] = st.number_input(
                feature,
                value=float(df[feature].mean()),
                key=f"dl_lab_predict_{feature}",
            )
    if st.button("Predict class", key="dl_lab_predict_button"):
        prediction = result["model"].predict(pd.DataFrame([input_values], columns=features))[0]
        st.info(f"Predicted **{target}**: **{prediction}**")
