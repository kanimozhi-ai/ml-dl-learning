import streamlit as st


ARCHITECTURES = {
    "Multilayer Perceptron (MLP)": {
        "data": "Fixed-size feature vectors and tabular data",
        "structure": "Fully connected layers; each unit in a layer receives outputs from the previous layer.",
        "intuition": "Repeatedly transform a feature vector to learn nonlinear relationships.",
        "example": "Classifying flowers from numeric measurements.",
        "strengths": "A clear starting point for dense, fixed-size inputs; easy to vary layer width and depth.",
        "limitations": "Does not inherently exploit spatial or sequential structure; parameter counts can grow quickly.",
    },
    "Convolutional Neural Network (CNN)": {
        "data": "Images and other grid-like signals",
        "structure": "Convolution filters detect local patterns, often followed by nonlinearities and pooling or strided layers.",
        "intuition": "Reuse the same small filters across an image to detect patterns regardless of their location.",
        "example": "Recognizing objects in photographs or classifying image patches.",
        "strengths": "Uses local structure and parameter sharing, making it effective for many visual tasks.",
        "limitations": "Needs representative data; a model can be sensitive to shifts or conditions not covered in training.",
    },
    "Recurrent Neural Network (RNN)": {
        "data": "Ordered sequences such as text, sensor readings, or time series",
        "structure": "A recurrent state carries information from earlier sequence steps to later steps.",
        "intuition": "Process a sequence one element at a time while maintaining a changing summary of prior elements.",
        "example": "Modeling a short sensor sequence to predict its next value.",
        "strengths": "Naturally represents sequential processing and can accept variable-length sequences.",
        "limitations": "Basic RNNs can struggle to learn long-range relationships and process sequence steps in parallel.",
    },
    "LSTM and GRU": {
        "data": "Sequences where useful information may span many time steps",
        "structure": "Gated recurrent units regulate what information is retained, updated, or exposed.",
        "intuition": "Learn when to keep an earlier signal and when to replace it with more recent information.",
        "example": "Forecasting from historical measurements where older observations may still matter.",
        "strengths": "Gates can help preserve information over longer sequences than a basic RNN.",
        "limitations": "Sequential computation can be slower to parallelize than attention-based models.",
    },
    "Transformer": {
        "data": "Text, code, images, and other data represented as tokens or patches",
        "structure": "Attention layers compare elements in a sequence and combine information using learned weights.",
        "intuition": "Let each element use context from other elements to build a contextual representation.",
        "example": "Language models use attention to relate words across a passage when generating or interpreting text.",
        "strengths": "Attention supports parallel processing during training and models long-range context.",
        "limitations": "Attention can require substantial memory and compute for long inputs; outputs may be incorrect or biased.",
    },
    "Autoencoder": {
        "data": "Inputs for representation learning, compression, or reconstruction",
        "structure": "An encoder maps input to a compact representation; a decoder reconstructs the input.",
        "intuition": "Learn a compact code that retains information needed to reconstruct the example.",
        "example": "Compressing sensor features and measuring reconstruction error to flag unusual records for review.",
        "strengths": "Learns representations without requiring a class label for every example.",
        "limitations": "A reconstruction error is not automatically a reliable anomaly score; results depend on data and design.",
    },
    "Generative Adversarial Network (GAN)": {
        "data": "Generating data resembling examples in a training collection",
        "structure": "A generator creates samples while a discriminator learns to distinguish generated from real samples.",
        "intuition": "Two models improve in opposition: one generates plausible samples, the other critiques them.",
        "example": "Research demonstrations of generating synthetic image-like samples.",
        "strengths": "Can produce detailed synthetic samples when training is successful.",
        "limitations": "Training can be unstable and generated content can reproduce or amplify biases in source data.",
    },
}


def render():
    st.title("Deep Learning Architectures")
    st.write("Compare common neural-network designs and the kinds of data patterns they are built to represent.")

    selected = st.selectbox("Architecture", list(ARCHITECTURES.keys()), key="dl_architecture")
    details = ARCHITECTURES[selected]
    st.subheader(selected)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Typical data")
            st.write(details["data"])
            st.markdown("#### Structure")
            st.write(details["structure"])
            st.markdown("#### Intuition")
            st.write(details["intuition"])
    with right:
        with st.container(border=True):
            st.markdown("#### Example")
            st.write(details["example"])
            st.markdown("#### Strengths")
            st.write(details["strengths"])
            st.markdown("#### Limitations")
            st.write(details["limitations"])

    st.divider()
    st.subheader("Compare architectures")
    comparison = {
        "Architecture": list(ARCHITECTURES),
        "Typical data": [details["data"] for details in ARCHITECTURES.values()],
    }
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption("Architecture choice depends on the data, task, available compute, and evaluation results—not on novelty alone.")
