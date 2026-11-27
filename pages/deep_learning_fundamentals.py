import streamlit as st


TOPICS = {
    "1. What is Deep Learning?": {
        "summary": "Deep Learning (DL) is a branch of Machine Learning that learns patterns using neural networks with multiple layers. These layers can build increasingly useful representations from data, reducing the need to manually design every feature.",
        "example": "An image model may learn simple edges in early layers, combine them into shapes in later layers, and use those shapes to recognize an object.",
        "terms": {
            "Neural network": "A model made of connected units that transform inputs into outputs.",
            "Layer": "A group of units that processes information at one stage of a network.",
            "Representation": "A learned description of data that can make a task easier for later layers.",
        },
        "takeaway": "Deep Learning is part of ML; its layered neural networks can learn useful features directly from data.",
    },
    "2. Neurons and network layers": {
        "summary": "An artificial neuron combines its inputs using weights, adds a bias, and applies an activation function. A network connects many such units in input, hidden, and output layers.",
        "example": "A classifier for three flower species can take flower measurements as inputs, process them through hidden layers, and produce one score for each species.",
        "terms": {
            "Weight": "A learned value that controls the influence of an input.",
            "Bias": "A learned offset added to a neuron's weighted input.",
            "Hidden layer": "A layer between the network's input and output.",
            "Logit": "A raw output score, often converted into probabilities for classification.",
        },
        "takeaway": "Weights and biases are learned parameters; the architecture describes how the units are connected.",
    },
    "3. Activation functions": {
        "summary": "Activation functions introduce nonlinearity. Without nonlinear activations, stacking layers would still behave like one linear transformation and would not capture many complex patterns.",
        "example": "ReLU returns zero for negative inputs and the input itself for positive values. It is a common hidden-layer activation; sigmoid and softmax are often used to interpret classification outputs.",
        "terms": {
            "ReLU": "The function max(0, x), commonly used in hidden layers.",
            "Sigmoid": "Maps a real-valued input to a value between zero and one.",
            "Softmax": "Converts a vector of class scores into values that sum to one.",
            "Tanh": "Maps a real-valued input to a value between -1 and 1.",
        },
        "takeaway": "The activation should fit the layer's role; hidden-layer and output-layer choices are not interchangeable.",
    },
    "4. Forward pass, loss, and backpropagation": {
        "summary": "A forward pass sends inputs through the network to produce a prediction. A loss function measures how far predictions are from training targets. Backpropagation computes how each parameter contributed to that loss so the optimizer can update it.",
        "example": "For a flower classification example, the forward pass produces class scores, cross-entropy measures the mismatch with the known species, and backpropagation computes gradients for the network's parameters.",
        "terms": {
            "Forward pass": "Computing a network's output from its input and current parameters.",
            "Loss": "A numerical measure of prediction error used during training.",
            "Gradient": "The direction and rate at which a parameter changes the loss.",
            "Backpropagation": "Efficiently computing gradients through the layers using the chain rule.",
        },
        "takeaway": "Backpropagation computes gradients; an optimizer uses those gradients to update parameters.",
    },
    "5. Optimizers and the training loop": {
        "summary": "Training repeats a cycle: make predictions, calculate loss, compute gradients, and update parameters. Stochastic gradient descent and Adam are common optimizers. Learning rate, batch size, and number of epochs affect how training proceeds.",
        "example": "With mini-batches, the model updates its parameters after processing a subset of training examples rather than the entire dataset at once.",
        "terms": {
            "Epoch": "One pass through the training dataset.",
            "Batch": "A group of training examples processed together.",
            "Learning rate": "A setting that controls the size of optimizer updates.",
            "Optimizer": "The method that uses gradients to update parameters.",
        },
        "takeaway": "A learning rate that is too high can make training unstable; one that is too low can make it slow.",
    },
    "6. Generalization and regularization": {
        "summary": "A deep network can fit its training examples very closely and still perform poorly on new data. Validation data helps detect this overfitting. Regularization methods such as weight decay, dropout, and data augmentation can help, but should be evaluated rather than assumed to work.",
        "example": "If training accuracy keeps rising while validation accuracy stalls or falls, the model may be memorizing training-specific details.",
        "terms": {
            "Overfitting": "Learning patterns specific to training data that do not generalize well.",
            "Validation set": "Data used to compare settings during development, separate from final test data.",
            "Dropout": "A training technique that temporarily disables selected units.",
            "Data augmentation": "Creating label-preserving variations of training examples.",
        },
        "takeaway": "Keep the test set for final evaluation; use training and validation data to develop the model.",
    },
    "7. Data, compute, and responsible use": {
        "summary": "Deep learning often benefits from many representative examples and substantial compute, though small networks can be useful for learning and modest tasks. Data quality, privacy, bias, energy use, reliability, and human oversight remain important.",
        "example": "An image model trained mostly on one lighting condition may fail in another. Representative evaluation should reflect the conditions in which the system will actually be used.",
        "terms": {
            "GPU": "A processor commonly used to speed up the many parallel calculations in neural networks.",
            "Transfer learning": "Reusing a model trained on one task or dataset as a starting point for another.",
            "Distribution shift": "A difference between development data and the data encountered in use.",
        },
        "takeaway": "More layers or data do not guarantee a better or safer system; evaluate on representative data and monitor use.",
    },
}


def render():
    st.title("Deep Learning Fundamentals")
    st.write(
        "A guided introduction to neural networks, how they learn, and what to consider "
        "when building and evaluating deep-learning models."
    )
    st.info("**Learning goal:** Explain a neural network's layers and training loop, and recognize common ways to evaluate and improve generalization.")

    topic = st.selectbox("Learning path", list(TOPICS.keys()), key="dl_fundamentals_topic")
    lesson = TOPICS[topic]
    st.subheader(topic.split(". ", 1)[1])
    st.write(lesson["summary"])

    with st.container(border=True):
        st.markdown("#### A practical example")
        st.write(lesson["example"])

    st.markdown("#### Key terms")
    for term, definition in lesson["terms"].items():
        st.markdown(f"- **{term}:** {definition}")

    st.success(f"**Remember:** {lesson['takeaway']}")

    st.divider()
    st.subheader("The neural-network training loop")
    st.markdown(
        "Training examples → **forward pass** → predictions → **loss** → "
        "**backpropagation** (gradients) → **optimizer update** → repeat"
    )
    st.caption("Training adjusts the model using training data. Validation data helps guide choices; a separate test set estimates final performance.")
