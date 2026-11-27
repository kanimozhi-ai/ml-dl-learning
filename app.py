import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Machine Learning & Deep Learning Hub", page_icon="🧠", layout="wide")

css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Home"

st.sidebar.title("🧠 ML & DL Learning Hub")
st.sidebar.caption("Learn • Practice • Assess")

pages = [
    "Home",
    "ML Fundamentals",
    "ML Algorithms",
    "Interactive Visualizations",
    "Practical ML Lab",
    "Deep Learning Fundamentals",
    "DL Architectures",
    "DL Visualizations",
    "Deep Learning Lab",
    "Quiz & Assessment",
]
if st.session_state.page not in pages:
    st.session_state.page = "Home"
if st.session_state.get("navigation_selection") not in pages:
    st.session_state.navigation_selection = st.session_state.page


def navigate_from_sidebar():
    st.session_state.page = st.session_state.navigation_selection


st.sidebar.radio(
    "Navigation",
    pages,
    key="navigation_selection",
    on_change=navigate_from_sidebar,
)

from pages import (
    algorithms,
    deep_learning_architectures,
    deep_learning_fundamentals,
    deep_learning_lab,
    deep_learning_visualizations,
    fundamentals,
    practical_lab,
    quiz,
    visualizations,
)


def navigate_to(page):
    st.session_state.page = page
    st.session_state.navigation_selection = page


if st.session_state.page == "Home":
    st.markdown(
        '<div class="home-hero"><h1>Machine Learning &amp; Deep Learning Hub</h1>'
        '<p><b>Welcome, students!</b> Build foundations in machine learning and deep learning, '
        'explore how models work, and practice with interactive demos and real datasets.</p></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Learning Paths", "2")
    c2.metric("ML Algorithms Explained", "12")
    c3.metric("Quiz Questions", str(len(quiz.QUESTIONS)))

    st.subheader("Explore both learning paths")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="info-card"><h3>🔵 Machine Learning</h3><p>Learn how algorithms find patterns in data for prediction, grouping, and decisions.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="info-card"><h3>🟣 Deep Learning</h3><p>Explore multilayer neural networks, training with backpropagation, and modern architectures.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="info-card"><h3>🟢 Learn by doing</h3><p>Experiment with visualizations, train models in interactive labs, and check your understanding with quizzes.</p></div>', unsafe_allow_html=True)

    st.subheader("Topics covered")
    st.write(
        "ML: supervised and unsupervised learning · regression · classification · clustering · "
        "reinforcement learning · evaluation · data preparation\n\n"
        "DL: neurons · activation and loss functions · backpropagation · optimization · "
        "CNNs · RNNs · Transformers · regularization · responsible use"
    )

    st.subheader("Learning Roadmap")
    st.markdown(
        "1. Learn the foundations of ML, then see how deep learning fits within AI and ML.\n"
        "2. Compare ML algorithms and neural-network architectures.\n"
        "3. Explore both sets of visual demos and train models in the labs.\n"
        "4. Finish with the combined quiz and review any missed answers."
    )

    st.subheader("Quick Navigation")
    b1, b2, b3, b4 = st.columns(4)
    b1.button("Learn Fundamentals", use_container_width=True, on_click=navigate_to, args=("ML Fundamentals",))
    b2.button("Start Deep Learning", use_container_width=True, on_click=navigate_to, args=("Deep Learning Fundamentals",))
    b3.button("Explore DL Architectures", use_container_width=True, on_click=navigate_to, args=("DL Architectures",))
    b4.button("Take Quiz", use_container_width=True, on_click=navigate_to, args=("Quiz & Assessment",))

elif st.session_state.page == "ML Fundamentals": fundamentals.render()
elif st.session_state.page == "ML Algorithms": algorithms.render()
elif st.session_state.page == "Interactive Visualizations": visualizations.render()
elif st.session_state.page == "Practical ML Lab": practical_lab.render()
elif st.session_state.page == "Deep Learning Fundamentals": deep_learning_fundamentals.render()
elif st.session_state.page == "DL Architectures": deep_learning_architectures.render()
elif st.session_state.page == "DL Visualizations": deep_learning_visualizations.render()
elif st.session_state.page == "Deep Learning Lab": deep_learning_lab.render()
elif st.session_state.page == "Quiz & Assessment": quiz.render()
