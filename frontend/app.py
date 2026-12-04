
import requests
import streamlit as st

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# =====================================
# 2. PAGE TITLE
# =====================================

st.title("🎬 Personalized Movie Recommendations")

st.write(
    "Discover movies recommended using "
    "Two-Tower Neural Networks, FAISS and XGBoost."
)

st.divider()

# =====================================
# 3. USER INPUT
# =====================================

st.subheader("Find Your Recommendations")

user_id = st.number_input(
    "Enter User ID",
    min_value=0,
    max_value=6039,
    value=0,
    step=1
)

top_k = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=20,
    value=10
)

# =====================================
# 4. RECOMMENDATION BUTTON
# =====================================

if st.button("Get Recommendations", type="primary"):

    api_url = f"http://127.0.0.1:8000/recommend/{user_id}"

    try:
        with st.spinner("Finding your movies..."):

            response = requests.get(
                api_url,
                params={"top_k": top_k},
                timeout=30
            )

            response.raise_for_status()

            data = response.json()

        recommendations = data["recommendations"]

        st.success(
            f"Found {len(recommendations)} recommendations!"
        )

        if not recommendations:
            st.info("No recommendations found for this user.")

        else:
            st.subheader("Your Recommended Movies")

            for rank, movie in enumerate(recommendations, start=1):

                with st.container(border=True):

                    col1, col2 = st.columns([1, 5])

                    with col1:
                        st.metric("Rank", rank)

                    with col2:
                        st.markdown(f"### {movie['title']}")

                        st.write(
                            f"**Genres:** {movie['genres']}"
                        )

                        st.write(
                            f"**Ranking Score:** "
                            f"{movie['ranking_score']}"
                        )

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please start the API server first."
        )

    except requests.exceptions.RequestException as error:

        st.error(f"API request failed: {error}")

    except (KeyError, ValueError):

        st.error("The API returned an unexpected response.")
