import streamlit as st

from src.predict import predict_sentiment

st.set_page_config(page_title="Bangla Sentiment Analyzer", page_icon="💬")

st.title("💬 Bangla Sentiment Analyzer")
st.markdown(
    "বাংলা বাক্য বা রিভিউ লিখুন — মডেল বলবে এটা **positive** না **negative**।"
)

text = st.text_area(
    "বাংলা টেক্সট:",
    height=150,
    placeholder="যেমন: এই ছবিটা দেখে খুব ভালো লাগলো",
)

if st.button("বিশ্লেষণ করো", type="primary"):
    if not text.strip():
        st.warning("অনুগ্রহ করে বাংলা টেক্সট দিন।")
    else:
        try:
            result = predict_sentiment(text)
        except ValueError as e:
            st.error(str(e))
        else:
            emoji = "😊" if result["label"] == "positive" else "😞"
            st.success(
                f"**{result['label'].title()}** {emoji}  —  "
                f"confidence: {result['confidence']:.2f}"
            )
            st.progress(result["probabilities"]["positive"], text="Positive")
            with st.expander("বিস্তারিত"):
                st.json(result["probabilities"])

st.divider()
st.caption(
    "Model: SGDClassifier (log_loss) on TF-IDF char n-grams · "
    "Trained on ~7,000 Bangla sentences · Accuracy ≈ 81.6%"
)
