import streamlit as st
from transformers import pipeline

st.title("Next Word Prediction (Multiple Sentences)")


@st.cache_resource
def load_model():
  return pipeline("text-generation", model="distilgpt2")


predictor = load_model()

text = st.text_area(
    "Enter 2-3 sentences here:",
    "I woke up early today and went for a walk. The weather was cool and",
)

if st.button("Predict Next Words"):
  if text.strip():
    results = predictor(text.strip(), max_new_tokens=4, num_return_sequences=3)
    st.subheader("Next Word Suggestions:")
    for i, res in enumerate(results, 1):
      new_words = res["generated_text"][len(text.strip()) :].strip()
      st.write(f"{i}. **{new_words}**")
  else:
    st.warning("Please enter some text first!")