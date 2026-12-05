import html
import streamlit as st
import torch
from difflib import SequenceMatcher
from transformers import T5ForConditionalGeneration, T5Tokenizer

MODEL_REPO = "Priyanshii123/paraphrase-t5"
MAX_LENGTH = 128

STOPWORDS = {"the", "a", "an", "of", "on", "in", "at", "to", "is", "are", "was",
             "were", "and", "or", "for", "with", "by", "over", "from", "as", "it"}

st.set_page_config(
    page_title="Paraphrase Generator",
    page_icon="🔁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6366F1, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        color: #6B7280;
        font-size: 1.05rem;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .paraphrase-card {
        background: #F9FAFB;
        color: #111827;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #6366F1;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        font-size: 1.02rem;
        line-height: 1.5;
    }
    .original-card {
        background: #EEF2FF;
        color: #111827;
        border: 1px solid #C7D2FE;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1.2rem;
        font-size: 1.05rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6366F1, #8B5CF6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton>button:hover {
        opacity: 0.9;
    }
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "The quick brown fox jumps over the lazy dog.",
    "She enjoys reading books on rainy afternoons.",
    "Climate change is one of the most pressing issues of our time.",
    "The company announced record profits this quarter.",
]


@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = T5Tokenizer.from_pretrained(MODEL_REPO)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_REPO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def content_words(s):
    words = [w.strip(".,!?;:\"'").lower() for w in s.split()]
    return [w for w in words if w and w not in STOPWORDS]


def order_sim(a, b):
    return SequenceMatcher(None, content_words(a), content_words(b)).ratio()


def overlap(src, hyp):
    s, h = set(content_words(src)), set(content_words(hyp))
    return len(s & h) / max(len(s), 1)


def length_ok(src, hyp):
    ratio = len(hyp.split()) / max(len(src.split()), 1)
    return 0.7 <= ratio <= 1.4


def model_score(src, hyp, model, tokenizer, device):
    enc = tokenizer("paraphrase: " + src, return_tensors="pt",
                    truncation=True, max_length=MAX_LENGTH).to(device)
    labels = tokenizer(hyp, return_tensors="pt", truncation=True,
                       max_length=MAX_LENGTH).input_ids.to(device)
    with torch.no_grad():
        loss = model(**enc, labels=labels).loss.item()
    return -loss


def generate_paraphrase(input_text, model, tokenizer, device,
                        max_outputs=3, max_order_sim=0.9,
                        min_overlap=0.6, diversity=0.85):
    inputs = tokenizer("paraphrase: " + input_text, return_tensors="pt",
                       truncation=True, max_length=MAX_LENGTH).to(device)

    raw = set()

    with torch.no_grad():
        out = model.generate(**inputs, max_length=MAX_LENGTH, num_beams=10,
                             num_return_sequences=10, no_repeat_ngram_size=2,
                             early_stopping=True)
    raw.update(tokenizer.decode(o, skip_special_tokens=True).strip() for o in out)

    for temp in (0.7, 0.8, 0.9):
        with torch.no_grad():
            out = model.generate(**inputs, max_length=MAX_LENGTH, do_sample=True,
                                 top_k=0, top_p=0.9, temperature=temp,
                                 num_return_sequences=15, no_repeat_ngram_size=2)
        raw.update(tokenizer.decode(o, skip_special_tokens=True).strip() for o in out)

    good = [r for r in raw
            if order_sim(input_text, r) < max_order_sim
            and overlap(input_text, r) >= min_overlap
            and length_ok(input_text, r)]

    good.sort(key=lambda r: -model_score(input_text, r, model, tokenizer, device))

    final = []
    for r in good:
        if all(order_sim(r, f) < diversity for f in final):
            final.append(r)
        if len(final) == max_outputs:
            break
    return final


if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "results" not in st.session_state:
    st.session_state.results = None
if "original" not in st.session_state:
    st.session_state.original = ""

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    num_paraphrases = st.slider("Number of Paraphrases", 1, 5, 3)
    max_sim = st.slider(
        "Max similarity to original", 0.5, 0.95, 0.9, 0.05,
        help="Lower = outputs must differ more from your sentence. "
             "If you get too few results, increase it.",
    )

    st.markdown("---")
    st.markdown("### 💡 Example Sentences")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state.input_text = ex
            st.session_state.results = None

    st.markdown("---")
    st.caption("Fine-tuned T5 model for English paraphrase generation.")

st.markdown('<p class="main-header">🔁 Paraphrase Generator</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Generate natural paraphrases for your sentences using a fine-tuned T5 model.</p>', unsafe_allow_html=True)

with st.spinner("Loading model... (First load may take a moment)"):
    model, tokenizer, device = load_model()

left, right = st.columns([3, 1])

with left:
    input_sentence = st.text_area(
        "Enter Your Sentence",
        value=st.session_state.input_text,
        placeholder="e.g. The quick brown fox jumps over the lazy dog.",
        height=120,
        label_visibility="collapsed",
    )
with right:
    st.write("")
    st.write("")
    generate_clicked = st.button("✨ Generate", use_container_width=True)
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state.input_text = ""
    st.session_state.results = None
    st.session_state.original = ""
    st.rerun()

if generate_clicked:
    if not input_sentence.strip():
        st.warning("Please enter a sentence or select an example to begin.")
    else:
        with st.spinner("Generating paraphrases..."):
            st.session_state.results = generate_paraphrase(
                input_sentence.strip(), model, tokenizer, device,
                max_outputs=num_paraphrases,
                max_order_sim=max_sim,
            )
        st.session_state.input_text = input_sentence
        st.session_state.original = input_sentence.strip()

if st.session_state.results is not None and st.session_state.original:
    st.markdown("### Results")
    st.markdown(
        f'<div class="original-card">📌 <b>Original:</b> {html.escape(st.session_state.original)}</div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.results:
        st.info("No good paraphrase found for this sentence. Try a longer sentence, "
                "or increase 'Max similarity to original' in the sidebar.")
    else:
        cols = st.columns(2)
        for i, para in enumerate(st.session_state.results, 1):
            with cols[(i - 1) % 2]:
                st.markdown(
                    f'<div class="paraphrase-card"><b>#{i}</b><br>{html.escape(para)}</div>',
                    unsafe_allow_html=True,
                )
        if len(st.session_state.results) < num_paraphrases:
            st.caption(f"Only {len(st.session_state.results)} good paraphrase(s) found for this sentence.")
else:
    st.info("Enter a sentence above or select an example from the sidebar, then click **Generate** to begin.")
