"""
faq_chtbot.py
================
A simple FAQ Chatbot with:
  - A small FAQ knowledge base (question/answer pairs) about a sample topic
    (a fictional online store "TechMart") — easy to replace with your own data.
  - NLP preprocessing using NLTK (tokenization, stopword removal, lemmatization).
  - Intent / question matching using TF-IDF vectorization + cosine similarity
    (scikit-learn).
  - A minimal built-in chat UI served on localhost via Flask (single file,
    no external template files needed).

Run:
    python faq_chtbot.py

Then open in your browser:
    http://127.0.0.1:5050

Dependencies:
    pip install flask nltk scikit-learn
"""

import re
import sys
from flask import Flask, request, jsonify, render_template_string

# ---------------------------------------------------------------------------
# 1. NLTK SETUP (auto-download required resources the first time it runs)
# ---------------------------------------------------------------------------
import nltk

REQUIRED_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]

for path, name in REQUIRED_NLTK_RESOURCES:
    try:
        nltk.data.find(path)
    except LookupError:
        try:
            nltk.download(name, quiet=True)
        except Exception as e:
            print(f"[WARN] Could not download NLTK resource '{name}': {e}")

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    from nltk.tokenize import word_tokenize
    word_tokenize("test")  # sanity check that punkt actually works
except LookupError:
    # Fallback simple tokenizer if punkt download failed (e.g. no internet)
    def word_tokenize(text):
        return re.findall(r"\b\w+\b", text)

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = set()

lemmatizer = WordNetLemmatizer()

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 2. FAQ KNOWLEDGE BASE
#    Replace / extend this list with your own product or topic FAQs.
# ---------------------------------------------------------------------------
FAQS = [
    {
        "question": "What are your business hours?",
        "answer": "We are open Monday to Saturday, 9 AM to 8 PM. We are closed on Sundays and public holidays."
    },
    {
        "question": "How can I track my order?",
        "answer": "You can track your order by logging into your account and visiting the 'My Orders' section, "
                   "or by using the tracking link sent to your email after shipping."
    },
    {
        "question": "What is your return policy?",
        "answer": "You can return most items within 30 days of delivery for a full refund, as long as the item "
                   "is unused and in its original packaging."
    },
    {
        "question": "How do I cancel my order?",
        "answer": "To cancel an order, go to 'My Orders', select the order you want to cancel, and click "
                   "'Cancel Order'. Orders that have already shipped cannot be cancelled."
    },
    {
        "question": "Do you offer international shipping?",
        "answer": "Yes, we ship to over 50 countries. Shipping costs and delivery times vary depending on the destination."
    },
    {
        "question": "What payment methods do you accept?",
        "answer": "We accept credit/debit cards, UPI, net banking, and popular digital wallets like Google Pay and PayPal."
    },
    {
        "question": "How do I reset my password?",
        "answer": "Click 'Forgot Password' on the login page, enter your registered email, and follow the "
                   "instructions sent to your inbox to reset your password."
    },
    {
        "question": "Is my payment information secure?",
        "answer": "Yes, all payments are processed through encrypted, PCI-DSS compliant payment gateways. We never "
                   "store your full card details on our servers."
    },
    {
        "question": "How can I contact customer support?",
        "answer": "You can reach our support team via live chat on our website, email at support@techmart.com, "
                   "or by calling our helpline at 1-800-555-0199."
    },
    {
        "question": "Do you have a mobile app?",
        "answer": "Yes! Our mobile app is available for free on both the Apple App Store and Google Play Store."
    },
    {
        "question": "Can I change my shipping address after placing an order?",
        "answer": "You can change your shipping address within 1 hour of placing the order by contacting customer "
                   "support, as long as the order hasn't been shipped yet."
    },
    {
        "question": "Do you offer discounts for students?",
        "answer": "Yes, students get a 10% discount on select categories. Verify your student status through our "
                   "partner portal to receive a discount code."
    },
    {
        "question": "What should I do if I receive a damaged product?",
        "answer": "Please contact customer support within 48 hours of delivery with photos of the damaged item, "
                   "and we will arrange a free replacement or refund."
    },
    {
        "question": "How long does delivery take?",
        "answer": "Standard delivery usually takes 3-5 business days within the country. Express delivery options "
                   "are available at checkout for 1-2 day delivery."
    },
    {
        "question": "Do you offer gift wrapping?",
        "answer": "Yes, gift wrapping is available for a small additional fee. You can select this option at checkout."
    },
]

# ---------------------------------------------------------------------------
# 3. TEXT PREPROCESSING (NLTK)
# ---------------------------------------------------------------------------
def preprocess(text: str) -> str:
    """
    Clean and normalize text:
      - lowercase
      - remove punctuation / non-alphanumeric characters
      - tokenize
      - remove stopwords
      - lemmatize each token
    Returns a single cleaned string (ready for TF-IDF vectorization).
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    cleaned_tokens = [
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in STOP_WORDS and len(tok) > 1
    ]
    return " ".join(cleaned_tokens)


# ---------------------------------------------------------------------------
# 4. FAQ MATCHER (TF-IDF + Cosine Similarity)
# ---------------------------------------------------------------------------
class FAQMatcher:
    def __init__(self, faqs, similarity_threshold: float = 0.25):
        self.faqs = faqs
        self.similarity_threshold = similarity_threshold

        self.raw_questions = [faq["question"] for faq in faqs]
        self.processed_questions = [preprocess(q) for q in self.raw_questions]

        # Fit TF-IDF vectorizer on the preprocessed FAQ questions
        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)

    def get_best_match(self, user_query: str):
        """
        Returns (answer, matched_question, similarity_score) for the best
        matching FAQ, or a fallback response if nothing scores above the
        similarity threshold.
        """
        cleaned_query = preprocess(user_query)

        if not cleaned_query:
            return (
                "Could you please rephrase your question with a few more words?",
                None,
                0.0,
            )

        query_vector = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vector, self.question_vectors).flatten()

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score >= self.similarity_threshold:
            matched_faq = self.faqs[best_idx]
            return matched_faq["answer"], matched_faq["question"], float(best_score)
        else:
            return (
                "I'm sorry, I couldn't find a good match for your question. "
                "Could you try rephrasing it, or contact support@techmart.com for further help?",
                None,
                float(best_score),
            )


matcher = FAQMatcher(FAQS, similarity_threshold=0.25)

# ---------------------------------------------------------------------------
# 5. FLASK APP + SIMPLE CHAT UI (single file, inline HTML/CSS/JS)
# ---------------------------------------------------------------------------
app = Flask(__name__)

CHAT_UI_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>FAQ Chatbot</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  * { box-sizing: border-box; }
  body {
    font-family: 'Segoe UI', Arial, sans-serif;
    background: linear-gradient(135deg, #667eea, #764ba2);
    display: flex;
    justify-content: center;
    align-items: center;
    height: 100vh;
    margin: 0;
  }
  .chat-container {
    width: 420px;
    max-width: 95vw;
    height: 620px;
    max-height: 95vh;
    background: #fff;
    border-radius: 16px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.25);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .chat-header {
    background: #4a3f8f;
    color: #fff;
    padding: 16px 20px;
    font-size: 18px;
    font-weight: 600;
  }
  .chat-header span {
    display: block;
    font-size: 12px;
    font-weight: 400;
    opacity: 0.85;
    margin-top: 2px;
  }
  .chat-window {
    flex: 1;
    padding: 16px;
    overflow-y: auto;
    background: #f4f5fb;
  }
  .msg {
    max-width: 80%;
    padding: 10px 14px;
    margin-bottom: 10px;
    border-radius: 14px;
    line-height: 1.4;
    font-size: 14px;
    white-space: pre-wrap;
  }
  .bot {
    background: #e6e6f7;
    color: #222;
    border-bottom-left-radius: 4px;
    margin-right: auto;
  }
  .user {
    background: #4a3f8f;
    color: #fff;
    border-bottom-right-radius: 4px;
    margin-left: auto;
  }
  .score {
    font-size: 11px;
    color: #888;
    margin-top: 2px;
  }
  .chat-input {
    display: flex;
    border-top: 1px solid #ddd;
    padding: 10px;
    background: #fff;
  }
  .chat-input input {
    flex: 1;
    padding: 10px 14px;
    border: 1px solid #ccc;
    border-radius: 20px;
    outline: none;
    font-size: 14px;
  }
  .chat-input button {
    margin-left: 8px;
    padding: 10px 18px;
    background: #4a3f8f;
    color: #fff;
    border: none;
    border-radius: 20px;
    cursor: pointer;
    font-size: 14px;
  }
  .chat-input button:hover { background: #3a3170; }
</style>
</head>
<body>

<div class="chat-container">
  <div class="chat-header">
    FAQ Chatbot
    <span>Ask me anything about orders, shipping, returns & more</span>
  </div>
  <div class="chat-window" id="chatWindow">
    <div class="msg bot">Hi! 👋 I'm your FAQ assistant. Ask me a question below.</div>
  </div>
  <div class="chat-input">
    <input type="text" id="userInput" placeholder="Type your question..." autocomplete="off">
    <button onclick="sendMessage()">Send</button>
  </div>
</div>

<script>
const chatWindow = document.getElementById('chatWindow');
const userInput = document.getElementById('userInput');

function appendMessage(text, sender, score) {
  const msg = document.createElement('div');
  msg.className = 'msg ' + sender;
  msg.textContent = text;
  chatWindow.appendChild(msg);

  if (sender === 'bot' && score !== undefined && score !== null) {
    const scoreEl = document.createElement('div');
    scoreEl.className = 'score';
    scoreEl.textContent = 'match confidence: ' + (score * 100).toFixed(1) + '%';
    chatWindow.appendChild(scoreEl);
  }
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

async function sendMessage() {
  const text = userInput.value.trim();
  if (!text) return;
  appendMessage(text, 'user');
  userInput.value = '';

  try {
    const res = await fetch('/get_response', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text})
    });
    const data = await res.json();
    appendMessage(data.answer, 'bot', data.score);
  } catch (err) {
    appendMessage("Sorry, something went wrong. Please try again.", 'bot');
  }
}

userInput.addEventListener('keypress', function(e) {
  if (e.key === 'Enter') sendMessage();
});
</script>

</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(CHAT_UI_HTML)


@app.route("/get_response", methods=["POST"])
def get_response():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "")

    answer, matched_question, score = matcher.get_best_match(user_message)

    return jsonify({
        "answer": answer,
        "matched_question": matched_question,
        "score": score,
    })


# ---------------------------------------------------------------------------
# 6. (Optional) Simple CLI mode — run with:  python faq_chtbot.py --cli
# ---------------------------------------------------------------------------
def run_cli():
    print("FAQ Chatbot (CLI mode). Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if user_input.lower() in ("quit", "exit"):
            print("Bot: Goodbye!")
            break

        answer, matched_question, score = matcher.get_best_match(user_input)
        print(f"Bot: {answer}  (confidence: {score:.2f})\n")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        run_cli()
    else:
        print("Starting FAQ Chatbot server...")
        print("Open your browser at: http://127.0.0.1:5050")
        app.run(host="127.0.0.1", port=5050, debug=True)
