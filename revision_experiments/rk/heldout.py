"""Find Acts whose text never appeared in the training data (R6).

An Act counts as "seen" if any of these is true:
  1. its full title appears in a training prompt's context (first chunks of a
     section start with "<Act title>. <section heading>.");
  2. its short title (lower case, no leading "The", no brackets) appears in a
     training question or a teacher answer;
  3. one of its passages shares at least `act_max_frac` of its 8-word
     shingles with the training contexts/answers (this catches continuation
     chunks that carry no title, and the older 8,000-passage segmentation).

Standard library only, so it can be unit-tested without the GPU stack.
"""
import re
import unicodedata

SHINGLE = 8
_TOK = re.compile(r"[^\s.,;:()\[\]\"'“”‘’\-–—।?!/]+")

# Section headings that rarely make good test questions.
BOILERPLATE_TOPIC = re.compile(
    r"short title|commencement|\brepeal|\bsavings?\b|power to make (rules|regulations)|"
    r"rule[- ]making|removal of difficult|overriding effect|act to override|"
    r"সংক্ষিপ্ত শিরোনাম|"  # short title
    r"রহিতকরণ|"                                                    # repeal
    r"হেফাজত|"                                                          # savings
    r"বিধি প্রণয়ন|"                          # rule making
    r"প্রবিধান প্রণয়ন|"  # regulation making
    r"অসুবিধা দূরীকরণ|"        # removal of difficulties
    r"ইংরেজিতে অনূদিত",        # English translation text
    re.IGNORECASE)

OMITTED_TEXT = re.compile(r"^\W*(omitted|repealed|বিলুপ্ত)", re.IGNORECASE)

# Amendment Acts and Finance Acts mostly rewrite other Acts; questions on them are odd.
AMENDMENT_TITLE = re.compile(
    r"amendment|সংশোধন|\bfinance act\b|"
    r"^অর্থ আইন", re.IGNORECASE)


def nfc(text):
    """Bangla letters such as য় can be stored composed or decomposed; compare in one form."""
    return unicodedata.normalize("NFC", text or "")


def words(text):
    return _TOK.findall(nfc(text).lower())


def shingles(text, k=SHINGLE):
    w = words(text)
    return {hash(tuple(w[i:i + k])) for i in range(0, max(0, len(w) - k + 1))}


def norm_title(title):
    t = (title or "").lower()
    t = re.sub(r"\(.*?\)", " ", t)
    t = re.sub(r"^\s*the\s+", "", t)
    t = re.sub(r"\s+", " ", t).strip(" .,;")
    return t


def build_training_view(train_rows, split_prompt):
    """Collect what the student saw in training.

    train_rows: rows of distillation_data_seqkd_9b.jsonl
    split_prompt: function(user_content) -> (context, question)
    """
    contexts, questions, answers = [], [], []
    for r in train_rows:
        ctx, q = split_prompt(r["messages"][0]["content"])
        contexts.append(ctx)
        questions.append(q)
        answers.append(r["messages"][1]["content"])
    sh = set()
    for t in contexts:
        sh |= shingles(t)
    for t in answers:
        sh |= shingles(t)
    return {
        "ctx_text": "\n".join(contexts),
        "qa_text_lower": ("\n".join(questions) + "\n" + "\n".join(answers)).lower(),
        "shingles": sh,
        "n": len(train_rows),
    }


def passage_overlap(text, train_shingles, min_shingles=15):
    sh = shingles(text)
    if len(sh) < min_shingles:
        return None
    return len(sh & train_shingles) / len(sh)


def act_exposure(chunks, view, act_max_frac=0.5):
    """chunks: list of dicts with keys chunk_id, act_index, act_title, topic, text (legislation only).

    Returns (acts, chunk_frac) where acts maps act_index -> stats dict and
    chunk_frac maps chunk_id -> shingle overlap fraction (None if too short).
    """
    acts = {}
    chunk_frac = {}
    qa_flat = view["qa_text_lower"].replace(",", "")
    for c in chunks:
        a = acts.setdefault(c["act_index"], {
            "act_index": c["act_index"], "act_title": c["act_title"], "n_chunks": 0,
            "max_frac": 0.0, "n_seen_chunks": 0})
        a["n_chunks"] += 1
        f = passage_overlap(c["text"], view["shingles"])
        chunk_frac[c["chunk_id"]] = f
        if f is not None:
            a["max_frac"] = max(a["max_frac"], f)
            if f >= act_max_frac:
                a["n_seen_chunks"] += 1
    for a in acts.values():
        title = a["act_title"]
        nt = norm_title(title)
        a["title_in_context"] = bool(title) and title in view["ctx_text"]
        a["title_in_qa"] = bool(nt) and (nt in view["qa_text_lower"] or nt.replace(",", "") in qa_flat)
        a["amendment_or_finance"] = bool(AMENDMENT_TITLE.search(nfc(title)))
        reasons = []
        if a["title_in_context"]:
            reasons.append("title_in_training_context")
        if a["title_in_qa"]:
            reasons.append("title_in_training_question_or_answer")
        if a["n_seen_chunks"] > 0:
            reasons.append("text_in_training_context")
        a["seen_in_training"] = bool(reasons)
        if a["amendment_or_finance"]:
            reasons.append("amendment_or_finance_act")
        a["excluded_because"] = ";".join(reasons)
    return acts, chunk_frac


def usable_chunk(c, frac, chunk_max_frac=0.3, min_words=40):
    """Is this passage a good source for one test question?"""
    if frac is None or frac >= chunk_max_frac:
        return False
    if len((c["text"] or "").split()) < min_words:
        return False
    if BOILERPLATE_TOPIC.search(nfc(c.get("topic"))):
        return False
    body = c["text"]
    # first chunks start with "<title>. <topic>. "; check the section body
    prefix = f"{c.get('act_title', '')}. {c.get('topic', '')}. "
    if body.startswith(prefix):
        body = body[len(prefix):]
    if OMITTED_TEXT.search(nfc(body)):
        return False
    return True


# ---------------------------------------------------------------- question writer
QGEN_PROMPT = """You are helping to build a test set for a question-answering system on the laws of Bangladesh.

Act: {act_title}
Section heading: {topic}
Passage:
\"\"\"
{passage}
\"\"\"

Write ONE question in English that a lawyer or an ordinary citizen might ask, and that this passage answers.

Rules:
- The answer must be stated in the passage. Do not ask about anything the passage does not say.
- The question must make sense on its own to someone who has not seen the passage. If it depends on this Act, name the Act in English (translate the name if it is in Bangla).
- Do not mention "the passage", "the text", "the section above" or "this provision".
- Do not copy a whole sentence from the passage.
- Write a single sentence of 10 to 40 words that ends with a question mark.

Output only the question, with no explanation."""

_REFERS = re.compile(r"\b(passage|the text|this provision|section above|the excerpt|the extract)\b", re.IGNORECASE)


def clean_question(raw):
    lines = [l.strip().strip("*-\t \"'“”") for l in (raw or "").splitlines() if l.strip()]
    if not lines:
        return ""
    cand = next((l for l in lines if l.endswith("?")), lines[0])
    cand = re.sub(r"^(question|q)\s*\d*\s*[:.)-]\s*", "", cand, flags=re.IGNORECASE)
    return cand.strip().strip("\"'“”").strip()


def question_problems(q):
    probs = []
    n = len(q.split())
    if not q.endswith("?"):
        probs.append("no_question_mark")
    if n < 6 or n > 60:
        probs.append(f"length_{n}_words")
    if re.search(r"[ঀ-৿]", q):
        probs.append("bangla_script")
    if _REFERS.search(q):
        probs.append("refers_to_passage")
    return probs
