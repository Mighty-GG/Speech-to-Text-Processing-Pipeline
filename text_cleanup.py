
import re
from punctuation_restorer import restore_punctuation

#Basic global replacements
COMMON_FIXES = {
    "womens": "women",
    "womans": "woman",
    "dont": "don't",
    "cant": "can't",
    "im": "i'm",
    #add more as encounter patterns in data
}

def basic_cleanup(text: str) -> str:
    """
    Basic normalization: trim, lowercase, collapse spaces
    """
    text = text.strip()
    text = text.lower()
    #collapse multiple spaces / tabs / newlines
    text = re.sub(r"\s+", " ", text)
    return text

def apply_common_fixes(text: str) -> str:
    """
    Apply word-level replacements for common ASR errors or style choices
    """
    #work at word boundaries so don't break substrings
    for wrong, right in COMMON_FIXES.items():
        pattern = r"\b{}\b".format(re.escape(wrong))
        text = re.sub(pattern, right, text)
    return text

def remove_punctuation(text: str) -> str:
    """
    Optional: strip punctuation for WeR / comparison purposes
    """
    return re.sub(r"[^\w\s]", "", text)

def normalize_for_storage(text: str) -> str:
    """
    Main function: whats save into notes / doc

    Steps:
      1. basic cleanup (trim, lowercase, collapse spaces)
      2. apply word-level fixes (womens -> women, etc.)
      3. restore punctuation with a transformer model
      4. capitalize sentences
    """
    #1 + 2: deterministic normalization
    text = basic_cleanup(text)
    text = apply_common_fixes(text)

    #3: learned punctuation restoration
    text = restore_punctuation(text)

    #4: simple sentence capitalization
    text = capitalize_sentences(text)

    return text

def normalize_for_wer(text: str) -> str:
    """
    Version used for WER computation.
    Typically:
    - basic cleanup
    - apply fixes
    - remove punctuation
    """
    text = normalize_for_storage(text)
    text = remove_punctuation(text)
    return text
def capitalize_sentences(text: str) -> str:
    """
    Capitalize the first letter of each sentence based on ., ?, !.
    """
    text = text.strip()
    if not text:
        return text

    #Split on sentence-ending punctuation while keeping the delimiter
    parts = re.split(r"([.?!])", text)
    sentences = []
    current = ""

    for part in parts:
        if not part:
            continue
        if part in ".?!":
            #end of sentence
            current += part
            sentences.append(current.strip())
            current = ""
        else:
            if current:
                current += " " + part.strip()
            else:
                current = part.strip()

    #If there's leftover text without final punctuation
    if current:
        sentences.append(current.strip())

    #Capitalize first character of each sentence
    cap_sentences = []
    for s in sentences:
        if not s:
            continue
        cap_sentences.append(s[0].upper() + s[1:])

    return " ".join(cap_sentences)
