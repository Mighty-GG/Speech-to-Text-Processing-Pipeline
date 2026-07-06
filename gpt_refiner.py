from transformers import pipeline

#Load DistilGPT-2 once at import
#device=-1 => CPU, or set device=0 if you want to use GPU
_refiner = pipeline("text-generation", model="distilgpt2", device=-1)


def refine_with_gpt(text: str, max_new_tokens: int = 40) -> str:
    """
    Use DistilGPT-2 to ASR text:
    - fix capitalization
    - add punctuation

    NOTE: This is *hallucinated*: it may occasionally change wording,
    so should not use for WER evaluation.
    """
    text = text.strip()
    if not text:
        return text

    #Prompt pattern that nudges GPT-2 to rewrite instead of rambling
    prompt = (
        "Correct the capitalization and punctuation of this text. "
        "Respond with only the corrected version.\n"
        f"Original: {text}\n"
        "Corrected:"
    )

    out = _refiner(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,        # deterministic (greedy)
        pad_token_id=_refiner.tokenizer.eos_token_id,
    )[0]["generated_text"]

    #Extract the part after 'Corrected:'
    corrected = out.split("Corrected:", 1)[-1].strip()

    #If there are extra lines, just take the first line
    corrected = corrected.split("\n")[0].strip()

    return corrected
