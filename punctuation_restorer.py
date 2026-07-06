from deepmultilingualpunctuation import PunctuationModel

#This uses the oliverguhr/fullstop-punctuation-multilang-large model under the hood.
_punct_model = PunctuationModel(model="oliverguhr/fullstop-punctuation-multilang-large")


def restore_punctuation(text: str) -> str:
    """
    Use the FullStop punctuation model to restore commas, periods, question marks, etc
    """
    text = text.strip()
    if not text:
        return text

    return _punct_model.restore_punctuation(text)
