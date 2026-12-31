def whole_characters(text):
    """Joins the two halves of an emoji and drops a half that is alone.

    JSON can carry half a character (`\\ud83d`), and neither MongoDB nor UTF-8
    can: one in a question or in an answer would lose the whole turn. Anything
    that isn't text comes back as it is, for the model's own check to refuse.
    """
    if not isinstance(text, str):
        return text
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "ignore")
