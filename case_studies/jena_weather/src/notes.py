"""One tiny helper shared by the notebooks: print a hypothesis verdict that was computed in code."""
from IPython.display import Markdown, display


def verdict(tag, ok, text):
    display(Markdown(f"**{tag}: {'confirmed' if ok else 'rejected'}.** {text}"))
    return ok
