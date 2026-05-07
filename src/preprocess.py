import re


def clean_text(text):
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def preprocess_df(df):
    output = df.copy()
    output["sentence"] = output["sentence"].astype(str).apply(clean_text)
    output["aspect_term"] = output["aspect_term"].astype(str).apply(clean_text)
    return output
