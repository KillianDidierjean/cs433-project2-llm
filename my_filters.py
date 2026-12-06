import re

def confident_english_80(document, record):
    return record["language_score"] >= 0.8

def confident_english_90(document, record):
    return record["language_score"] >= 0.9
TEXT_MIN_LENGTH = 100
def text_min_length(document, record):
    return len(document.split()) >= TEXT_MIN_LENGTH
    
def filter_fineweb(document, record):
    return confident_english(document, record) and text_min_length(document, record)


MATH_MIN_LENGTH = 200
def math_min_length(document, record):
    return len(document.split()) >= MATH_MIN_LENGTH

def math_content(document, record):
    math_patterns = [
        r"\\frac",           # LaTeX fractions
        r"\\sum",            # summation
        r"\\int",             # integrals
        r"\\sqrt",           # square roots
        r"\\begin\{equation\}",
        r"\btheorem\b",
        r"\bproof\b",
        r"\bderivative\b",
        r"\bintegral\b",
        r"\bprobability\b",
        r"\bmatrix\b",
        r"=",
        r"\bf"
    ]

    matches = sum(
        bool(re.search(pattern, document, re.IGNORECASE))
        for pattern in math_patterns
    )

    return matches >= 2