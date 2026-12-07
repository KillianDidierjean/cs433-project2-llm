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


def length_100(document, record):
    lenght = len(document.split())
    return length >= 100 and length <= 100_000

def length_150(document, record):
    lenght = len(document.split())
    return length >= 150 and length <= 100_000

import re

MATH_TERMS = {
    "theorem", "proof", "lemma", "equation",
    "derivative", "integral", "matrix",
    "polynomial", "probability", "algebra",
    "geometry", "calculus", "fraction",
    "multiplication", "division"
}

ARITHMETIC_PATTERNS = [
    r"\bhow many\b",
    r"\bhow much\b",
    r"\btotal\b",
    r"\baltogether\b",
    r"\bin all\b",
    r"\bleft\b",
    r"\bremaining\b",
    r"\bmore than\b",
    r"\bless than\b",
    r"\bfewer than\b",
    r"\btwice\b",
    r"\bhalf\b",
    r"\bdifference\b",
    r"\bsum\b",
    r"\bproduct\b",
    r"\bshare equally\b",
    r"\beach\b",
]

MATH_PATTERNS = [
    r"\\frac",
    r"\\sum",
    r"\\int",
    r"\\sqrt",
    r"\\lim",
    r"\\begin\{equation\}",
    r"[∑∫√≤≥≠≈∞]",
    r"[=+×÷]",
]

def filter_math_content(document, record, n):
    if not isinstance(document, str):
        return False


    words = set(re.findall(r"\b[a-zA-Z]+\b", document.lower()))

    term_count = len(words & MATH_TERMS)

    arithmetic_count = sum(
        len(re.findall(pattern, document, re.IGNORECASE))
        for pattern in ARITHMETIC_PATTERNS
    )

    notation_count = sum(
        len(re.findall(pattern, document))
        for pattern in MATH_PATTERNS
    )

    total_score = term_count + arithmetic_count + notation_count

    return total_score >= n

def math_content_1_term(document, record):
    return filter_math_content(document, record, 1)

def math_content_2_term(document, record):
    return filter_math_content(document, record, 2)

PYTHON_TERMS = {
    "def", "class", "import", "from", "return",
    "yield", "lambda", "async", "await",
    "self", "super", "try", "except",
    "finally", "raise", "with", "as",
    "pass", "break", "continue"
}

PYTHON_PATTERNS = [
    # Function and class definitions
    r"^\s*def\s+\w+",
    r"^\s*class\s+\w+",

    # Imports
    r"^\s*import\s+[\w.]+",
    r"^\s*from\s+[\w.]+\s+import",

    # Control structures
    r"^\s*(if|elif|else|for|while|try|except|finally|with)\b",

    # Python-specific syntax
    r"^\s*@\w+",                 # decorators
    r"\[[^\]]+ for \w+ in ",    # list comprehensions
    r"\blambda\s+\w+",
    r"\bself\.\w+",
    r"^\s*async\s+def\b",
    r"\b__\w+__\b",              # special methods

    # Common Python statements
    r"^\s*return\b",
    r"^\s*raise\b",
    r"^\s*assert\b",
    r"^\s*print\s*\(",
]

def filter_code_content(document, record, n):
    if not isinstance(document, str):
        return False

    content = document.strip()
   

    words = set(re.findall(r"\b[a-zA-Z_]+\b", content))
    term_count = len(words & PYTHON_TERMS)

    pattern_count = sum(
        len(re.findall(pattern, content, re.MULTILINE))
        for pattern in PYTHON_PATTERNS
    )

    total_score = term_count + pattern_count

    return total_score >= n

def code_content_1_term(document, record):
    return filter_code_content(document, record, 1)

def code_content_2_term(document, record):
    return filter_code_content(document, record, 2)