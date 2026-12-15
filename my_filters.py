import re

def confident_english_80(document, record):
    return record["language_score"] >= 0.8

def confident_english_90(document, record):
    return record["language_score"] >= 0.9

def confident_english_73(document, record):
    return record["language_score"] >= 0.73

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

import ast


def get_docstring_score(tree):
    functions = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    classes = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
    ]

    documented_functions = [
        n for n in functions
        if ast.get_docstring(n) and len(ast.get_docstring(n).split()) >= 5
    ]

    documented_classes = [
        n for n in classes
        if ast.get_docstring(n) and len(ast.get_docstring(n).split()) >= 5
    ]

    if not functions and not classes:
        return 0

    return (
        2 * len(documented_functions)
        + 2 * len(documented_classes)
    ) / (len(functions) + len(classes))


def get_computation_score(tree):
    # Count operations that suggest meaningful computation
    operations = [
        n for n in ast.walk(tree)
        if isinstance(n, (
            ast.BinOp,
            ast.Compare,
            ast.For,
            ast.While,
            ast.If,
            ast.ListComp,
            ast.DictComp,
            ast.SetComp,
            ast.Call,
        ))
    ]

    return len(operations)


def get_structure_score(tree):
    functions = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    classes = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
    ]

    return len(functions) + 2 * len(classes)


def filter_educational_code(document, record, s):
    if not isinstance(document, str):
        return False

    # if len(document) < 200 or len(document) > 50_000:
    #     return False

    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, TypeError):
        return False

    doc_score = get_docstring_score(tree)
    computation_score = get_computation_score(tree)
    structure_score = get_structure_score(tree)

    # Require some documented structure
    if structure_score == 0 or doc_score < 0.5:
        return False

    # Reject files with almost no computation
    if computation_score < 5:
        return False

    # Combined heuristic score
    score = (
        3 * doc_score
        + min(computation_score / 10, 3)
        + min(structure_score / 3, 2)
    )

    return score >= s

def educational_code_5(document, record):
    return filter_educational_code(document, record, s=5.0)

def educational_code_3_5(document, record):
    return filter_educational_code(document, record, s=3.5)

def educational_code_2(document, record):
    return filter_educational_code(document, record, s=2.0)

from datasketch import MinHash, MinHashLSH


NUM_PERM = 128
THRESHOLD = 0.95

lsh_indexes = {
    "finemath": MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM),
    "codeparrot": MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM),
}

def tokenize(document):
    return re.findall(r"\w+", document.lower())

def compute_minhash(document):
    tokens = tokenize(document)

    if len(tokens) < 5:
        return None
    # 5-word shingles
    shingles = [
        " ".join(tokens[i:i+5])
        for i in range(len(tokens) - 4)
    ]

    mh = MinHash(num_perm=NUM_PERM)

    for shingle in shingles:
        mh.update(shingle.encode("utf-8"))

    return mh


doc_counters = {
    "finemath": 0,
    "codeparrot": 0,
}

def filter_document(document, record, dataset):
    lsh = lsh_indexes[dataset]

    mh = compute_minhash(document)

    if mh is None:
        return False

    candidates = lsh.query(mh)

    if candidates:
        return False

    doc_counters[dataset] += 1
    doc_id = f"{dataset}_{doc_counters[dataset]}"

    lsh.insert(doc_id, mh)

    return True

def filter_finemath(document, record):
    return filter_document(document, record, "finemath")

def filter_codeparrot(document, record):
    return filter_document(document, record, "codeparrot")

