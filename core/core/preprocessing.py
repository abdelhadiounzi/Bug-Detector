"""Scikit-learn transformers for data cleaning and feature engineering."""
import re
from typing import Dict
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CodePreprocessor(BaseEstimator, TransformerMixin):
    """Preprocessor for cleaning C code while preserving important patterns."""

    def fit(self, X, y=None):
        """Fit the preprocessor (no-op)."""
        return self

    def transform(self, X):
        """Clean code strings while preserving important C tokens."""
        series = X if isinstance(X, pd.Series) else pd.Series(X)
        return series.apply(self._preprocess_code)

    @staticmethod
    def _preprocess_code(code: str) -> str:
        """Clean a single C code string."""
        code = str(code)
        code = re.sub(r"//.*", "", code)
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        code = re.sub(r"\s+", " ", code)
        return code.strip()


class CodeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract code complexity and security pattern features from C code."""

    def __init__(self):
        self.feature_names_ = None

    def fit(self, X, y=None):
        """Fit the feature extractor and record feature column names."""
        first_item = X.iloc[0] if isinstance(X, pd.Series) else X[0]
        self.feature_names_ = list(self._extract_features(first_item).keys())
        return self

    def transform(self, X) -> pd.DataFrame:
        """Extract features from an iterable of C code strings."""
        series = X if isinstance(X, pd.Series) else pd.Series(X)
        features = series.apply(self._extract_features).apply(pd.Series)
        if self.feature_names_ is not None:
            features = features[self.feature_names_]
        return features

    @staticmethod
    def _extract_features(code: str) -> Dict[str, float]:
        """Extract 46 code complexity and vulnerability indicator features."""
        code = str(code)
        features: Dict[str, float] = {}

        # Basic metrics
        features["length"] = len(code)
        features["num_lines"] = code.count("\n")
        features["avg_line_length"] = len(code) / max(code.count("\n"), 1)

        # Control flow complexity
        features["num_if"] = code.count("if")
        features["num_else"] = code.count("else")
        features["num_for"] = code.count("for")
        features["num_while"] = code.count("while")
        features["num_switch"] = code.count("switch")
        features["num_case"] = code.count("case")
        features["num_break"] = code.count("break")
        features["num_continue"] = code.count("continue")
        features["num_goto"] = code.count("goto")

        decision_points = (
            features["num_if"] + features["num_for"] + features["num_while"] + features["num_case"]
        )
        features["cyclomatic_complexity"] = decision_points + 1

        # Nesting depth
        max_depth = 0
        current_depth = 0
        for char in code:
            if char == "{":
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char == "}":
                current_depth = max(0, current_depth - 1)
        features["max_nesting"] = max_depth

        # Memory operations
        features["num_malloc"] = code.count("malloc")
        features["num_calloc"] = code.count("calloc")
        features["num_realloc"] = code.count("realloc")
        features["num_free"] = code.count("free")
        features["num_memcpy"] = code.count("memcpy")
        features["num_memset"] = code.count("memset")
        features["num_strcpy"] = code.count("strcpy")
        features["num_strcat"] = code.count("strcat")

        allocs = features["num_malloc"] + features["num_calloc"] + features["num_realloc"]
        features["alloc_free_ratio"] = allocs / max(features["num_free"], 1)
        features["has_memory_leak_risk"] = int(allocs > features["num_free"])

        # Pointer operations
        features["num_pointer"] = code.count("*")
        features["num_address"] = code.count("&")
        features["num_arrow"] = code.count("->")
        features["pointer_density"] = features["num_pointer"] / max(features["num_lines"], 1)

        # Error handling
        features["has_return"] = int("return" in code)
        features["num_return"] = code.count("return")
        features["num_null_check"] = code.count("== NULL") + code.count("!= NULL")
        features["num_error_check"] = code.count("< 0") + code.count("== -1")
        features["has_error_handling"] = int(
            features["num_null_check"] > 0 or features["num_error_check"] > 0
        )

        # Dangerous functions
        dangerous_funcs = ["strcpy", "strcat", "sprintf", "gets", "scanf", "vsprintf"]
        features["num_dangerous_funcs"] = sum(code.count(func) for func in dangerous_funcs)

        # Array operations
        features["num_array_access"] = code.count("[")
        features["array_usage"] = features["num_array_access"] / max(features["num_lines"], 1)

        # Function calls
        features["num_function_calls"] = (
            code.count("(") - code.count("if(") - code.count("while(") - code.count("for(")
        )

        # Comments
        features["num_single_comments"] = code.count("//")
        features["num_multi_comments"] = code.count("/*")
        features["has_comments"] = int(
            features["num_single_comments"] > 0 or features["num_multi_comments"] > 0
        )

        # Variable naming
        words = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code)
        short_vars = [w for w in words if len(w) <= 2 and w not in ["if", "do", "or"]]
        features["num_short_vars"] = len(short_vars)
        features["short_var_ratio"] = len(short_vars) / max(len(words), 1)

        # Code density & operators
        features["code_density"] = len(code.replace(" ", "").replace("\n", "")) / max(
            features["num_lines"], 1
        )
        features["num_logical_ops"] = code.count("&&") + code.count("||")
        features["num_comparison_ops"] = (
            code.count("==") + code.count("!=") + code.count("<=") + code.count(">=")
        )
        features["num_arithmetic_ops"] = (
            code.count("+") + code.count("-") + code.count("*") + code.count("/")
        )

        return features
