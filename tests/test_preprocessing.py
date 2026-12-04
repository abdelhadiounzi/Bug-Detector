"""Unit tests for C code preprocessing and static feature extraction."""
from core.preprocessing import CodeFeatureExtractor, CodePreprocessor


def test_code_preprocessor_removes_comments():
    code = """
    // single line comment
    int add(int a, int b) { /* multi
       line */ return a + b;
    }
    """
    cleaned = CodePreprocessor().transform([code])[0]
    assert "//" not in cleaned
    assert "/*" not in cleaned
    assert "return a + b;" in cleaned


def test_feature_extractor_detects_risky_patterns():
    risky_code = """
    void f(char *s) {
        char *buf = malloc(16);
        strcpy(buf, s);
    }
    """
    extractor = CodeFeatureExtractor().fit([risky_code])
    df = extractor.transform([risky_code])
    row = df.iloc[0]
    assert row["num_malloc"] == 1
    assert row["num_free"] == 0
    assert row["num_dangerous_funcs"] == 1
    assert row["has_memory_leak_risk"] == 1
    assert len(extractor.feature_names_) == 46
