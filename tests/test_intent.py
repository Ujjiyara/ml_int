import pytest

from app.nodes import classify_intent_rule


test_cases = [
    ("Hi there!", "greeting"),
    ("What's the price of the Pro plan?", "inquiry"),
    ("Do you offer refunds?", "inquiry"),
    ("I want to sign up for the Pro plan!", "high_intent"),
    ("Let's get started, I'm ready.", "high_intent"),
    ("What resolution does the Basic plan support?", "inquiry"),
]


@pytest.mark.parametrize("message, expected_intent", test_cases)
def test_intent_classification(message, expected_intent):
    assert classify_intent_rule(message) == expected_intent
