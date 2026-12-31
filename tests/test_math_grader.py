"""The final-answer grader must ignore closing math delimiters, and nothing else."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from train_qwen4_darwin_math import grade  # noqa: E402

ACCEPTED = [
    r"So \boxed{15}",
    r"$$\boxed{15}$$",
    r"$\boxed{15}$.",
    "\\[ \\boxed{ 15 } \\]\n",
    r"**$\boxed{15}$**",
    r"\boxed{3} then \boxed{15}$$",
]
REJECTED = [
    r"\boxed{16}$$",
    r"\boxed{15} but I am not sure",
    r"\boxed{15}$$ then \boxed{3}$$",
    r"the answer is 15",
    r"\boxed{15",
    r"\boxed{15, 2}$$",
]


def test_accepts_closing_delimiters():
    assert all(grade(t, 15) for t in ACCEPTED)


def test_rejects_other_endings():
    assert not any(grade(t, 15) for t in REJECTED)


if __name__ == "__main__":
    test_accepts_closing_delimiters()
    test_rejects_other_endings()
    print("grader tests passed")
