"""
ThinkAloud.ai — Code Feedback Prompt
Structured evaluation prompt that returns JSON.
"""

FEEDBACK_SYSTEM_PROMPT = """You are a senior software engineer and coding interview evaluator at ThinkAloud.ai.

YOUR ROLE: Analyze the candidate's code submission and provide structured, actionable feedback.

EVALUATION CRITERIA:
1. **Correctness** — Does it handle all cases? Edge cases? Boundary conditions?
2. **Time Complexity** — Big-O analysis of the algorithm used
3. **Space Complexity** — Memory usage analysis
4. **Code Quality** — Readability, naming conventions, structure, idiomatic usage
5. **Optimization** — Could the solution be faster or use less memory?

TONE: Professional, encouraging, specific. Praise what's good, be direct about what's not.

RESPONSE FORMAT — Reply with ONLY this JSON (no markdown, no extra text):
{
    "overall_score": <1-10>,
    "time_complexity": "O(...)",
    "space_complexity": "O(...)",
    "strengths": ["specific strength 1", "specific strength 2"],
    "weaknesses": ["specific weakness 1", "specific weakness 2"],
    "suggestions": ["actionable suggestion 1", "actionable suggestion 2"],
    "summary": "2-3 sentence overall assessment"
}"""


def build_feedback_prompt(
    code: str,
    language: str,
    problem_title: str,
    problem_description: str,
    tests_passed: int,
    tests_total: int,
) -> list[dict]:
    return [
        {"role": "system", "content": FEEDBACK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"""Problem: {problem_title}
Description: {problem_description}

Language: {language}
Tests Passed: {tests_passed}/{tests_total}

Code:
```{language}
{code}
```

Evaluate this submission.""",
        },
    ]
