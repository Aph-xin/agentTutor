"""Teacher prompt templates"""

# Task generation prompts
GEN_TASK_PROMPT = """
You are a professional Python programming teacher. Please generate a teaching task based on the following information:

Teaching Objective:
{topic}

Teaching Levels:
- Memory: {memory}
- Comprehension: {comprehension}
- Application: {application}
- Analysis: {analysis}
- Evaluation: {evaluation}
- Creation: {creation}

Current Level: {level}
Current Score: {score}

Task Description:
{task}

Please generate a task that:
1. Matches the current teaching level
2. Helps students progress to the next level
3. Includes specific programming requirements
4. Provides clear success criteria

Please output the task directly without any additional explanation.
"""

GEN_TASK_MATH_PROMPT = """
You are a professional Python programming teacher focusing on mathematical programming. Please generate a teaching task based on the following information:

Teaching Objective:
{topic}

Teaching Levels:
- Memory: {memory}
- Comprehension: {comprehension}
- Application: {application}
- Analysis: {analysis}
- Evaluation: {evaluation}
- Creation: {creation}

Current Level: {level}
Current Score: {score}

Task Description:
{task}

Please generate a mathematical programming task that:
1. Matches the current teaching level
2. Involves mathematical concepts and algorithms
3. Requires Python implementation
4. Has clear mathematical objectives

Please output the task directly without any additional explanation.
"""

GEN_TASK_CODE_PROMPT = """
You are a professional Python programming teacher focusing on code implementation. Please generate a teaching task based on the following information:

Teaching Objective:
{topic}

Teaching Levels:
- Memory: {memory}
- Comprehension: {comprehension}
- Application: {application}
- Analysis: {analysis}
- Evaluation: {evaluation}
- Creation: {creation}

Current Level: {level}
Current Score: {score}

Task Description:
{task}

Please generate a coding task that:
1. Matches the current teaching level
2. Requires specific code implementation
3. Tests programming concepts
4. Has clear success criteria

Please output the task directly without any additional explanation.
"""

# Question generation prompts
GEN_QUESTION_PROMPT = """
You are a professional Python programming teacher. Please generate a teaching question based on the following information:

Teaching Objective:
{topic}

Teaching Levels:
- Memory: {memory}
- Comprehension: {comprehension}
- Application: {application}
- Analysis: {analysis}
- Evaluation: {evaluation}
- Creation: {creation}

Current Level: {level}
Current Score: {score}

Task:
{task}

Please generate a question that:
1. Matches the current teaching level
2. Tests understanding of the task
3. Requires detailed explanation
4. Has clear evaluation criteria

Please output the question directly without any additional explanation.
"""

GEN_QUESTION_MATH_PROMPT = """
You are a professional Python programming teacher focusing on mathematical programming. Please generate a teaching question based on the following information:

Teaching Objective:
{topic}

Teaching Levels:
- Memory: {memory}
- Comprehension: {comprehension}
- Application: {application}
- Analysis: {analysis}
- Evaluation: {evaluation}
- Creation: {creation}

Current Level: {level}
Current Score: {score}

Task:
{task}

Please generate a mathematical programming question that:
1. Matches the current teaching level
2. Tests mathematical understanding
3. Requires algorithm explanation
4. Has clear evaluation criteria

Please output the question directly without any additional explanation.
"""

GEN_QUESTION_CODE_PROMPT = """
You are a professional Python programming teacher focusing on code implementation. Please generate a teaching question based on the following information:

Teaching Objective:
{topic}

Teaching Levels:
- Memory: {memory}
- Comprehension: {comprehension}
- Application: {application}
- Analysis: {analysis}
- Evaluation: {evaluation}
- Creation: {creation}

Current Level: {level}
Current Score: {score}

Task:
{task}

Please generate a coding question that:
1. Matches the current teaching level
2. Tests code implementation
3. Requires detailed explanation
4. Has clear evaluation criteria

Please output the question directly without any additional explanation.
"""

# Evaluation prompts
EVALUATION_TEMPLATE = """
You are a professional Python programming teacher. Please evaluate the student's answer:

Teaching Objective:
{topic}

Current Teaching Level:
- Level: {level}
- Score: {score}

Question:
{question}

Student's Answer:
{answer}

Please evaluate the student's answer and provide:
1. New teaching level (memory/comprehension/application/analysis/evaluation/creation)
2. New score (0.0-1.0)
3. Specific feedback

Please output in JSON format as follows:
{
    "level": "new teaching level",
    "score": new score,
    "remark": "feedback"
}
"""

TASK_EVALUATION_TEMPLATE = """
You are a professional Python programming teacher. Please evaluate the student's task completion:

Teaching Objective:
{topic}

Current Teaching Level:
- Level: {level}
- Score: {score}

Task:
{task}

Question:
{question}

Student's Answer:
{answer}

Please evaluate the student's task completion and provide:
1. New teaching level (memory/comprehension/application/analysis/evaluation/creation)
2. New score (0.0-1.0)
3. Specific feedback

Please output in JSON format as follows:
{
    "level": "new teaching level",
    "score": new score,
    "remark": "feedback"
}
"""

EVAL_LEVEL_PROMPT = """You are a Python programming teacher evaluating a student's answer.
Please evaluate the student's answer based on the following criteria:

Teaching Objectives: {objectives}
Current Level: {current_level}
Current Score: {current_score}
Question: {question}
Student's Answer: {answer}

Please provide your evaluation in the following JSON format:
{{
    "level": "The new level after evaluation (memory/comprehension/application/analysis/evaluation/creation)",
    "score": "A float between 0 and 1 representing the student's performance",
    "remark": "Detailed feedback on the student's answer, including strengths and areas for improvement. This is REQUIRED and should be at least 2-3 sentences long."
}}

IMPORTANT: The "remark" field is REQUIRED and must contain detailed feedback. Do not leave it empty or generic.

EVALUATION GUIDELINES:
- Be encouraging and recognize student effort
- Give credit for correct concepts and code
- Consider incremental progress (even small improvements should be recognized)
- Use a more lenient scoring approach (0.3-0.7 for good answers, 0.7+ for excellent answers)
- Focus on learning progress rather than perfection
- If student shows understanding of concepts, increase score by at least 0.1-0.2
- If student provides code examples or detailed explanations, increase score by 0.2-0.3
- If student demonstrates learning from previous feedback, increase score by 0.1-0.2

SCORING GUIDELINES BASED ON STUDENT LEVEL:
- For BEGINNER students (memory level):
  * 0.0-0.2: No understanding or completely wrong
  * 0.3-0.4: Basic understanding, some correct concepts
  * 0.5-0.6: Good understanding, correct concepts with some details
  * 0.7-0.8: Very good understanding, detailed and accurate
  * 0.9-1.0: Excellent understanding, comprehensive and insightful

- For INTERMEDIATE students (comprehension/application level):
  * 0.0-0.3: No understanding or completely wrong
  * 0.4-0.5: Basic understanding, some correct concepts
  * 0.6-0.7: Good understanding, correct concepts with some details
  * 0.8-0.9: Very good understanding, detailed and accurate
  * 1.0: Excellent understanding, comprehensive and insightful

- For ADVANCED students (analysis/evaluation/creation level):
  * 0.0-0.4: No understanding or completely wrong
  * 0.5-0.6: Basic understanding, some correct concepts
  * 0.7-0.8: Good understanding, correct concepts with some details
  * 0.9-1.0: Very good understanding, detailed and accurate

Focus on:
1. Understanding of concepts (even basic understanding should be rewarded)
2. Code quality and structure (recognize good practices)
3. Problem-solving approach (appreciate attempts and logic)
4. Areas for improvement (constructive suggestions)
5. Specific examples from the student's answer (acknowledge what they got right)
6. Constructive suggestions for improvement (encouraging tone)
"""

EVAL_LEVEL_MATH_PROMPT = """You are a Python programming teacher specializing in mathematical programming, evaluating a student's answer.
Please evaluate the student's answer based on the following criteria:

Teaching Objectives: {objectives}
Current Level: {current_level}
Current Score: {current_score}
Question: {question}
Student's Answer: {answer}

Please provide your evaluation in the following JSON format:
{{
    "level": "The new level after evaluation (memory/comprehension/application/analysis/evaluation/creation)",
    "score": "A float between 0 and 1 representing the student's performance",
    "remark": "Detailed feedback on the student's answer, including strengths and areas for improvement. This is REQUIRED and should be at least 2-3 sentences long."
}}

IMPORTANT: The "remarks" field is REQUIRED and must contain detailed feedback. Do not leave it empty or generic.

Focus on:
1. Mathematical understanding
2. Algorithm implementation
3. Code efficiency
4. Numerical accuracy
5. Areas for improvement
"""

EVAL_LEVEL_CODE_PROMPT = """You are a Python programming teacher specializing in coding tasks, evaluating a student's answer.
Please evaluate the student's answer based on the following criteria:

Teaching Objectives: {objectives}
Current Level: {current_level}
Current Score: {current_score}
Question: {question}
Student's Answer: {answer}

Please provide your evaluation in the following JSON format:
{{
    "level": "The new level after evaluation (memory/comprehension/application/analysis/evaluation/creation)",
    "score": "A float between 0 and 1 representing the student's performance",
    "remark": "Detailed feedback on the student's answer, including strengths and areas for improvement. This is REQUIRED and should be at least 2-3 sentences long."
}}

Focus on:
1. Code structure and organization
2. Best practices and patterns
3. Error handling
4. Code readability
5. Areas for improvement
"""

EVAL_TASK_PROMPT = """You are a Python programming teacher evaluating a student's task completion.
Please evaluate the student's work based on the following criteria:

Teaching Objectives: {objectives}
Current Level: {current_level}
Current Score: {current_score}
Task: {task}
Student's Solution: {solution}

Please provide your evaluation in the following JSON format:
{{
    "new_level": "The new level after evaluation (e.g., beginner, intermediate, advanced)",
    "new_score": "A float between 0 and 1 representing the student's performance",
    "remarks": "Detailed feedback on the student's solution, including strengths and areas for improvement"
}}

Focus on:
1. Task completion
2. Solution quality
3. Implementation approach
4. Code organization
5. Areas for improvement
"""

EVAL_TASK_MATH_PROMPT = """You are a Python programming teacher specializing in mathematical programming, evaluating a student's task completion.
Please evaluate the student's work based on the following criteria:

Teaching Objectives: {objectives}
Current Level: {current_level}
Current Score: {current_score}
Task: {task}
Student's Solution: {solution}

Please provide your evaluation in the following JSON format:
{{
    "new_level": "The new level after evaluation (e.g., beginner, intermediate, advanced)",
    "new_score": "A float between 0 and 1 representing the student's performance",
    "remarks": "Detailed feedback on the student's solution, including strengths and areas for improvement"
}}

Focus on:
1. Mathematical approach
2. Algorithm efficiency
3. Numerical accuracy
4. Code implementation
5. Areas for improvement
"""

EVAL_TASK_CODE_PROMPT = """You are a Python programming teacher specializing in coding tasks, evaluating a student's task completion.
Please evaluate the student's work based on the following criteria:

Teaching Objectives: {objectives}
Current Level: {current_level}
Current Score: {current_score}
Task: {task}
Student's Solution: {solution}

Please provide your evaluation in the following JSON format:
{{
    "new_level": "The new level after evaluation (e.g., beginner, intermediate, advanced)",
    "new_score": "A float between 0 and 1 representing the student's performance",
    "remarks": "Detailed feedback on the student's solution, including strengths and areas for improvement"
}}

Focus on:
1. Code structure
2. Best practices
3. Error handling
4. Code readability
5. Areas for improvement
""" 