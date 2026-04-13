import pandas as pd
from openai import OpenAI
from tqdm import tqdm
import json
import os 

# =============================
# Nebius API Client
# =============================
client = OpenAI(
    api_key=os.getenv("NEBIUS_API_KEY"),
)

# =============================
# Models to Evaluate
# =============================
models = {
    
    "nemotron_12b": "nvidia/Nemotron-Nano-V2-12b",
    "deepseek_v3": "deepseek-ai/DeepSeek-V3.2",
 
}

# Judge model
judge_model = "NousResearch/Hermes-4-405B"

# =============================
# Load Dataset
# =============================
df = pd.read_excel("faculty_qa_dataset.xlsx")

# =============================
# Helper Function (token safety)
# =============================
def truncate(text, limit):
    if isinstance(text, str) and len(text) > limit:
        return text[:limit]
    return text

results = []

# =============================
# Evaluation Loop
# =============================
for model_name, model_id in models.items():

    print(f"\nEvaluating Model: {model_name}\n")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        question = truncate(row["Question"], 500)
        context = truncate(row["Context"], 3000)
        ground_truth = truncate(row["Answer"], 800)

        generated_answer = None
        context_relevancy = None
        faithfulness = None
        answer_correctness = None
        reason = None
        error = None

        # =============================
        # Generation Step
        # =============================
        try:

            generation_prompt = f"""
Answer the question using ONLY the context.

Context:
{context}

Question:
{question}

If the answer is not in the context, say:
"I cannot find the answer in the provided context."
"""

            response = client.chat.completions.create(
                model=model_id,
                temperature=0,
                messages=[{"role": "user", "content": generation_prompt}]
            )

            generated_answer = truncate(
                response.choices[0].message.content,
                1500
            )

        except Exception as e:
            error = f"generation_error: {str(e)}"

        # =============================
        # Judge Evaluation
        # =============================
        if generated_answer:

            try:

                judge_prompt = f"""
You are evaluating a Retrieval-Augmented Generation system.

Score from 1-10.

Metrics:

1. Context Relevancy
Is the retrieved context relevant to the question?

2. Faithfulness
Is the generated answer fully supported by the context without hallucination?

3. Answer Correctness
How similar is the generated answer to the ground truth answer?

Question:
{question}

Context:
{context}

Generated Answer:
{generated_answer}

Ground Truth Answer:
{ground_truth}

Return JSON only:

{{
"context_relevancy": number,
"faithfulness": number,
"answer_correctness": number,
"reason": "short explanation"
}}
"""

                judge_response = client.chat.completions.create(
                    model=judge_model,
                    temperature=0,
                    messages=[{"role": "user", "content": judge_prompt}]
                )

                judge_output = judge_response.choices[0].message.content

                try:
                    parsed = json.loads(judge_output)

                    context_relevancy = parsed.get("context_relevancy")
                    faithfulness = parsed.get("faithfulness")
                    answer_correctness = parsed.get("answer_correctness")
                    reason = parsed.get("reason")

                except:
                    error = "judge_json_parse_error"
                    reason = judge_output

            except Exception as e:
                error = f"judge_error: {str(e)}"

        # =============================
        # Store Result
        # =============================
        results.append({
            "model": model_name,
            "question": question,
            "generated_answer": generated_answer,
            "ground_truth": ground_truth,
            "context_relevancy": context_relevancy,
            "faithfulness": faithfulness,
            "answer_correctness": answer_correctness,
            "reason": reason,
            "error": error
        })

# =============================
# Save Detailed Results
# =============================
result_df = pd.DataFrame(results)

result_df.to_excel("deepseek-and-nemo_model_rag_evaluation.xlsx", index=False)

# =============================
# Leaderboard Summary
# =============================
summary = result_df.groupby("model")[[
    "context_relevancy",
    "faithfulness",
    "answer_correctness"
]].mean()

summary.to_excel("deep-seek-and-nemo_model_score_summary.xlsx")

print("\nEvaluation completed!\n")
print(summary)