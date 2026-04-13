import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset
from ragas import evaluate

# Imported answer_similarity to compare Actual vs Generated
# The new v0.2+ way to import Metric Classes
from ragas.metrics import (
    Faithfulness, 
    ResponseRelevancy, 
    LLMContextPrecisionWithReference, 
    AnswerCorrectness
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# 1. Setup the Judge LLM and Embeddings using Nebius
judge_llm = ChatOpenAI(
    api_key=os.getenv("NEBIUS_API_KEY"),
    base_url="https://api.tokenfactory.nebius.com/v1/",
    model="openai/gpt-oss-120b",
    temperature=0.0
)

judge_embeddings = OpenAIEmbeddings(
    api_key=os.getenv("NEBIUS_API_KEY"),
    base_url="https://api.tokenfactory.nebius.com/v1/",
    model="Qwen/Qwen3-Embedding-8B"
)

# 2. Load the entire Workbook
WORKBOOK_PATH = "evaluation.xlsx" # <-- PUT YOUR FILE NAME HERE

print(f"📖 Loading workbook: {WORKBOOK_PATH}...")
try:
    # sheet_name=None reads ALL sheets into a dictionary: { 'Sheet1': df1, 'Sheet2': df2 }
    all_sheets = pd.read_excel(WORKBOOK_PATH, sheet_name=None)
except Exception as e:
    print(f"❌ Failed to load workbook. Error: {e}")
    exit()

# We will store the average scores for the final combined graph here
all_sheet_scores = {}

# 3. Process Each Sheet Individually
for sheet_name, df in all_sheets.items():
    print(f"\n======================================")
    print(f"🚀 Evaluating Sheet: {sheet_name}")
    print(f"======================================")
    
    # Clean column names to prevent KeyErrors
    df.rename(columns=lambda x: str(x).strip(), inplace=True)
    
    # Format data for Ragas
    try:
        data_for_ragas = {
            "question": df["Question"].tolist(),
            "ground_truth": df["Expected Answer"].tolist(),
            "answer": df["Generated Answer"].tolist(),
            "contexts": [[str(c)] for c in df["Retrieved Context"].tolist()]
        }
    except KeyError as e:
        print(f"⏭️ Skipping '{sheet_name}' due to missing column: {e}")
        continue # Skips to the next sheet if columns don't match

    eval_dataset = Dataset.from_dict(data_for_ragas)
    
   
    # Run evaluation
    print(f"🤖 Ragas is judging {len(df)} rows...")
    result = evaluate(
        dataset=eval_dataset,
        # Notice the parentheses () added to each metric!
        metrics=[
            Faithfulness(), 
            ResponseRelevancy(), 
            LLMContextPrecisionWithReference(), 
            AnswerCorrectness()
        ], 
        llm=judge_llm,
        embeddings=judge_embeddings
    )
    
    
    # Save detailed row-by-row results for this specific sheet
    df_results = result.to_pandas()
    output_filename = f"RESULTS_{sheet_name}.xlsx"
    df_results.to_excel(output_filename, index=False)
    print(f"✅ Detailed results saved to {output_filename}")
    
  # Extract average scores mathematically directly from the Pandas DataFrame
    scores = {
        "Faithfulness": df_results["faithfulness"].mean() if "faithfulness" in df_results.columns else 0.0,
        "Answer Relevancy": df_results["response_relevancy"].mean() if "response_relevancy" in df_results.columns else 0.0,
        "Context Precision": df_results["llm_context_precision_with_reference"].mean() if "llm_context_precision_with_reference" in df_results.columns else 0.0,
        "Answer Correctness": df_results["answer_correctness"].mean() if "answer_correctness" in df_results.columns else 0.0
    }
    
    all_sheet_scores[sheet_name] = scores
    
    # --- Plot Individual Graph for this Sheet ---
    plt.figure(figsize=(8, 5))
    metrics_names = list(scores.keys())
    metrics_values = list(scores.values())
    
    plt.bar(metrics_names, metrics_values, color=['#4C72B0', '#55A868', '#C44E52', '#8172B3'])
    plt.ylim(0, 1.1)
    plt.title(f"Ragas Evaluation Scores: {sheet_name}")
    plt.ylabel("Score (0.0 to 1.0)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for i, v in enumerate(metrics_values):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
        
    individual_graph_name = f"GRAPH_{sheet_name}.png"
    plt.savefig(individual_graph_name)
    plt.close()
    print(f"📊 Graph saved to {individual_graph_name}")

# --- 4. Plot Combined Graph Across All Sheets ---
if not all_sheet_scores:
    print("\n❌ No sheets were successfully evaluated. Cannot create combined graph.")
    exit()

print("\n📈 Generating Combined Comparison Graph...")

models = list(all_sheet_scores.keys())
metrics = ["Faithfulness", "Answer Relevancy", "Context Precision", "Answer Similarity"]

x = np.arange(len(metrics))  
width = 0.8 / len(models)    

fig, ax = plt.subplots(figsize=(10, 6))

for i, model in enumerate(models):
    model_data = [all_sheet_scores[model][m] for m in metrics]
    offset = (i - len(models)/2 + 0.5) * width
    bars = ax.bar(x + offset, model_data, width, label=model)
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

ax.set_ylabel('Score (0.0 to 1.0)')
ax.set_title('LLM Comparison Across Sheets')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.1)
ax.legend(title="Sheets Evaluated", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

combined_graph_name = "GRAPH_Combined_Comparison.png"
plt.savefig(combined_graph_name)
plt.close()

print(f"🏆 Combined comparison graph saved to {combined_graph_name}")
print("🎉 Evaluation Complete!")