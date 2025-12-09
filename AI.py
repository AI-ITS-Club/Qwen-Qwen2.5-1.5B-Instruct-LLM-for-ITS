from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cpu"
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)

def analyze_code(code: str) -> str:
    prompt = f"""You are a highly experienced programming teacher.
Analyze the student's code below and answer STRICTLY in 4 clear sections.

STUDENT CODE:
-----------------------------
print(Hello World!)
-----------------------------

REQUIREMENTS:
1) Identify ALL syntax or logic errors.
2) Explain WHY these errors happen.
3) Indicate WHICH LINE must be fixed (but DO NOT show the correct code).
4) Rate the code quality on a scale from 1 to 12.

Answer in Ukrainian.
Do NOT provide multiple options.
Do NOT rewrite the code.
Do NOT give alternative versions.
"""

    result = generator(
        prompt,
        max_new_tokens=200,
        temperature=0.3,     # more stable
        top_p=0.9
    )

    return result[0]["generated_text"].replace(prompt, "").strip()


student_code = """
for i in range(5)
  print("Number:", i)
"""

print(analyze_code(student_code))
