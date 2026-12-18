import ollama
def call_llm(input):
    response =ollama.chat(
        model = "nani",
        messages = [
            {
                "role" : "user",
                "content": input
            }
        ]
    )
    return response["message"]["content"]
user_input = input("Enter your prompt: ")
print("User Input: ", user_input)
result = call_llm(user_input)
print("Result from LLM:", result)