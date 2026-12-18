from google import genai
client=genai.Client(api_key="GooGle_API_KEY")
def call_llm(input):
    response=client.models.generate_content(
        model = "gemini-3.6-flash",
        contents = input
    )
    return response.text
user_input = input("Enter your prompt: ")
print("User Input: ", user_input)
result = call_llm(user_input)
print("Result from LLM:", result)