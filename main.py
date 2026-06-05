import os
import sys
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types
from prompts import system_prompt
from config import MODEL_NAME
from call_function import available_functions, call_function

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "Gemini API key not found. Please set the GEMINI_API_KEY environment variable."
    )

client = genai.Client(api_key=api_key)

parser = argparse.ArgumentParser(description="Generate content using Gemini API.")
parser.add_argument("user_prompt", type=str, help="The prompt to generate content for.")
parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
args = parser.parse_args()

messages: list[types.Content] = [
    types.Content(role="user", parts=[types.Part(text=args.user_prompt)])
]

MAX_ITERATIONS = 20
for i in range(MAX_ITERATIONS):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=messages,
        config=types.GenerateContentConfig(
            tools=[available_functions], system_instruction=system_prompt
        ),
    )

    if response.usage_metadata is None:
        raise RuntimeError("Response is missing usage metadata.")

    if args.verbose:
        print("User prompt: ", args.user_prompt)
        print("Prompt tokens: ", response.usage_metadata.prompt_token_count)
        print("Response tokens: ", response.usage_metadata.candidates_token_count)

    if response.candidates:
        for candidate in response.candidates:
            if candidate.content:
                messages.append(candidate.content)

    if response.function_calls:
        function_results = []
        for function_call in response.function_calls:
            function_call_result = call_function(function_call, verbose=args.verbose)

            if not function_call_result.parts:
                raise Exception("Function call result has empty parts list.")
            if function_call_result.parts[0].function_response is None:
                raise Exception("Function response is None.")
            if function_call_result.parts[0].function_response.response is None:
                raise Exception("Response field in function response is None.")

            function_results.append(function_call_result.parts[0])

            if args.verbose:
                print(f"-> {function_call_result.parts[0].function_response.response}")

        messages.append(types.Content(role="user", parts=function_results))
    else:
        print(response.text)
        sys.exit(0)

print("Maximum iterations reached without a final response.")
sys.exit(1)
