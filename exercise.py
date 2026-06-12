"""
Groq Model Switching Exercise - LangChain Integration

This module uses mock objects to practice the same model-switching patterns
used by the langchain-groq package.
"""

import os


class ChatGroq:
    """Mock ChatGroq class for educational purposes."""

    def __init__(self, model, temperature=0, max_retries=2):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.valid_models = [
            "llama-4-8b-instant",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ]

        if model not in self.valid_models:
            raise ValueError(f"Invalid model: {model}")

    def invoke(self, messages):
        """Return a simulated model response."""
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("Messages must be a non-empty list")

        if self.model == "llama-4-8b-instant":
            content = (
                "[Llama 4 Response] Machine learning is a subset of AI that "
                "enables computers to learn patterns from data without explicit "
                "programming."
            )
        elif self.model == "llama-3.3-70b-versatile":
            if self.temperature > 0.2:
                content = (
                    "[Llama 3.3 Creative Response] Machine learning is like "
                    "teaching a computer to recognize patterns in data, much "
                    "like how humans learn from experience!"
                )
            else:
                content = (
                    "[Llama 3.3 Response] Machine learning allows computers to "
                    "learn and improve from data without being explicitly "
                    "programmed."
                )
        else:
            content = f"[Mock Response] This is a simulated response from {self.model}"

        return MockAIMessage(content)


class MockAIMessage:
    """Mock AI message response."""

    def __init__(self, content):
        self.content = content


def implement_set_api_key(api_key):
    """Set the GROQ_API_KEY environment variable."""
    os.environ["GROQ_API_KEY"] = api_key


def check_api_key():
    """Raise an exception when GROQ_API_KEY is not set."""
    if "GROQ_API_KEY" not in os.environ:
        raise Exception("GROQ_API_KEY environment variable is required")


def implement_llama_4_model():
    """Create a deterministic Llama 4 model."""
    return ChatGroq(model="llama-4-8b-instant", temperature=0)


def implement_llama_3_3_model():
    """Create a slightly more creative Llama 3.3 model."""
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)


def implement_query_model(model, prompt):
    """Send a prompt to a model and return its text content."""
    response = model.invoke([("human", prompt)])
    return response.content


def implement_compare_models(prompt):
    """Query both models and return their responses."""
    llama4 = implement_llama_4_model()
    llama33 = implement_llama_3_3_model()

    return {
        "Llama 4": implement_query_model(llama4, prompt),
        "Llama 3.3": implement_query_model(llama33, prompt),
    }


def main():
    """Run the completed exercise."""
    print("Groq Model Switching Exercise (LangChain Integration)")
    print("=" * 55)

    try:
        print("Setting API key...")
        implement_set_api_key("mock_api_key_for_testing")
        check_api_key()
        print("API key validation working!")

        test_prompt = "Explain the concept of machine learning in one sentence."

        print("\nTesting your Llama 4 implementation:")
        llama4 = implement_llama_4_model()
        print(f"Llama 4: {implement_query_model(llama4, test_prompt)}")

        print("\nTesting your Llama 3.3 implementation:")
        llama33 = implement_llama_3_3_model()
        print(f"Llama 3.3: {implement_query_model(llama33, test_prompt)}")

        print("\nTesting your model comparison:")
        for model, response in implement_compare_models(test_prompt).items():
            print(f"  {model}: {response}")

        print("\nAll implementations working!")
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
