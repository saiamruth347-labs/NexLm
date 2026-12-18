"""Compare local Ollama responses at different temperatures."""

from local_llm.client import DEFAULT_MODEL, GenerationSettings, OllamaClient


def main() -> None:
    client = OllamaClient()
    prompt = input("Prompt to compare: ").strip()
    if not prompt:
        raise SystemExit("Enter a non-empty prompt.")

    for temperature in (0.2, 0.7, 1.5):
        result = client.generate(
            prompt,
            model=DEFAULT_MODEL,
            settings=GenerationSettings(temperature=temperature),
        )
        print(f"\nTemperature {temperature}:")
        print(result["response"])


if __name__ == "__main__":
    main()
