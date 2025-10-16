import numpy.typing as npt
from openai import OpenAI

from generate_client.generatorLLM import GeneratorLLM


class VllmGenerateClient(GeneratorLLM):
    def __init__(
        self,
        tokenizer_path: str,
        service_url: str,
        service_key: str = "empty",
        context_size: int = 4096,
    ) -> None:
        super().__init__(tokenizer_path, context_size)
        self._client = OpenAI(
            api_key=service_key,
            base_url=service_url + "/v1",
        )
        self._model_id = self._client.models.list().data[0].id

    def run_llm(self, prompt: list[dict[str, str]], return_logits: bool = False) -> tuple[str, npt.NDArray | None]:
        completion = self._client.chat.completions.create(
            model=self._model_id,
            messages=prompt,
            temperature=0,
            logprobs=return_logits,
            # max_tokens=1000,
        )
        generated_text = completion.choices[0].message.content
        if return_logits:
            generate_logit = completion.choices[0].logprobs.content
            return generated_text, generate_logit
        return generated_text, None

    def run_llm_batch(
        self,
        prompt: list[list[dict[str, str]]],
        return_logits: bool,
    ) -> tuple[list[str], npt.NDArray]:
        pass

if __name__ == "__main__":
    tokenizer_path = "../tokenizer/Meta-Llama-3-8B-Instruct"
    service_url = "http://localhost:8002"
    key = "empty"

    generator = VllmGenerateClient(tokenizer_path=tokenizer_path, service_url=service_url, service_key=key)
    query_text = "When did Academy Award for Best Production Design changed its name?"
    context_docs = [
        (
            "316",
            "316_0",
            (
                "Academy Award for Best Production Design\n\n"
                "The Academy Award for Best Production Design recognizes achievement for art direction in film. "
                "The category's original name was Best Art Direction, but was changed to its current name in 2012 "
                "for the 85th Academy Awards. This change resulted from the Art Director's branch of the Academy of "
                "Motion Picture Arts and Sciences (AMPAS) being renamed the Designer's branch. "
                "Since 1947, the award is shared with the set decorator(s). "
                "It is awarded to the best interior design in a film.\n\n"
                "The films below are listed with their production year (for example, the 2000 Academy "
                "Award for Best Art Direction is given to a film from 1999). In the lists below, "
                "the winner of the award for each year is shown first, "
                "followed by the other nominees in alphabetical order."
                "\n\nSection::::See also.\n\nBULLET::::- BAFTA Award for Best Production Design\n\n"
                "BULLET::::- Critics' Choice Movie Award for Best Art Direction\n"
            ),
            [0.75885881],
        )
    ]

    answer = generator.generate(query_text, context_docs)
    print(answer)
