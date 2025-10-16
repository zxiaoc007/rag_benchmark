import logging

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModelForCausalLM

from local_clients.baseconfig import GeneratorConfig
from local_clients.generate_client.generatorLLM import GeneratorLLM


class LocalGenerateClient(GeneratorLLM):
    def __init__(
        self,
        config: GeneratorConfig,
    ) -> None:
        self.log = logging.getLogger(self.__class__.__name__)
        self.log.info("Initiating Generate Client...")
        super().__init__(config.tokenizer, config.context_size)
        self.config = config
        self._local_llm = AutoModelForCausalLM.from_pretrained(
            config.model, device_map=config.device
        )
        self.log.info("Done.")

    def run_llm(
        self,
        prompt: list[dict[str, str]],
        return_logits: bool = False,
        device: str | torch.device | None = None,
    ) -> tuple[str, npt.NDArray | None]:
        device = device if device is not None else self.config.device
        input_ids = self._tokenizer.apply_chat_template(
            prompt, add_generation_prompt=True, return_tensors="pt"
        ).to(device)

        terminators = [
            self._tokenizer.eos_token_id,
            self._tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        ]

        output = self._local_llm.generate(
            input_ids,
            max_new_tokens=256,
            eos_token_id=terminators,
            pad_token_id=self._tokenizer.eos_token_id,
            do_sample=False,
            temperature=None,
            top_p=None,
            output_logits=return_logits,
            return_dict_in_generate=True,
        )
        idx = input_ids.shape[-1]
        output_ids = output.sequences[0, idx:]
        if return_logits:
            stacked_logits = torch.stack(output.logits)[:, 0, :]
            stacked_logits = torch.log_softmax(stacked_logits, dim=1)
            output_logits = torch.take_along_dim(
                stacked_logits, output_ids[:, None], dim=1
            ).reshape(-1)
        else:
            output_logits = None
        outputs = self._tokenizer.decode(
            output_ids, skip_special_tokens=True, spaces_between_special_tokens=False
        )
        return outputs, output_logits

    def run_llm_batch(
        self,
        prompt: list[list[dict[str, str]]],
        return_logits: bool,
        device: str | torch.device | None = None,
    ) -> tuple[list[str], npt.NDArray]:
        device = device if device is not None else self.config.device
        formatted_prompt = self._tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )

        inputs = self._tokenizer(formatted_prompt, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        from transformers.models.llama.modeling_llama import LlamaForCausalLM

        terminators = [
            self._tokenizer.eos_token_id,
            self._tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        ]
        output_list = self._local_llm.generate(
            input_ids,
            max_new_tokens=256,
            eos_token_id=terminators,
            pad_token_id=self._tokenizer.eos_token_id,
            attention_mask=attention_mask,
            do_sample=False,
            temperature=None,
            top_p=None,
            output_logits=return_logits,
            return_dict_in_generate=True,
        )
        idx = input_ids.shape[-1]
        output_ids = output_list.sequences[:, idx:]
        if return_logits:
            stacked_logits = torch.stack(output_list.logits)
            stacked_logits = torch.log_softmax(stacked_logits, dim=2)
            output_logits = torch.take_along_dim(
                stacked_logits, output_ids.transpose(0, 1)[:, :, None], dim=2
            )[:, :, 0].transpose(0, 1)
            # putting only nans for second eos_token_id onwards for each row.
            eos_mask = (output_ids == self._tokenizer.eos_token_id)[:, :-1]
            output_logits[:, 1:][eos_mask] = np.nan
            output_logits = output_logits.cpu().numpy()
        else:
            output_logits = np.empty(shape=(len(output_list), 0))
        outputs = self._tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, spaces_between_special_tokens=False
        )
        return outputs, output_logits


if __name__ == "__main__":
    tokenizer_path = "../tokenizer/Meta-Llama-3-8B-Instruct"
    # service_url = "http://localhost:8002"
    # key = "empty"
    #
    # generator = VllmGenerateClient(tokenizer_path=tokenizer_path, service_url=service_url, service_key=key)
    # query_text = "When did Academy Award for Best Production Design changed its name?"
    # context_docs = [
    #     (
    #         "316",
    #         "316_0",
    #         (
    #             "Academy Award for Best Production Design\n\n"
    #             "The Academy Award for Best Production Design recognizes achievement for art direction in film. "
    #             "The category's original name was Best Art Direction, but was changed to its current name in 2012 "
    #             "for the 85th Academy Awards. This change resulted from the Art Director's branch of the Academy of "
    #             "Motion Picture Arts and Sciences (AMPAS) being renamed the Designer's branch. "
    #             "Since 1947, the award is shared with the set decorator(s). "
    #             "It is awarded to the best interior design in a film.\n\n"
    #             "The films below are listed with their production year (for example, the 2000 Academy "
    #             "Award for Best Art Direction is given to a film from 1999). In the lists below, "
    #             "the winner of the award for each year is shown first, "
    #             "followed by the other nominees in alphabetical order."
    #             "\n\nSection::::See also.\n\nBULLET::::- BAFTA Award for Best Production Design\n\n"
    #             "BULLET::::- Critics' Choice Movie Award for Best Art Direction\n"
    #         ),
    #         [0.75885881],
    #     )
    # ]
    #
    # answer = generator.generate(query_text, context_docs)
    # print(answer)
