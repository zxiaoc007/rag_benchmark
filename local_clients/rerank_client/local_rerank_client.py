import logging

import torch
from transformers import AutoModelForCausalLM
from transformers.generation import GenerationConfig

from local_clients.baseconfig import RerankConfig
from .rankllm import RankLLM


class LocalRerankClient(RankLLM):
    def __init__(
        self,
        config: RerankConfig,
    ) -> None:
        self.log = logging.getLogger(self.__class__.__name__)
        self.log.info("Initiating Rerank Client...")
        super().__init__(config.tokenizer, config.context_size)
        self._local_llm = AutoModelForCausalLM.from_pretrained(
            config.model, device_map=config.device
        )
        self.config = config
        self._local_llm.eval()
        self.log.info("Done.")

    def run_llm(
        self, prompt: str, current_window_size: int, device: str | torch.device | None = None
    ) -> str:
        device = device if device is not None else self.config.device
        inputs = self._tokenizer([prompt], return_tensors="pt").to(device)
        gen_cfg = GenerationConfig.from_model_config(self._local_llm.config)
        gen_cfg.max_new_tokens = self.num_output_tokens(current_window_size)
        gen_cfg.min_new_tokens = self.num_output_tokens(current_window_size)
        gen_cfg.do_sample = False
        with torch.no_grad():
            output_ids = self._local_llm.generate(**inputs, generation_config=gen_cfg)

        if self._local_llm.config.is_encoder_decoder:
            output_ids = output_ids[0]
        else:
            output_ids = output_ids[0][len(inputs["input_ids"][0]) :]  # noqa: E203
        outputs = self._tokenizer.decode(
            output_ids, skip_special_tokens=True, spaces_between_special_tokens=False
        )
        return outputs

    def run_llm_batch(
        self, prompts: list[str], current_window_size: int, device: str | torch.device | None = None
    ) -> list[str]:
        device = device if device is not None else self.config.device
        gen_cfg = GenerationConfig.from_model_config(self._local_llm.config)
        gen_cfg.max_new_tokens = self.num_output_tokens(current_window_size)
        gen_cfg.min_new_tokens = self.num_output_tokens(current_window_size)
        gen_cfg.do_sample = False
        inputs = self._tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            output_ids = self._local_llm.generate(**inputs, generation_config=gen_cfg)
        if not self._local_llm.config.is_encoder_decoder:
            output_ids = output_ids[:, len(inputs["input_ids"][0]) :]
        outputs = self._tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, spaces_between_special_tokens=False
        )
        return outputs


if __name__ == "__main__":
    tokenizer_path = "../tokenizer/rank_zephyr_7b_v1_full"
    model_id = "castorini/rank_zephyr_7b_v1_full"
    reranker = LocalRerankClient(tokenizer_path=tokenizer_path, model_id=model_id)

    # example from https://github.com/cohere-ai/notebooks/blob/main/notebooks/Vanilla_RAG.ipynb
    query = (
        "Name everyone involved in writing the script, directing, and producing 'Dune: Part Two'?"
    )
    chunks = [
        'stunt coordinator. Dune: Part Two was produced by Villeneuve, Mary Parent, and Cale Boyter, with Tanya Lapointe, Brian Herbert, Byron Merritt, Kim Herbert, Thomas Tull, Jon Spaihts, Richard P. Rubinstein, John Harrison, and Herbert W. Gain serving as executive producers and Kevin J. Anderson as creative consultant. Legendary CEO Joshua Grode confirmed in April 2019 that they plan to make a sequel, adding that "there\'s a logical place to stop the [first] movie before the book is over".In December 2020,',  # noqa: 501
        'that."On October 26, 2021, Legendary officially greenlit Dune: Part Two, with a spokesperson for the company stating, "We would not have gotten to this point without the extraordinary vision of Denis and the amazing work of his talented crew, the writers, our stellar cast, our partners at Warner Bros., and of course the fans! Here\'s to more Dune." Production work had occurred back-to-back with the first film, as Villeneuve and his wife Lapointe immediately took a flight to Budapest in order to begin',  # noqa: 501
        "series. Villeneuve ultimately secured a two-film deal with Warner Bros. Pictures, in the same style as the two-part adaption of Stephen King's It in 2017 and 2019. In January 2019, Joe Walker was confirmed to be serving as the film's editor. Other crew included Brad Riker as supervising art director, Patrice Vermette as production designer, Paul Lambert as visual effects supervisor, Gerd Nefzer as special effects supervisor, and Thomas Struthers as stunt coordinator. Dune: Part Two was produced by",  # noqa: 501
        "Dune: Part Two is a 2024 American epic science fiction film directed and produced by Denis Villeneuve, who co-wrote the screenplay with Jon Spaihts. The sequel to Dune (2021) adapts the 1965 novel Dune by Frank Herbert and follows Paul Atreides as he unites with the Fremen people of the desert planet Arrakis to wage war against House Harkonnen. Timothée Chalamet, Rebecca Ferguson, Josh Brolin, Stellan Skarsgård, Dave Bautista, Zendaya, Charlotte Rampling, and Javier Bardem reprise their roles from the first",  # noqa: 501
        "Eric Roth was hired to co-write the screenplay in April 2017 for the Dune films, and Jon Spaihts was later confirmed to be co-writing the script alongside Roth and Villeneuve. Game of Thrones language creator David Peterson was confirmed to be developing languages for the film in April 2019. Villeneuve and Peterson had created the Chakobsa language, which was used by actors on set. In November 2019, Spaihts stepped down as showrunner for Dune: Prophecy to focus on Dune: Part Two. In June 2020, Greig Fraser",  # noqa: 501
        "on Dune: Part Two. In June 2020, Greig Fraser said, \"It's a fully formed story in itself with places to go. It's a fully standalone epic film that people will get a lot out of when they see it\". Between the release of Dune and the confirmation of Dune: Part Two, Villeneuve started working the script in a way that production could begin immediately once the film was greenlit. By February 2021, Roth created a full treatment for the sequel, with writing beginning that August. He confirmed that Feyd-Rautha",  # noqa: 501
        'that August. He confirmed that Feyd-Rautha would appear in the film, and stated he will be a "very important character". In March 2022, Villeneuve had mostly finished writing the screenplay. Craig Mazin and Roth wrote additional literary material for the film.Villeneuve stated that the film would continue directly from the first, and specifically described it as being the "second part." He described the film as being an "epic war movie", adding that while the first film was more "contemplative", the second',  # noqa: 501
        'On the review aggregator website Rotten Tomatoes, 93% of 378 critics\' reviews are positive, with an average rating of 8.4/10. The website\'s consensus reads: "Visually thrilling and narratively epic, Dune: Part Two continues Denis Villeneuve\'s adaptation of the beloved sci-fi series in spectacular form." Metacritic, which uses a weighted average, assigned the film a score of 79 out of 100, based on 62 critics, indicating "generally favorable" reviews. Audiences surveyed by CinemaScore gave the film an',  # noqa: 501
        'theatrical experience is at the very heart of the cinematic language for me." With Dune: Part Two being greenlit, Villeneuve said that his primary concern was to complete the filming as soon as possible, with the earliest he expected to start in the last quarter of 2022. However, he noted that production would be facilitated by the work already established on the first film, which would help expedite production.',  # noqa: 501
        "By November 2016, Legendary Pictures had obtained the film and TV rights for the Dune franchise, based on the eponymous 1965 novel by Frank Herbert. Vice chair of worldwide production for Legendary Mary Parent began discussing with Denis Villeneuve about directing a film adaptation, quickly hiring him after realizing his passion for Dune. By February 2018, Villeneuve was confirmed to be hired as director, and intended to adapt the novel as a two-part film series. Villeneuve ultimately secured a two-film",  # noqa: 501
    ]

    res = reranker.rerank(query, chunks, num_passes=3, window_size=5, step=3)
    print(res)  # [3 4 5 6 0 9 1 2 8 7]
