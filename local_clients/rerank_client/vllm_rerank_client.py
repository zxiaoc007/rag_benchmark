from openai import OpenAI

from .rankllm import RankLLM


class VllmRerankClient(RankLLM):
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

    def run_llm(
        self,
        prompt: str,
        current_window_size: int,
    ) -> str:
        completion = self._client.completions.create(
            model=self._model_id,
            prompt=prompt,
            temperature=0,
            max_tokens=self.num_output_tokens(current_window_size),
        )
        # print("LLM generate:", completion.choices[0].text)
        return completion.choices[0].text

    def run_llm_batch(
        self,
        prompts: list[str],
        current_window_size: int,
    ):
        pass

if __name__ == "__main__":
    tokenizer_path = "../tokenizer/gemma-2b"
    service_url = "http://localhost:8000"
    key = "empty"

    # ##### Azure ML endpoint #####
    # from azure.ai.ml import MLClient
    # from azure.identity import DefaultAzureCredential
    # endpoint_name = "danny-endpoint-test"
    # service_url = f"https://{endpoint_name}.eastus2.inference.ml.azure.com"
    # subscription_id = "..."
    # resource_group = "..."
    # workspace = "..."
    # ml_client = MLClient(
    #     DefaultAzureCredential(), subscription_id, resource_group, workspace
    # )
    # key = ml_client.online_endpoints.get_keys(name=endpoint_name).primary_key
    # ##### Azure ML endpoint #####

    reranker = VllmRerankClient(tokenizer_path=tokenizer_path, service_url=service_url, service_key=key)

    # example from https://github.com/cohere-ai/notebooks/blob/main/notebooks/Vanilla_RAG.ipynb
    query = "Name everyone involved in writing the script, directing, and producing 'Dune: Part Two'?"
    chunks = [
        'stunt coordinator. Dune: Part Two was produced by Villeneuve, Mary Parent, and Cale Boyter, with Tanya Lapointe, Brian Herbert, Byron Merritt, Kim Herbert, Thomas Tull, Jon Spaihts, Richard P. Rubinstein, John Harrison, and Herbert W. Gain serving as executive producers and Kevin J. Anderson as creative consultant. Legendary CEO Joshua Grode confirmed in April 2019 that they plan to make a sequel, adding that "there\'s a logical place to stop the [first] movie before the book is over".In December 2020,',  # noqa: E501
        'that."On October 26, 2021, Legendary officially greenlit Dune: Part Two, with a spokesperson for the company stating, "We would not have gotten to this point without the extraordinary vision of Denis and the amazing work of his talented crew, the writers, our stellar cast, our partners at Warner Bros., and of course the fans! Here\'s to more Dune." Production work had occurred back-to-back with the first film, as Villeneuve and his wife Lapointe immediately took a flight to Budapest in order to begin',  # noqa: E501
        "series. Villeneuve ultimately secured a two-film deal with Warner Bros. Pictures, in the same style as the two-part adaption of Stephen King's It in 2017 and 2019. In January 2019, Joe Walker was confirmed to be serving as the film's editor. Other crew included Brad Riker as supervising art director, Patrice Vermette as production designer, Paul Lambert as visual effects supervisor, Gerd Nefzer as special effects supervisor, and Thomas Struthers as stunt coordinator. Dune: Part Two was produced by",  # noqa: E501
        "Dune: Part Two is a 2024 American epic science fiction film directed and produced by Denis Villeneuve, who co-wrote the screenplay with Jon Spaihts. The sequel to Dune (2021) adapts the 1965 novel Dune by Frank Herbert and follows Paul Atreides as he unites with the Fremen people of the desert planet Arrakis to wage war against House Harkonnen. Timothée Chalamet, Rebecca Ferguson, Josh Brolin, Stellan Skarsgård, Dave Bautista, Zendaya, Charlotte Rampling, and Javier Bardem reprise their roles from the first",  # noqa: E501
        "Eric Roth was hired to co-write the screenplay in April 2017 for the Dune films, and Jon Spaihts was later confirmed to be co-writing the script alongside Roth and Villeneuve. Game of Thrones language creator David Peterson was confirmed to be developing languages for the film in April 2019. Villeneuve and Peterson had created the Chakobsa language, which was used by actors on set. In November 2019, Spaihts stepped down as showrunner for Dune: Prophecy to focus on Dune: Part Two. In June 2020, Greig Fraser",  # noqa: E501
        "on Dune: Part Two. In June 2020, Greig Fraser said, \"It's a fully formed story in itself with places to go. It's a fully standalone epic film that people will get a lot out of when they see it\". Between the release of Dune and the confirmation of Dune: Part Two, Villeneuve started working the script in a way that production could begin immediately once the film was greenlit. By February 2021, Roth created a full treatment for the sequel, with writing beginning that August. He confirmed that Feyd-Rautha",  # noqa: E501
        'that August. He confirmed that Feyd-Rautha would appear in the film, and stated he will be a "very important character". In March 2022, Villeneuve had mostly finished writing the screenplay. Craig Mazin and Roth wrote additional literary material for the film.Villeneuve stated that the film would continue directly from the first, and specifically described it as being the "second part." He described the film as being an "epic war movie", adding that while the first film was more "contemplative", the second',  # noqa: E501
        'On the review aggregator website Rotten Tomatoes, 93% of 378 critics\' reviews are positive, with an average rating of 8.4/10. The website\'s consensus reads: "Visually thrilling and narratively epic, Dune: Part Two continues Denis Villeneuve\'s adaptation of the beloved sci-fi series in spectacular form." Metacritic, which uses a weighted average, assigned the film a score of 79 out of 100, based on 62 critics, indicating "generally favorable" reviews. Audiences surveyed by CinemaScore gave the film an',  # noqa: E501
        'theatrical experience is at the very heart of the cinematic language for me." With Dune: Part Two being greenlit, Villeneuve said that his primary concern was to complete the filming as soon as possible, with the earliest he expected to start in the last quarter of 2022. However, he noted that production would be facilitated by the work already established on the first film, which would help expedite production.',  # noqa: E501
        "By November 2016, Legendary Pictures had obtained the film and TV rights for the Dune franchise, based on the eponymous 1965 novel by Frank Herbert. Vice chair of worldwide production for Legendary Mary Parent began discussing with Denis Villeneuve about directing a film adaptation, quickly hiring him after realizing his passion for Dune. By February 2018, Villeneuve was confirmed to be hired as director, and intended to adapt the novel as a two-part film series. Villeneuve ultimately secured a two-film",  # noqa: E501
    ]

    res = reranker.rerank(query, chunks, num_passes=3, window_size=5, step=3)
    print(res)  # [3 4 5 6 0 9 1 2 8 7]
