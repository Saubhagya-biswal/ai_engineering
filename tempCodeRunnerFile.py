 self.encoding = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B", token=self.hf_token
        )